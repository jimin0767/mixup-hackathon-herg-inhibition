"""Differentiator model: MLP + input MixUp on ChemBERTa + RDKit descriptors.
L1 loss (matches MAE metric). Reuses folds.npy so OOF aligns with GBDT for blending.
All paths relative (Colab-reproducible)."""
import time, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

DATA, SEED, N_FOLDS = "00_data/open", 42, 5
ALPHA, EPOCHS, BS, PATIENCE = 0.4, 150, 512, 25
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED); np.random.seed(SEED)

def load_block(split):
    cb = pd.read_csv(f"{DATA}/{split}/{split}_chemberta_feature.csv")
    de = pd.read_csv(f"{DATA}/{split}/{split}_rdkit_descriptor.csv")
    drop = ["smiles", "hERG_inhibition"]
    cb = cb.drop(columns=[c for c in drop if c in cb]).set_index("id")
    de = de.drop(columns=[c for c in drop if c in de]).set_index("id")
    return cb.join(de)

t = time.time()
# Canonical row order = train_all_feature order (folds.npy was built on it)
canon = pd.read_csv(f"{DATA}/train/train_all_feature.csv", usecols=["id"])["id"].to_numpy()
tr_df = load_block("train").loc[canon]
te_df = load_block("test")
ydf = pd.read_csv(f"{DATA}/train/train.csv").set_index("id")["hERG_inhibition"]
y = ydf.loc[canon].to_numpy(np.float32)
X = tr_df.to_numpy(np.float32); Xt = te_df.to_numpy(np.float32)
print(f"loaded train{X.shape} test{Xt.shape} in {time.time()-t:.1f}s", flush=True)

# clip wild descriptor outliers (some reach 1e21) then NaN-guard; scaling per-fold
lo, hi = np.nanpercentile(X, 0.5, 0), np.nanpercentile(X, 99.5, 0)
X = np.nan_to_num(np.clip(X, lo, hi)); Xt = np.nan_to_num(np.clip(Xt, lo, hi))
folds = np.load("folds.npy")
ym, ys = y.mean(), y.std()

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.2),
            nn.Linear(256, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(64, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

def run_fold(f):
    tri, vai = folds != f, folds == f
    sc = StandardScaler().fit(X[tri])
    Xtr = torch.tensor(sc.transform(X[tri]), dtype=torch.float32, device=dev)
    ytr = torch.tensor((y[tri] - ym) / ys, dtype=torch.float32, device=dev)
    Xva = torch.tensor(sc.transform(X[vai]), dtype=torch.float32, device=dev)
    Xte = torch.tensor(sc.transform(Xt), dtype=torch.float32, device=dev)
    model = MLP(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    lossf = nn.L1Loss()
    n = Xtr.size(0); best, best_oof, best_te, wait, stop = 1e9, None, None, 0, 0
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n - BS + 1, BS):
            xb, yb = Xtr[perm[i:i+BS]], ytr[perm[i:i+BS]]
            lam = float(np.random.beta(ALPHA, ALPHA))
            p2 = torch.randperm(xb.size(0), device=dev)
            xm, ymix = lam*xb + (1-lam)*xb[p2], lam*yb + (1-lam)*yb[p2]
            opt.zero_grad(); lossf(model(xm), ymix).backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xva).cpu().numpy() * ys + ym
        mae = mean_absolute_error(y[vai], pv)
        if mae < best - 1e-4:
            best, wait, stop = mae, 0, ep
            with torch.no_grad():
                best_te = model(Xte).cpu().numpy() * ys + ym
            best_oof = pv
        else:
            wait += 1
            if wait >= PATIENCE: break
    print(f"  fold{f} MAE {best:.4f} (best ep {stop})", flush=True)
    return vai, best_oof, best_te

oof = np.zeros(len(y)); test = np.zeros(len(Xt))
for f in range(N_FOLDS):
    vai, po, pt = run_fold(f)
    oof[vai] = po; test += pt / N_FOLDS
print(f"MLP+MixUp OOF MAE {mean_absolute_error(y, oof):.4f}", flush=True)

test = np.clip(test, y.min(), y.max())
np.save("oof_mlp.npy", oof); np.save("test_mlp.npy", test)
sub = pd.read_csv(f"{DATA}/sample_submission.csv")
sub["hERG_inhibition"] = sub["id"].map(pd.Series(test, index=te_df.index)).to_numpy()
sub.to_csv("submission_mlp.csv", index=False)
print("saved submission_mlp.csv", flush=True)
