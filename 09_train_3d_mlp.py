"""Fair test of the 3D signal: MLP + MixUp on the cached 3D conformer descriptors
(trees underperform on dense features). 3-seed, 5-fold, L1. Reuses folds.npy.
Reports OOF, correlation, AND whether it improves the blend."""
import itertools, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

DATA, SEED, N_FOLDS, N_SEEDS = "00_data/open", 42, 5, 3
ALPHA, EPOCHS, BS, PATIENCE = 0.4, 150, 512, 25
dev = "cuda" if torch.cuda.is_available() else "cpu"

canon = pd.read_csv(f"{DATA}/train/train_all_feature.csv", usecols=["id"])["id"].to_numpy()
y = pd.read_csv(f"{DATA}/train/train.csv").set_index("id")["hERG_inhibition"].loc[canon].to_numpy(np.float32)
folds = np.load("folds.npy")
X = np.load("X3d_train.npy"); Xt = np.load("X3d_test.npy")            # cached 3D descriptors
# clean: NaN -> train column median, then robust clip
med = np.nanmedian(X, axis=0)
for A in (X, Xt):
    idx = np.where(np.isnan(A)); A[idx] = np.take(med, idx[1])
lo, hi = np.nanpercentile(X, 0.5, 0), np.nanpercentile(X, 99.5, 0)
X = np.clip(X, lo, hi); Xt = np.clip(Xt, lo, hi)
ym, ys = y.mean(), y.std()

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.2),
            nn.Linear(256, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(64, 1))
    def forward(self, x, mix=None):
        if mix is not None:
            lam, perm = mix
            # input mixup
            x = lam * x + (1 - lam) * x[perm]
        return self.net(x).squeeze(-1)

def train_one(Xtr, ytr, Xva, yva, Xte, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = MLP(Xtr.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    lossf = nn.L1Loss(); n = Xtr.size(0); best, bo, bt, wait = 1e9, None, None, 0
    for ep in range(EPOCHS):
        model.train(); pidx = torch.randperm(n, device=dev)
        for i in range(0, n - BS + 1, BS):
            xb = Xtr[pidx[i:i+BS]]; yb = ytr[pidx[i:i+BS]]
            lam = float(np.random.beta(ALPHA, ALPHA)); p2 = torch.randperm(xb.size(0), device=dev)
            ymix = lam * yb + (1 - lam) * yb[p2]
            opt.zero_grad(); lossf(model(xb, mix=(lam, p2)), ymix).backward(); opt.step()
        sched.step(); model.eval()
        with torch.no_grad():
            pv = model(Xva).cpu().numpy() * ys + ym
        mae = mean_absolute_error(yva, pv)
        if mae < best - 1e-4:
            best, wait, bo = mae, 0, pv
            with torch.no_grad():
                bt = model(Xte).cpu().numpy() * ys + ym
        else:
            wait += 1
            if wait >= PATIENCE: break
    return bo, bt

oof = np.zeros(len(y)); test = np.zeros(len(Xt))
to = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
for f in range(N_FOLDS):
    tri, vai = folds != f, folds == f
    sc = StandardScaler().fit(X[tri])
    Xtr, ytr = to(sc.transform(X[tri])), to((y[tri] - ym) / ys)
    Xva, Xte = to(sc.transform(X[vai])), to(sc.transform(Xt))
    vp, tp = [], []
    for s in range(N_SEEDS):
        bo, bt = train_one(Xtr, ytr, Xva, y[vai], Xte, SEED * 100 + s)
        vp.append(bo); tp.append(bt)
    oof[vai] = np.mean(vp, 0); test += np.mean(tp, 0) / N_FOLDS
    print(f"  fold{f} MAE {mean_absolute_error(y[vai], oof[vai]):.4f}", flush=True)
    del Xtr, ytr, Xva, Xte
    if dev == "cuda": torch.cuda.empty_cache()

print(f"\n3D-MLP OOF MAE {mean_absolute_error(y, oof):.4f}  (3D-LightGBM was 9.66)", flush=True)
np.save("oof_3dmlp.npy", oof); np.save("test_3dmlp.npy", np.clip(test, y.min(), y.max()))
print("--- correlation with existing ---", flush=True)
for n in ["mlp", "mlp2v", "gnn"]:
    o = np.load(f"oof_{n}.npy")
    print(f"  vs {n:5s}: {np.corrcoef(oof - y, o - y)[0,1]:.3f}", flush=True)

# does it help the blend?
def simplex(arrs):
    M = np.column_stack(arrs); b = (1e9, None)
    for c in itertools.product(range(21), repeat=M.shape[1]):
        if sum(c) != 20: continue
        w = np.array(c) / 20; m = mean_absolute_error(y, M @ w)
        if m < b[0]: b = (m, w)
    return b
base = [np.load(f"oof_{n}.npy") for n in ["mlp", "mlp2", "mlp2v", "gnn"]]
b4 = simplex(base); b5 = simplex(base + [oof])
print(f"\nblend 4-model: {b4[0]:.4f}  | +3D-MLP: {b5[0]:.4f}  (w_3d={b5[1][-1]:.2f})", flush=True)
