"""Noise-attack #2 (headline): self-distillation. Retrain MLP2v on a DENOISED
target  y~ = a*label + (1-a)*OOF_blend  (the blend is a noise-reduced estimate of
each label). Everything else identical to s07/mlp2v. Eval always vs TRUE labels.
Gate: does distilled OOF beat 8.8107 AND stay decorrelated (<0.92)?"""
import time, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

DATA, SEED, N_FOLDS, N_SEEDS = "00_data/open", 42, 5, 3
ALPHA_MIX, EPOCHS, BS, PATIENCE = 0.4, 150, 512, 25      # ALPHA_MIX = mixup alpha
DISTILL_A = 0.5                                          # weight on the true label
dev = "cuda" if torch.cuda.is_available() else "cpu"

def load_feat(split, name):
    df = pd.read_csv(f"{DATA}/{split}/{split}_{name}.csv")
    return df.drop(columns=[c for c in ["smiles", "hERG_inhibition"] if c in df.columns]).set_index("id")

canon = pd.read_csv(f"{DATA}/train/train_all_feature.csv", usecols=["id"])["id"].to_numpy()
cb, de, fp = (load_feat("train", n).loc[canon] for n in ("chemberta_feature", "rdkit_descriptor", "rdkit_fingerprint"))
cbt, det, fpt = (load_feat("test", n) for n in ("chemberta_feature", "rdkit_descriptor", "rdkit_fingerprint"))
test_idx = cbt.index
y = pd.read_csv(f"{DATA}/train/train.csv").set_index("id")["hERG_inhibition"].loc[canon].to_numpy(np.float32)

# denoised teacher target = optimal OOF blend
W = {"mlp": 0.25, "mlp2": 0.10, "mlp2v": 0.30, "gnn": 0.35}
blend = sum(w * np.load(f"oof_{n}.npy") for n, w in W.items()).astype(np.float32)
ytilde = (DISTILL_A * y + (1 - DISTILL_A) * blend).astype(np.float32)
print(f"distill target: {DISTILL_A}*label + {1-DISTILL_A}*blend  (blend OOF MAE {mean_absolute_error(y, blend):.4f})", flush=True)

Xd = np.concatenate([cb.to_numpy(np.float32), de.to_numpy(np.float32)], 1)
Xf = fp.to_numpy(np.float32)
Xd_te = np.concatenate([cbt.to_numpy(np.float32), det.to_numpy(np.float32)], 1)
Xf_te = fpt.to_numpy(np.float32)
dense_keep = Xd.std(0) > 0
p = Xf.mean(0); fp_keep = (p > 0.005) & (p < 0.995)
Xd, Xd_te = Xd[:, dense_keep], Xd_te[:, dense_keep]
Xf, Xf_te = Xf[:, fp_keep], Xf_te[:, fp_keep]
lo, hi = np.nanpercentile(Xd, 0.5, 0), np.nanpercentile(Xd, 99.5, 0)
Xd = np.nan_to_num(np.clip(Xd, lo, hi)); Xd_te = np.nan_to_num(np.clip(Xd_te, lo, hi))
folds = np.load("folds.npy")
ym, ys = y.mean(), y.std()

class TwoBranch(nn.Module):
    def __init__(self, dd, dfp):
        super().__init__()
        self.dense = nn.Sequential(nn.Linear(dd, 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(0.3),
                                   nn.Linear(512, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.2))
        self.fp = nn.Sequential(nn.Linear(dfp, 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(0.3),
                                nn.Linear(512, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(0.2))
        self.head = nn.Sequential(nn.Linear(384, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(0.1),
                                  nn.Linear(128, 1))
    def forward(self, xd, xf, mix=None):
        h = torch.cat([self.dense(xd), self.fp(xf)], 1)
        if mix is not None:
            lam, perm = mix; h = lam * h + (1 - lam) * h[perm]
        return self.head(h).squeeze(-1)

def train_one(Xd_tr, Xf_tr, ttr, Xd_va, Xf_va, yva, Xd_teG, Xf_teG, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = TwoBranch(Xd_tr.shape[1], Xf_tr.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    lossf = nn.L1Loss(); n = Xd_tr.size(0); best, bo, bt, wait = 1e9, None, None, 0
    for ep in range(EPOCHS):
        model.train(); pidx = torch.randperm(n, device=dev)
        for i in range(0, n - BS + 1, BS):
            idx = pidx[i:i+BS]
            xd, xf, tb = Xd_tr[idx], Xf_tr[idx], ttr[idx]
            lam = float(np.random.beta(ALPHA_MIX, ALPHA_MIX)); p2 = torch.randperm(xd.size(0), device=dev)
            tmix = lam * tb + (1 - lam) * tb[p2]
            opt.zero_grad(); lossf(model(xd, xf, mix=(lam, p2)), tmix).backward(); opt.step()
        sched.step(); model.eval()
        with torch.no_grad():
            pv = model(Xd_va, Xf_va).cpu().numpy() * ys + ym
        mae = mean_absolute_error(yva, pv)            # eval vs TRUE labels
        if mae < best - 1e-4:
            best, wait, bo = mae, 0, pv
            with torch.no_grad():
                bt = model(Xd_teG, Xf_teG).cpu().numpy() * ys + ym
        else:
            wait += 1
            if wait >= PATIENCE: break
    return best, bo, bt

oof = np.zeros(len(y)); test = np.zeros(len(Xf_te))
to = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
for f in range(N_FOLDS):
    tri, vai = folds != f, folds == f
    sc = StandardScaler().fit(Xd[tri])
    Xd_tr, Xf_tr = to(sc.transform(Xd[tri])), to(Xf[tri])
    ttr = to((ytilde[tri] - ym) / ys)               # train on DENOISED target
    Xd_va, Xf_va = to(sc.transform(Xd[vai])), to(Xf[vai])
    Xd_teG, Xf_teG = to(sc.transform(Xd_te)), to(Xf_te)
    vp, tp = [], []
    for s in range(N_SEEDS):
        _, bo, bt = train_one(Xd_tr, Xf_tr, ttr, Xd_va, Xf_va, y[vai], Xd_teG, Xf_teG, SEED*100 + s)
        vp.append(bo); tp.append(bt)
    oof[vai] = np.mean(vp, 0); test += np.mean(tp, 0) / N_FOLDS
    print(f"  fold{f} MAE {mean_absolute_error(y[vai], oof[vai]):.4f}", flush=True)
    del Xd_tr, Xf_tr, Xd_va, Xf_va, Xd_teG, Xf_teG, ttr
    if dev == "cuda": torch.cuda.empty_cache()

print(f"\nself-distill MLP2v OOF MAE {mean_absolute_error(y, oof):.4f}  (vs mlp2v 8.8107)", flush=True)
print("--- correlation with existing models (gate: stay < 0.92) ---", flush=True)
for n in ["mlp", "mlp2", "mlp2v", "gnn"]:
    o = np.load(f"oof_{n}.npy")
    print(f"  vs {n:5s}: {np.corrcoef(oof - y, o - y)[0,1]:.3f}", flush=True)
test = np.clip(test, y.min(), y.max())
np.save("oof_distill.npy", oof); np.save("test_distill.npy", test)
sub = pd.read_csv(f"{DATA}/sample_submission.csv")
sub["hERG_inhibition"] = sub["id"].map(pd.Series(test, index=test_idx)).to_numpy()
sub.to_csv("submission_distill.csv", index=False)
print("saved submission_distill.csv", flush=True)
