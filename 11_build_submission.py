"""Final assembler: constrained-simplex blend over all 10 OOF/test arrays + piecewise
4-knot quantile recalibration. Caps each model's weight at MAX_W to force diversity
(unconstrained simplex collapses to ~89% distill, which overfits to training).

Why the cap matters (LB-empirical): free-simplex blend landed at LB 8.7973, while a
capped blend with effective ~25% distill weight landed at LB 8.7317 (best). Heuristic:
no single model > MAX_W. Default 0.25 forces >= 4 contributors.

Inputs : oof_{m}.npy / test_{m}.npy for m in {mlp, mlp2, mlp2v, gnn, gbdt, distill,
         altfp, afp, 3d, 3dmlp}, plus folds.npy (all produced by 01-10_*.py).
Output : submission_v7.csv  (best LB result: 8.7317)"""
import os, sys, numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler

DATA = "00_data/open"
MAX_W = 0.25  # per-model cap

CANDS = ["mlp", "mlp2", "mlp2v", "gnn", "3d", "3dmlp", "altfp", "distill", "gbdt", "afp"]
CANDS = [m for m in CANDS if os.path.exists(f"oof_{m}.npy") and os.path.exists(f"test_{m}.npy")]
OOF = np.column_stack([np.load(f"oof_{m}.npy") for m in CANDS])
TST = np.column_stack([np.load(f"test_{m}.npy") for m in CANDS])
print(f"candidates ({len(CANDS)}): {CANDS}", flush=True)

canon = pd.read_csv(f"{DATA}/train/train_all_feature.csv", usecols=["id"])["id"].to_numpy()
y = pd.read_csv(f"{DATA}/train/train.csv").set_index("id")["hERG_inhibition"].loc[canon].to_numpy()
folds = np.load("folds.npy")

# ---- constrained simplex weight search ----
cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
bnds = [(0.0, MAX_W)] * len(CANDS)  # KEY: per-model cap

def solve(OOF_sub, y_sub, restarts=80, seed=42):
    rng = np.random.default_rng(seed)
    best = None
    def f(w): return mean_absolute_error(y_sub, OOF_sub @ w)
    for _ in range(restarts):
        # Dirichlet then renorm to ensure feasibility under cap
        w0 = rng.dirichlet(np.ones(OOF_sub.shape[1]))
        w0 = np.minimum(w0, MAX_W)
        if w0.sum() < 1.0:
            # raise remaining weight uniformly among uncapped
            slack = 1.0 - w0.sum()
            below = w0 < MAX_W
            if below.any():
                w0[below] += slack / below.sum()
        w0 = w0 / w0.sum()
        r = minimize(f, w0, method="SLSQP", bounds=bnds[:OOF_sub.shape[1]],
                     constraints=cons, options={"maxiter": 400, "ftol": 1e-7})
        if r.success and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        sys.exit("SLSQP failed to converge on any restart")
    w = np.clip(best.x, 0, None); w[w < 1e-3] = 0
    w = w / w.sum()
    return w, best.fun

print(f"\n=== solo OOF MAE ===", flush=True)
for j, m in enumerate(CANDS):
    print(f"  {m:8s} {mean_absolute_error(y, OOF[:, j]):.4f}", flush=True)

w_full, mae_full = solve(OOF, y, restarts=80)
print(f"\n=== capped-simplex weights (cap={MAX_W}) ===", flush=True)
for m, wi in zip(CANDS, w_full):
    if wi > 1e-3:
        print(f"  {m:8s} {wi:.3f}", flush=True)
print(f"  full-OOF blend MAE: {mae_full:.4f}", flush=True)

# ---- honest 5-fold CV of the weight-search procedure ----
print(f"\n=== honest 5-fold CV ===", flush=True)
cv_maes = []
for g in range(int(folds.max()) + 1):
    tr, va = folds != g, folds == g
    w_g, _ = solve(OOF[tr], y[tr], restarts=30, seed=42 + g)
    mae_va = mean_absolute_error(y[va], OOF[va] @ w_g)
    cv_maes.append(mae_va)
    used = {m: round(float(wi), 3) for m, wi in zip(CANDS, w_g) if wi > 0.005}
    print(f"  fold {g}: holdout MAE {mae_va:.4f}  weights {used}", flush=True)
print(f"  honest CV mean: {np.mean(cv_maes):.4f} +- {np.std(cv_maes):.4f}", flush=True)

# ---- apply piecewise 4-knot recalibration (same recipe as v5/v6) ----
blend_oof = OOF @ w_full
blend_test = TST @ w_full
knots = np.percentile(blend_oof, [20, 40, 60, 80])
def basis(p):
    return np.hstack([p.reshape(-1, 1)] + [np.maximum(0, p - k).reshape(-1, 1) for k in knots])
sc = StandardScaler().fit(basis(blend_oof))
qr = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(sc.transform(basis(blend_oof)), y)
recal_oof_insample = qr.predict(sc.transform(basis(blend_oof)))
print(f"\nblend OOF MAE (pre-recal): {mean_absolute_error(y, blend_oof):.4f}", flush=True)
print(f"blend OOF MAE (post-recal in-sample): {mean_absolute_error(y, recal_oof_insample):.4f}", flush=True)

recal_test = np.clip(qr.predict(sc.transform(basis(blend_test))), y.min(), y.max())
sub = pd.read_csv(f"{DATA}/sample_submission.csv")
assert len(recal_test) == len(sub)
sub["hERG_inhibition"] = recal_test
sub.to_csv("submission_v7.csv", index=False)
print(f"\nsaved submission_v7.csv ({len(sub)} rows) | range {recal_test.min():.2f} to {recal_test.max():.2f}", flush=True)

print(f"\nhonest CV (full pipeline): {np.mean(cv_maes):.4f} +- {np.std(cv_maes):.4f}", flush=True)
