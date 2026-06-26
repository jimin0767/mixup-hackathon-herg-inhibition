"""New-decorrelated-signal attempt #1: alternative fingerprints (MACCS + atom-pair +
topological-torsion) -- different substructure encodings than the provided Morgan FP.
Quick LightGBM L1 5-fold to read the GATE: is it decorrelated (<~0.88) from existing
models? If yes, worth a stronger model. Pure RDKit, rules-clean. Reuses folds.npy."""
import time, numpy as np, pandas as pd, lightgbm as lgb
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from sklearn.metrics import mean_absolute_error
RDLogger.DisableLog("rdApp.*")

DATA, SEED, N_FOLDS = "00_data/open", 42, 5
AP_SZ = TT_SZ = 1024
DIM = 167 + AP_SZ + TT_SZ

canon = pd.read_csv(f"{DATA}/train/train_all_feature.csv", usecols=["id"])["id"].to_numpy()
tr = pd.read_csv(f"{DATA}/train/train.csv").set_index("id").loc[canon]
te = pd.read_csv(f"{DATA}/test/test_all_feature.csv", usecols=["id", "smiles"])
y = tr["hERG_inhibition"].to_numpy(np.float32)
folds = np.load("folds.npy")

ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=AP_SZ)
tt_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=TT_SZ)
def feat(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None or m.GetNumAtoms() == 0:
        return np.zeros(DIM, np.float32)
    maccs = np.array(MACCSkeys.GenMACCSKeys(m), np.float32)
    ap = ap_gen.GetFingerprintAsNumPy(m).astype(np.float32)
    tt = tt_gen.GetFingerprintAsNumPy(m).astype(np.float32)
    return np.concatenate([maccs, ap, tt])

t = time.time()
Xtr = np.vstack([feat(s) for s in tr["smiles"]])
Xte = np.vstack([feat(s) for s in te["smiles"]])
print(f"alt-FP dims train{Xtr.shape} test{Xte.shape} built in {time.time()-t:.0f}s", flush=True)

params = dict(objective="regression_l1", n_estimators=3000, learning_rate=0.03, num_leaves=63,
              min_child_samples=100, subsample=0.7, subsample_freq=1, colsample_bytree=0.5,
              reg_lambda=10.0, reg_alpha=1.0, n_jobs=-1, random_state=SEED, verbosity=-1)
oof = np.zeros(len(y)); test = np.zeros(len(Xte))
for f in range(N_FOLDS):
    tri, vai = folds != f, folds == f
    m = lgb.LGBMRegressor(**params)
    m.fit(Xtr[tri], y[tri], eval_set=[(Xtr[vai], y[vai])], eval_metric="mae",
          callbacks=[lgb.early_stopping(150), lgb.log_evaluation(0)])
    oof[vai] = m.predict(Xtr[vai]); test += m.predict(Xte) / N_FOLDS
    print(f"  fold{f} MAE {mean_absolute_error(y[vai], oof[vai]):.4f}", flush=True)

print(f"\nalt-FP LightGBM OOF MAE {mean_absolute_error(y, oof):.4f}", flush=True)
print("--- GATE: error-correlation with existing models (want < ~0.88) ---", flush=True)
for n in ["mlp", "mlp2v", "gnn"]:
    o = np.load(f"oof_{n}.npy")
    print(f"  vs {n:5s}: {np.corrcoef(oof - y, o - y)[0,1]:.3f}", flush=True)
test = np.clip(test, y.min(), y.max())
np.save("oof_altfp.npy", oof); np.save("test_altfp.npy", test)
print("saved oof_altfp.npy / test_altfp.npy", flush=True)
