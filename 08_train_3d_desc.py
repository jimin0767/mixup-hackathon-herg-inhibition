"""New-decorrelated-signal attempt #2: 3D conformer descriptors (WHIM + AUTOCORR3D +
GETAWAY = 467 dims). Parallel featurization across all cores, then LightGBM L1 5-fold
for the decorrelation gate. Reuses folds.npy. Pure RDKit, rules-clean.
Note: Colab T4 has ~2 cores -> precompute/cache the descriptors there."""
import time, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from joblib import Parallel, delayed
RDLogger.DisableLog("rdApp.*")

DATA, SEED, N_FOLDS, DIM = "00_data/open", 42, 5, 467

def feat3d(s):
    try:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            return np.zeros(DIM, np.float32)
        m = Chem.AddHs(m)
        p = AllChem.ETKDGv3(); p.randomSeed = 42
        if AllChem.EmbedMolecule(m, p) != 0:
            return np.zeros(DIM, np.float32)
        try:
            AllChem.MMFFOptimizeMolecule(m, maxIters=200)
        except Exception:
            pass
        d = (list(rdMolDescriptors.CalcWHIM(m)) + list(rdMolDescriptors.CalcAUTOCORR3D(m))
             + list(rdMolDescriptors.CalcGETAWAY(m)))
        a = np.array(d, np.float32)
        return a if a.shape[0] == DIM else np.zeros(DIM, np.float32)
    except Exception:
        return np.zeros(DIM, np.float32)

if __name__ == "__main__":
    import lightgbm as lgb
    from sklearn.metrics import mean_absolute_error
    canon = pd.read_csv(f"{DATA}/train/train_all_feature.csv", usecols=["id"])["id"].to_numpy()
    tr = pd.read_csv(f"{DATA}/train/train.csv").set_index("id").loc[canon]
    te = pd.read_csv(f"{DATA}/test/test_all_feature.csv", usecols=["id", "smiles"])
    y = tr["hERG_inhibition"].to_numpy(np.float32); folds = np.load("folds.npy")

    t = time.time()
    Xtr = np.vstack(Parallel(n_jobs=-1, batch_size=64)(delayed(feat3d)(s) for s in tr["smiles"]))
    Xte = np.vstack(Parallel(n_jobs=-1, batch_size=64)(delayed(feat3d)(s) for s in te["smiles"]))
    Xtr[~np.isfinite(Xtr)] = np.nan; Xte[~np.isfinite(Xte)] = np.nan      # LightGBM handles NaN
    nfail = int((np.nan_to_num(Xtr) == 0).all(1).sum())
    print(f"3D feat train{Xtr.shape} test{Xte.shape} in {time.time()-t:.0f}s | failed rows: {nfail}", flush=True)
    np.save("X3d_train.npy", Xtr); np.save("X3d_test.npy", Xte)          # cache for reuse

    params = dict(objective="regression_l1", n_estimators=3000, learning_rate=0.03, num_leaves=63,
                  min_child_samples=100, subsample=0.7, subsample_freq=1, colsample_bytree=0.6,
                  reg_lambda=10.0, reg_alpha=1.0, n_jobs=-1, random_state=SEED, verbosity=-1)
    oof = np.zeros(len(y)); test = np.zeros(len(Xte))
    for f in range(N_FOLDS):
        tri, vai = folds != f, folds == f
        m = lgb.LGBMRegressor(**params)
        m.fit(Xtr[tri], y[tri], eval_set=[(Xtr[vai], y[vai])], eval_metric="mae",
              callbacks=[lgb.early_stopping(150), lgb.log_evaluation(0)])
        oof[vai] = m.predict(Xtr[vai]); test += m.predict(Xte) / N_FOLDS
        print(f"  fold{f} MAE {mean_absolute_error(y[vai], oof[vai]):.4f}", flush=True)
    print(f"\n3D-desc LightGBM OOF MAE {mean_absolute_error(y, oof):.4f}", flush=True)
    print("--- GATE: error-correlation with existing models (want < ~0.88) ---", flush=True)
    for n in ["mlp", "mlp2v", "gnn"]:
        o = np.load(f"oof_{n}.npy")
        print(f"  vs {n:5s}: {np.corrcoef(oof - y, o - y)[0,1]:.3f}", flush=True)
    test = np.clip(test, y.min(), y.max())
    np.save("oof_3d.npy", oof); np.save("test_3d.npy", test)
    print("saved oof_3d.npy / test_3d.npy", flush=True)
