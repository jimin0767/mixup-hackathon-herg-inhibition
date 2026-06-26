"""Safety-net model: LightGBM with L1 (MAE) objective, 5-fold CV.
Saves shared fold split, OOF + test predictions, and submission_gbdt.csv.
All paths relative (Colab-reproducible)."""
import time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import mean_absolute_error

DATA, SEED, N_FOLDS = "00_data/open", 42, 5
DROP = ["id", "smiles", "hERG_inhibition"]

t = time.time()
tr = pd.read_csv(f"{DATA}/train/train_all_feature.csv")
te = pd.read_csv(f"{DATA}/test/test_all_feature.csv")
feats = [c for c in tr.columns if c not in DROP]
X = tr[feats].to_numpy(np.float32)
y = tr["hERG_inhibition"].to_numpy(np.float32)
Xt = te[feats].to_numpy(np.float32)
print(f"loaded train{X.shape} test{Xt.shape} in {time.time()-t:.1f}s", flush=True)

# Stratified folds on binned target (heavy tails -> keep extremes balanced)
bins = pd.qcut(y, 10, labels=False, duplicates="drop")
skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
folds = np.zeros(len(y), int)
for f, (_, vi) in enumerate(skf.split(X, bins)):
    folds[vi] = f
np.save("folds.npy", folds)

params = dict(objective="regression_l1", n_estimators=8000, learning_rate=0.03,
              num_leaves=63, min_child_samples=100, subsample=0.7, subsample_freq=1,
              colsample_bytree=0.4, reg_lambda=10.0, reg_alpha=1.0,
              n_jobs=-1, random_state=SEED, verbosity=-1)

oof = np.zeros(len(y)); test = np.zeros(len(Xt))
for f in range(N_FOLDS):
    tri, vai = folds != f, folds == f
    m = lgb.LGBMRegressor(**params)
    m.fit(X[tri], y[tri], eval_set=[(X[vai], y[vai])], eval_metric="mae",
          callbacks=[lgb.early_stopping(200), lgb.log_evaluation(0)])
    oof[vai] = m.predict(X[vai])
    test += m.predict(Xt) / N_FOLDS
    print(f"  fold{f} MAE {mean_absolute_error(y[vai], oof[vai]):.4f} "
          f"best_iter {m.best_iteration_}", flush=True)

print(f"GBDT OOF MAE {mean_absolute_error(y, oof):.4f}", flush=True)
np.save("oof_gbdt.npy", oof); np.save("test_gbdt.npy", test)
sub = pd.read_csv(f"{DATA}/sample_submission.csv")
sub["hERG_inhibition"] = test
sub.to_csv("submission_gbdt.csv", index=False)
print("saved submission_gbdt.csv", flush=True)
