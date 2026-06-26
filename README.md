# hERG Inhibition Prediction — 제3회 MixUp Hackathon (🥈 2nd place / 우수상)

A 10-model stacking ensemble for the **hERG channel inhibition** regression track of the
3rd MixUp Hackathon (Dacon): predict % inhibition at 1 µM from molecular structure, scored by MAE.

> **Result: 🥈 2nd place (우수상) — best leaderboard MAE 8.7317** (`submission_v7.csv`).

## Approach

Ten decorrelated base models, stacked with a **capped-simplex blend** (each model ≤ 25 %
weight, to force diversity) plus **piecewise-quantile recalibration**:

- Gradient-boosted trees (LightGBM, MAE objective)
- MixUp-augmented MLPs (input- and latent-space MixUp) over ChemBERTa + RDKit features
- Two molecular **GNNs** built from SMILES — GIN and AttentiveFP
- Alternative fingerprints (MACCS + atom-pair + topological-torsion)
- 3D conformer descriptors (WHIM / AUTOCORR3D / GETAWAY via ETKDGv3 + MMFF)
- A self-distillation model trained on a denoised target

Key finding: the unconstrained OOF-optimal blend **overfits** (collapses onto the distill
model, OOF 8.28 → LB 8.80); capping every model at 25 % fixes it (LB **8.7317**).

Full write-up: [`00_info/리포트.pdf`](00_info/리포트.pdf) (12-page report) ·
EDA → modeling map: [`00_info/EDA_TO_CODE.md`](00_info/EDA_TO_CODE.md).

## Data (not included)

The competition data (~1.4 GB) is **not committed**. Download it from the Dacon / MixUp
Hackathon competition page and place it at `00_data/open/`:

```
00_data/open/
├── train/   train_all_feature.csv, train_chemberta_feature.csv,
│            train_rdkit_descriptor.csv, train_rdkit_fingerprint.csv
├── test/    test_all_feature.csv, test_chemberta_feature.csv, ...
├── train.csv
└── sample_submission.csv   ← included
```

## Pipeline

11 standalone scripts run in numeric order (also packaged as the single notebook
[`hERG_pipeline.ipynb`](hERG_pipeline.ipynb) — open and Run All):

```
01_train_gbdt.py        ─► folds.npy + oof_gbdt/test_gbdt        (run first — creates folds)
02 … 07                 ─► per-model oof_*/test_* arrays         (independent; parallelizable)
08_train_3d_desc.py     ─► X3d_*.npy + oof_3d/test_3d            (run before 09)
09_train_3d_mlp.py
10_train_distill.py     ─► needs oof from 02–05
11_build_submission.py  ─► submission_v7.csv                     (needs all 10 oof/test pairs)
```

The small `oof_*.npy` / `test_*.npy` arrays are committed, so you can rebuild the
submission in ~30 s **without retraining**:

```bash
python 11_build_submission.py
```

## Stack
`Python` · `PyTorch` · `PyTorch Geometric (GIN, AttentiveFP)` · `RDKit` · `LightGBM` · `Optuna` · `scikit-learn`

## Acknowledgements
The variance-filter step in `05_train_mlp2v.py` (dropping std = 0 descriptors and
rare/ubiquitous fingerprint bits) follows a hint shared by the competition's winning team.
