# EDA 결과 → 코드 반영 매핑

`EDA.pdf` / `리포트.pdf` 에 기록된 각 EDA 신호가 최종 파이프라인(`hERG_pipeline.ipynb` 및 `01_train_*.py` ~ `11_build_submission.py`)의 어느 결정으로 이어졌는지 일대일로 정리한 문서.

---

## 1. EDA 핵심 발견 요약

| # | 발견 | 출처 |
|---|---|---|
| 1 | 데이터 결측치 0개 (train/test 모두) | 리포트 §2.3 |
| 2 | 타겟 왜도 **-2.38**, 첨도 **7.95** (heavy-tail, 좌측 비대칭) | 리포트 §3.1 |
| 3 | 타겟 음수 값 비율 **29.2%** — 실험 노이즈성 자연 분포 | 리포트 §3.3, §3.5 |
| 4 | 타겟 68%가 0~20 구간에 집중, 100 초과 단 2개 | 리포트 §3.3 |
| 5 | Q-Q plot이 S자 → 정규분포 아님 | 리포트 §3.4 |
| 6 | 단일 피처 최고 상관계수 **0.273** (morgan_r2_bit_1791) — 단일 피처로 한계 | 리포트 §4.1 |
| 7 | RDKit Descriptor 일부 극단치 (≈ 1e21) | EDA |
| 8 | Fingerprint 평균 활성화 비율 **2.25%** (sparse) | 리포트 §4.4 |
| 9 | Descriptor 중 **std=0** 컬럼 7개 | 리포트 §7.3 (winning hint) |
| 10 | KS test로 일부 Morgan 비트가 train/test 분포 차이 (p < 0.05) | EDA, 리포트 §4.5 |
| 11 | TRAIN_21213의 SMILES = "0" (단일 문자) → outlier 의심 | 리포트 §5.3 |
| 12 | MolLogP, MolWt, TPSA 등이 타겟과 일관된 단조 관계 | 리포트 §6.2 |
| 13 | 베이스라인 (XGBoost, 전체 피처) Valid MAE **9.27** | 리포트 §1, §4.3 |
| 14 | 다음 단계 권장: Stratified K-Fold / Mixup / 모델 앙상블 | 리포트 §10 |

---

## 2. EDA → 코드 매핑

### 2.1  타겟 분포가 비정상 (heavy-tail, 좌측 비대칭, 음수 존재)

**EDA 발견 #2, #3, #4, #5** → 손실 함수, fold 분할, 후처리 전 영역에 영향.

| EDA 신호 | 코드 반영 | 위치 |
|---|---|---|
| heavy-tail + L1 평가 지표 | **모든 모델이 L1 loss** 사용 (MSE 아님) | `01_train_gbdt.py:28` `objective="regression_l1"`<br>`02_train_mlp.py:57` `nn.L1Loss()`<br>`04_train_gnn.py:93` `F.l1_loss(...)`<br>`06_train_altfp.py:37` `objective="regression_l1"`<br>etc. |
| 좌측 꼬리 균형 유지 | 타겟을 **10분위로 binning** 한 후 **StratifiedKFold** | `01_train_gbdt.py:21-25`<br>```bins = pd.qcut(y, 10, labels=False, duplicates="drop")```<br>```skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=42)``` |
| 음수 값은 노이즈, 정상 데이터 | **음수 제거하지 않음**. test 예측은 `[y.min, y.max]` 로 clip만. | `01_train_gbdt.py:33` (raw 사용)<br>`02_train_mlp.py:89` `test = np.clip(test, y.min(), y.max())`<br>`05_train_mlp2v.py:111` 동일<br>`11_build_submission.py:95` `recal_test = np.clip(...)` |
| Q-Q plot S자 → 정규성 X, 로그 변환 불가 | **타겟 변환 안 함**, 대신 모델 출력은 z-score scaling 후 복원 | `02_train_mlp.py:35` `ym, ys = y.mean(), y.std()`<br>이후 `(y-ym)/ys` 로 학습, `pred*ys+ym` 로 복원 |

### 2.2  단일 피처 상관 약함 → 멀티 표현 학습

**EDA 발견 #6** (단일 피처 최고 0.273) → 표현(view) 다양화 전략.

| 표현 view | 스크립트 | OOF MAE |
|---|---|---|
| Descriptor + ChemBERTa (dense) | `02_train_mlp.py` | 9.01 |
| Descriptor + ChemBERTa + Fingerprint (두 갈래) | `03_train_mlp2.py` | 8.85 |
| 변동분 0인 컬럼 제거판 (Descriptor + FP) | `05_train_mlp2v.py` | **8.81** |
| 분자 그래프 (GIN) | `04_train_gnn.py` | 8.84 |
| 분자 그래프 (AttentiveFP) | `07_train_attentivefp.py` | 9.11 |
| 대체 fingerprint (MACCS+AtomPair+TT) | `06_train_altfp.py` | 9.11 |
| 3D conformer descriptor + LightGBM | `08_train_3d_desc.py` | 9.66 |
| 3D conformer descriptor + MLP | `09_train_3d_mlp.py` | 9.45 |
| 베이스라인 (LightGBM, 전체 tabular) | `01_train_gbdt.py` | 9.20 |
| Self-distill (denoised target) | `10_train_distill.py` | 8.29 * |

**잔차 상관 매트릭스에서 검증된 다양성**:
- MLP 계열끼리 0.90 ~ 0.97 (유사)
- GIN 만 다른 모델과 평균 0.88 (그래프 신호 다름)
- 3D-LGBM 이 다른 모델과 0.83 ~ 0.85 (가장 직교)
- → 단순히 모델 종류만 늘리는 게 아니라 **feature 공간 자체를 바꿔야** 다양성이 생긴다는 것을 확인

### 2.3  Descriptor 극단치 / 결측 처리

**EDA 발견 #7** (descriptor 일부 1e21까지 튐) → 모든 MLP에서 일관된 전처리.

```python
# 02_train_mlp.py:32-33,  03_train_mlp2.py:33-34,  05_train_mlp2v.py:40-41,
# 09_train_3d_mlp.py:20-21,  10_train_distill.py:38-39
lo, hi = np.nanpercentile(X, 0.5, 0), np.nanpercentile(X, 99.5, 0)
X = np.nan_to_num(np.clip(X, lo, hi))
```

- 0.5 / 99.5 percentile 윈저화 → 모델 학습 안정화
- `nan_to_num` → 혹시 모를 NaN을 0으로 (실측 결측은 없지만 percentile 계산 후 안전장치)

### 2.4  Fingerprint sparsity → 변동 적은 비트 제거

**EDA 발견 #8, #9** (FP 평균 2.25% 활성화, Descriptor 7개 std=0) → MLP2v(이 대회 winning hint).

```python
# 05_train_mlp2v.py:32-36
dense_keep = Xd.std(0) > 0                     # std=0 descriptor drop
p = Xf.mean(0)
fp_keep = (p > 0.005) & (p < 0.995)            # rare(<0.5%) & common(>99.5%) drop
Xd, Xd_te = Xd[:, dense_keep], Xd_te[:, dense_keep]
Xf, Xf_te = Xf[:, fp_keep], Xf_te[:, fp_keep]
```

| 효과 |
|---|
| Descriptor 7개 drop → 노이즈 입력 제거 |
| FP에서 거의 활성화되지 않는 비트와 거의 항상 활성화되는 비트 제거 → 변별력 없는 입력 줄이기 |
| MLP2v OOF MAE 8.81 (MLP2의 8.85보다 약간 개선) — 미세하지만 안정적 |

### 2.5  Mixup 권장 → 5개 MLP 모델 전부에 적용

**EDA 발견 #14** (리포트 §10: "Mixup 데이터 증강 실험") → 5개 모델에 input/manifold mixup.

| 모델 | mixup 종류 | 위치 |
|---|---|---|
| `02_train_mlp.py` | **input mixup** (Beta(0.4,0.4)) | line 63-66 |
| `03_train_mlp2.py` | **manifold mixup** (fusion 직후 latent에서) | line 53-54, 69-72 |
| `05_train_mlp2v.py` | manifold mixup (mlp2와 동일) | line 76-79 |
| `09_train_3d_mlp.py` | input mixup | line 49-51 |
| `10_train_distill.py` | manifold mixup (denoised target에) | line 69-71 |

- α=0.4 의 Beta 분포 → 적당한 보간 강도. 작은 α는 0/1에 치우쳐 mixup 효과 약함, 큰 α는 너무 흐려져 학습 신호 약해짐.

### 2.6  모델 앙상블 권장 → capped simplex + piecewise recal

**EDA 발견 #14** (리포트 §10: "모델 앙상블") → 마지막 셀의 **2단계 후처리**.

#### 2.6.1  Capped simplex blend
```python
# 11_build_submission.py:19,  30-33
MAX_W = 0.25  # per-model cap
cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
bnds = [(0.0, MAX_W)] * len(CANDS)
```
- 모델당 상한 25% → 최소 4개 모델이 contribute 해야 합 1.0
- distill 모델이 OOF만 보고 89%로 폭주하는 것을 방지 (자세한 이유는 §3)

#### 2.6.2  Piecewise-linear quantile recalibration (median, 4 knots)
```python
# 11_build_submission.py:84-91
knots = np.percentile(blend_oof, [20, 40, 60, 80])
def basis(p):
    return np.hstack([p.reshape(-1, 1)] + [np.maximum(0, p - k).reshape(-1, 1) for k in knots])
sc = StandardScaler().fit(basis(blend_oof))
qr = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(sc.transform(basis(blend_oof)), y)
```
- **median (quantile=0.5)** 은 MAE에 L1-optimal한 통계량
- 4-knot piecewise-linear basis → 단순 선형 보정보다 비선형 곡선까지 흡수
- StandardScaler → QR 수치 안정성

---

## 3. EDA에는 명시되지 않았던 추가 발견 — `submission_*.csv` 들의 실험으로 확인

EDA 단계에서는 알 수 없었던, 실제 모델/리더보드 실험으로 도출한 핵심 인사이트.

### 3.1  Self-distillation의 OOF→LB gap 함정

| 제출본 | distill 가중치 | OOF MAE | LB MAE | gap |
|---|---|---|---|---|
| v5 (4-model + piecewise recal) | 0% | 8.59 | 8.7609 | +0.17 |
| v6 (89% distill) | 89% | 8.23 | 8.7973 | **+0.57** |
| v7 (capped 25%) | 25% | 8.46 | 8.7317 | +0.27 |

- distill OOF는 train set의 noise 패턴을 흡수 → OOF는 좋아 보여도 test 분포에서 무너짐
- OOF 만 보고 simplex를 돌리면 89% distill에 몰빵 → LB 8.80 (v5보다 나쁨)
- **MAX_W = 0.25 cap**으로 distill 가중치를 강제 제한 → LB 8.7317 (최종 최고)

### 3.2  3D 모델의 역할은 "약하지만 직교"

| 모델 | 단독 OOF | cap 없이 simplex 가중치 | cap=0.25 시 가중치 |
|---|---|---|---|
| 3D-LGBM | 9.66 | 0% | 0% |
| 3D-MLP | 9.45 | 0% | **2.8%** |

- cap이 없으면 3D 모델은 가중치를 받지 못함 (단독 MAE가 너무 약함)
- cap이 강제하는 다양성 덕분에 3D-MLP가 작은 가중치를 받게 됨
- 잔차 상관이 다른 모델과 0.83 ~ 0.86으로 가장 낮은 신호이기 때문

### 3.3  Recalibration은 MAE에 직접 작용해야

- 평균 회귀 (least squares) 가 아니라 **median 회귀 (quantile=0.5)** → L1 loss에 직접 대응
- before recal: blend OOF MAE 8.4617
- after 4-knot piecewise recal: blend OOF MAE 8.4213
- 약 0.04 개선 — 작아 보이지만 leaderboard 노이즈(~0.005) 의 8배

---

## 4. 한 줄 요약

> **EDA가 알려준 신호 — heavy-tail target, 약한 단일 상관, sparse fingerprint, mixup 권장 — 을
> 각 스크립트에 그대로 반영하되, OOF에 속지 않도록 가중치를 제약(cap)하는 것이 최종 비책.**

리더보드 추이: 8.7828 → 8.7655 → 8.7609 → 8.7491 → **8.7317**.

---

## 부록 — 파일별 EDA 신호 적용 표

| 스크립트 | 적용된 EDA 신호 |
|---|---|
| `01_train_gbdt.py` | #2 stratified fold, #13 베이스라인 비교 |
| `02_train_mlp.py` | #2 L1 loss, #6 dense view, #7 percentile clip, #14 input mixup |
| `03_train_mlp2.py` | #2 L1 loss, #6 dense+FP two-branch, #7 clip, #14 manifold mixup, seed 3 평균 |
| `04_train_gnn.py` | #2 L1 loss, #6 그래프 view |
| `05_train_mlp2v.py` | #2 L1 loss, #6 + #9 variance filter, #8 FP sparsity filter, #7 clip, #14 mixup, seed 3 평균 |
| `06_train_altfp.py` | #2 L1, #6 alt fingerprint view |
| `07_train_attentivefp.py` | #2 L1, #6 attention graph view |
| `08_train_3d_desc.py` | #2 L1, #6 3D view |
| `09_train_3d_mlp.py` | #2 L1, #6 3D view + MLP, #14 input mixup |
| `10_train_distill.py` | #14 ensemble을 teacher로, #6 + #8 + #9 (mlp2v 베이스), #14 mixup |
| `11_build_submission.py` | #14 ensemble + recalibration (median QR), §3.1의 cap |
