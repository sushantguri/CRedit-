# Credit Card Fraud Detection

Solution for the **Credit Card Fraud Detection (NS-7762)** Kaggle competition, scored by **Average Precision** (`average_precision_score`) on highly imbalanced transactions (~0.1725% fraud).

## Approach
1. **Feature Engineering** (`30` → `64` features in `fraud_detection.py`):
   - `Amount_log = log1p(Amount)` and interactions between `Amount` and key anonymized PCA components (`f01`–`f05`, `f07`, `f10`, `f12`, `f14`, `f17`)
   - Cyclical `Time` encodings (`Time_hour`, `Time_day_phase`, `Time_sin`, `Time_cos`)
   - Non-linear & pairwise terms (squared features, absolute magnitudes for `f01`–`f05`, and pairwise products)
2. **Validation**: 5-fold Stratified Cross-Validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`).
3. **Models**:
   - Logistic Regression (`class_weight='balanced'`, `RobustScaler`)
   - LightGBM (two configurations with `scale_pos_weight=578.5`)
   - XGBoost (`tree_method='hist'`, `eval_metric='aucpr'`, `scale_pos_weight=578.5`)
   - Extra Trees (`class_weight='balanced'`)
   - Rank-based and weighted probability blends

## 5-Fold Stratified CV Results

| Model / Ensemble | OOF Average Precision |
|---|---:|
| **XGBoost (best)** | **0.871744** |
| Weighted Blend | 0.856582 |
| Rank Ensemble (All 5) | 0.839653 |
| LightGBM v2 | 0.835170 |
| Rank Ensemble (3 Boosting) | 0.834054 |
| Extra Trees | 0.831835 |
| Rank Ensemble (LGB + XGB + LR) | 0.830073 |
| LightGBM v1 | 0.733182 |
| Logistic Regression | 0.729652 |

## Usage

Place `train.csv`, `test.csv`, and `sample_submission.csv` in the project directory (ignored by git), then run:

```bash
pip install -r requirements.txt
python3 fraud_detection.py
python3 validate_submission.py submission_best.csv
```
