"""
Credit Card Fraud Detection — Competition Pipeline
====================================================
Metric: Average Precision (AP)
Strategy: Stratified K-Fold CV, multiple models, rank-based ensemble
"""

import numpy as np
import pandas as pd
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesClassifier
)

import lightgbm as lgb
import xgboost as xgb

# ── 1. Load Data ──────────────────────────────────────────────
print("=" * 60)
print("LOADING DATA")
print("=" * 60)

train = pd.read_csv('/Users/sushant/Downloads/CCFD/train.csv')
test = pd.read_csv('/Users/sushant/Downloads/CCFD/test.csv')

print(f"Train shape: {train.shape}")
print(f"Test shape:  {test.shape}")
print(f"\nFraud distribution in train:")
print(train['is_fraud'].value_counts())
fraud_rate = train['is_fraud'].mean()
print(f"Fraud rate: {fraud_rate:.6f} ({fraud_rate*100:.4f}%)")
print(f"\nMissing values train: {train.isnull().sum().sum()}")
print(f"Missing values test:  {test.isnull().sum().sum()}")

# ── 2. Feature Engineering ────────────────────────────────────
print("\n" + "=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

feature_cols = [c for c in train.columns if c not in ['id', 'is_fraud']]
print(f"Base features ({len(feature_cols)}): {feature_cols}")

def engineer_features(df):
    """Create additional features to improve fraud detection."""
    df = df.copy()
    
    # Log-transform Amount (right-skewed)
    df['Amount_log'] = np.log1p(df['Amount'])
    
    # Amount interactions with key PCA components
    for col in ['f01', 'f02', 'f03', 'f04', 'f05', 'f07', 'f10', 'f12', 'f14', 'f17']:
        df[f'Amount_x_{col}'] = df['Amount'] * df[col]
    
    # Time features (cyclical — 2-day window ~ 172800 seconds)
    df['Time_hour'] = (df['Time'] % 3600) / 3600  # fractional hour
    df['Time_day_phase'] = (df['Time'] % 86400) / 86400  # fractional day
    df['Time_sin'] = np.sin(2 * np.pi * df['Time'] / 86400)
    df['Time_cos'] = np.cos(2 * np.pi * df['Time'] / 86400)
    
    # Squared terms for top features (capture non-linearity for linear models)
    for col in ['f01', 'f02', 'f03', 'f04', 'f05', 'f10', 'f12', 'f14', 'f17']:
        df[f'{col}_sq'] = df[col] ** 2

    # Absolute values (magnitude matters for some PCA components)
    for col in ['f01', 'f02', 'f03', 'f04', 'f05']:
        df[f'{col}_abs'] = df[col].abs()
    
    # Pairwise interactions between top features
    df['f01_x_f03'] = df['f01'] * df['f03']
    df['f01_x_f05'] = df['f01'] * df['f05']
    df['f02_x_f04'] = df['f02'] * df['f04']
    df['f10_x_f14'] = df['f10'] * df['f14']
    df['f12_x_f17'] = df['f12'] * df['f17']
    
    return df

train_fe = engineer_features(train)
test_fe = engineer_features(test)

all_feature_cols = [c for c in train_fe.columns if c not in ['id', 'is_fraud']]
print(f"Total features after engineering: {len(all_feature_cols)}")

X = train_fe[all_feature_cols].values
y = train_fe['is_fraud'].values
X_test = test_fe[all_feature_cols].values
test_ids = test['id'].values

# ── 3. Cross-Validation Setup ─────────────────────────────────
N_SPLITS = 5
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

results = {}

# ── 4. Model 1: Logistic Regression (balanced) ────────────────
print("\n" + "=" * 60)
print("MODEL 1: Logistic Regression (balanced, engineered features)")
print("=" * 60)

oof_lr = np.zeros(len(X))
test_preds_lr = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]
    
    scaler = RobustScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    
    model = LogisticRegression(
        class_weight='balanced', max_iter=2000, C=0.01,
        solver='lbfgs', random_state=42
    )
    model.fit(X_tr_s, y_tr)
    
    oof_lr[val_idx] = model.predict_proba(X_val_s)[:, 1]
    test_preds_lr += model.predict_proba(X_test_s)[:, 1] / N_SPLITS
    
    fold_ap = average_precision_score(y_val, oof_lr[val_idx])
    print(f"  Fold {fold+1}: AP = {fold_ap:.6f}")

lr_ap = average_precision_score(y, oof_lr)
print(f"  Overall OOF AP: {lr_ap:.6f}")
results['Logistic Regression'] = lr_ap

# ── 5. Model 2: LightGBM ──────────────────────────────────────
print("\n" + "=" * 60)
print("MODEL 2: LightGBM (tuned for imbalanced)")
print("=" * 60)

# Calculate scale_pos_weight
n_neg = (y == 0).sum()
n_pos = (y == 1).sum()
spw = n_neg / n_pos
print(f"  scale_pos_weight: {spw:.1f}")

lgb_params = {
    'objective': 'binary',
    'metric': 'average_precision',
    'boosting_type': 'gbdt',
    'n_estimators': 3000,
    'learning_rate': 0.01,
    'num_leaves': 63,
    'max_depth': 7,
    'min_child_samples': 20,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'scale_pos_weight': spw,
    'random_state': 42,
    'n_jobs': -1,
    'verbose': -1,
}

oof_lgb = np.zeros(len(X))
test_preds_lgb = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]
    
    model = lgb.LGBMClassifier(**lgb_params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)]
    )
    
    oof_lgb[val_idx] = model.predict_proba(X_val)[:, 1]
    test_preds_lgb += model.predict_proba(X_test)[:, 1] / N_SPLITS
    
    fold_ap = average_precision_score(y_val, oof_lgb[val_idx])
    print(f"  Fold {fold+1}: AP = {fold_ap:.6f}")

lgb_ap = average_precision_score(y, oof_lgb)
print(f"  Overall OOF AP: {lgb_ap:.6f}")
results['LightGBM'] = lgb_ap

# ── 6. Model 3: XGBoost ───────────────────────────────────────
print("\n" + "=" * 60)
print("MODEL 3: XGBoost (tuned for imbalanced)")
print("=" * 60)

xgb_params = {
    'objective': 'binary:logistic',
    'eval_metric': 'aucpr',
    'n_estimators': 3000,
    'learning_rate': 0.01,
    'max_depth': 6,
    'min_child_weight': 5,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'scale_pos_weight': spw,
    'random_state': 42,
    'n_jobs': -1,
    'verbosity': 0,
    'tree_method': 'hist',
}

oof_xgb = np.zeros(len(X))
test_preds_xgb = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]
    
    model = xgb.XGBClassifier(**xgb_params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    
    oof_xgb[val_idx] = model.predict_proba(X_val)[:, 1]
    test_preds_xgb += model.predict_proba(X_test)[:, 1] / N_SPLITS
    
    fold_ap = average_precision_score(y_val, oof_xgb[val_idx])
    print(f"  Fold {fold+1}: AP = {fold_ap:.6f}")

xgb_ap = average_precision_score(y, oof_xgb)
print(f"  Overall OOF AP: {xgb_ap:.6f}")
results['XGBoost'] = xgb_ap

# ── 7. Model 4: LightGBM (different hyperparams for diversity) ─
print("\n" + "=" * 60)
print("MODEL 4: LightGBM v2 (DART boosting, more diversity)")
print("=" * 60)

lgb_params2 = {
    'objective': 'binary',
    'metric': 'average_precision',
    'boosting_type': 'gbdt',
    'n_estimators': 2000,
    'learning_rate': 0.02,
    'num_leaves': 31,
    'max_depth': 5,
    'min_child_samples': 50,
    'subsample': 0.7,
    'colsample_bytree': 0.6,
    'reg_alpha': 1.0,
    'reg_lambda': 5.0,
    'scale_pos_weight': spw,
    'random_state': 123,
    'n_jobs': -1,
    'verbose': -1,
}

oof_lgb2 = np.zeros(len(X))
test_preds_lgb2 = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]
    
    model = lgb.LGBMClassifier(**lgb_params2)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)]
    )
    
    oof_lgb2[val_idx] = model.predict_proba(X_val)[:, 1]
    test_preds_lgb2 += model.predict_proba(X_test)[:, 1] / N_SPLITS
    
    fold_ap = average_precision_score(y_val, oof_lgb2[val_idx])
    print(f"  Fold {fold+1}: AP = {fold_ap:.6f}")

lgb2_ap = average_precision_score(y, oof_lgb2)
print(f"  Overall OOF AP: {lgb2_ap:.6f}")
results['LightGBM v2'] = lgb2_ap

# ── 8. Model 5: Extra Trees (another diverse base learner) ────
print("\n" + "=" * 60)
print("MODEL 5: Extra Trees Classifier")
print("=" * 60)

oof_et = np.zeros(len(X))
test_preds_et = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]
    
    model = ExtraTreesClassifier(
        n_estimators=1000,
        max_depth=12,
        min_samples_leaf=5,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_tr, y_tr)
    
    oof_et[val_idx] = model.predict_proba(X_val)[:, 1]
    test_preds_et += model.predict_proba(X_test)[:, 1] / N_SPLITS
    
    fold_ap = average_precision_score(y_val, oof_et[val_idx])
    print(f"  Fold {fold+1}: AP = {fold_ap:.6f}")

et_ap = average_precision_score(y, oof_et)
print(f"  Overall OOF AP: {et_ap:.6f}")
results['Extra Trees'] = et_ap

# ── 9. Rank-Based Ensemble ────────────────────────────────────
print("\n" + "=" * 60)
print("ENSEMBLE: Rank-based blending")
print("=" * 60)

from scipy.stats import rankdata

def rank_avg(*arrays):
    """Rank-average multiple prediction arrays."""
    ranks = [rankdata(a) for a in arrays]
    return np.mean(ranks, axis=0)

# Try different ensemble combinations and pick the best
# Start with all models
oof_all = {
    'LR': oof_lr,
    'LGB': oof_lgb,
    'XGB': oof_xgb,
    'LGB2': oof_lgb2,
    'ET': oof_et,
}
test_all = {
    'LR': test_preds_lr,
    'LGB': test_preds_lgb,
    'XGB': test_preds_xgb,
    'LGB2': test_preds_lgb2,
    'ET': test_preds_et,
}

# Full rank ensemble
oof_rank_all = rank_avg(oof_lr, oof_lgb, oof_xgb, oof_lgb2, oof_et)
ap_rank_all = average_precision_score(y, oof_rank_all)
print(f"  Rank ensemble (all 5):        AP = {ap_rank_all:.6f}")

# Boosting-only ensemble
oof_rank_boost = rank_avg(oof_lgb, oof_xgb, oof_lgb2)
ap_rank_boost = average_precision_score(y, oof_rank_boost)
print(f"  Rank ensemble (3 boosting):   AP = {ap_rank_boost:.6f}")

# LGB + XGB + LR
oof_rank_3 = rank_avg(oof_lgb, oof_xgb, oof_lr)
ap_rank_3 = average_precision_score(y, oof_rank_3)
print(f"  Rank ensemble (LGB+XGB+LR):   AP = {ap_rank_3:.6f}")

# Weighted probability ensemble (optimize weights via grid search on OOF)
print("\n  Optimizing weighted probability ensemble...")
best_ap = 0
best_weights = None
# Grid search over weight combinations
for w_lr in np.arange(0.0, 0.35, 0.05):
    for w_lgb in np.arange(0.1, 0.5, 0.05):
        for w_xgb in np.arange(0.1, 0.5, 0.05):
            for w_lgb2 in np.arange(0.0, 0.3, 0.05):
                w_et = 1.0 - w_lr - w_lgb - w_xgb - w_lgb2
                if w_et < 0 or w_et > 0.3:
                    continue
                oof_blend = (w_lr * oof_lr + w_lgb * oof_lgb + 
                           w_xgb * oof_xgb + w_lgb2 * oof_lgb2 + w_et * oof_et)
                ap = average_precision_score(y, oof_blend)
                if ap > best_ap:
                    best_ap = ap
                    best_weights = (w_lr, w_lgb, w_xgb, w_lgb2, w_et)

print(f"  Best weighted ensemble: AP = {best_ap:.6f}")
print(f"  Weights: LR={best_weights[0]:.2f}, LGB={best_weights[1]:.2f}, "
      f"XGB={best_weights[2]:.2f}, LGB2={best_weights[3]:.2f}, ET={best_weights[4]:.2f}")

# Determine best ensemble strategy
ensemble_scores = {
    'Rank All 5': (ap_rank_all, rank_avg(test_preds_lr, test_preds_lgb, test_preds_xgb, test_preds_lgb2, test_preds_et)),
    'Rank 3 Boosting': (ap_rank_boost, rank_avg(test_preds_lgb, test_preds_xgb, test_preds_lgb2)),
    'Rank LGB+XGB+LR': (ap_rank_3, rank_avg(test_preds_lgb, test_preds_xgb, test_preds_lr)),
    'Weighted Blend': (best_ap, best_weights[0]*test_preds_lr + best_weights[1]*test_preds_lgb + 
                       best_weights[2]*test_preds_xgb + best_weights[3]*test_preds_lgb2 + best_weights[4]*test_preds_et),
}

best_ensemble_name = max(ensemble_scores, key=lambda k: ensemble_scores[k][0])
best_ensemble_ap = ensemble_scores[best_ensemble_name][0]
best_test_preds = ensemble_scores[best_ensemble_name][1]

print(f"\n  BEST ENSEMBLE: {best_ensemble_name} with OOF AP = {best_ensemble_ap:.6f}")

# ── 10. Also track individual best ────────────────────────────
best_individual_name = max(results, key=results.get)
best_individual_ap = results[best_individual_name]

# Pick the overall best between individual and ensemble
if best_ensemble_ap > best_individual_ap:
    final_preds = best_test_preds
    final_name = f"Ensemble: {best_ensemble_name}"
    final_ap = best_ensemble_ap
else:
    # Use best individual model
    name_map = {
        'Logistic Regression': test_preds_lr,
        'LightGBM': test_preds_lgb,
        'XGBoost': test_preds_xgb,
        'LightGBM v2': test_preds_lgb2,
        'Extra Trees': test_preds_et,
    }
    final_preds = name_map[best_individual_name]
    final_name = best_individual_name
    final_ap = best_individual_ap

# ── 11. Generate Submission ───────────────────────────────────
print("\n" + "=" * 60)
print("GENERATING SUBMISSIONS")
print("=" * 60)

# Best submission
sub = pd.DataFrame({'id': test_ids, 'is_fraud': final_preds})
sub.to_csv('/Users/sushant/Downloads/CCFD/submission_best.csv', index=False)
print(f"  Best submission: {final_name} (OOF AP={final_ap:.6f})")
print(f"  Saved to: submission_best.csv")

# Also save individual model submissions for experimentation
sub_lgb = pd.DataFrame({'id': test_ids, 'is_fraud': test_preds_lgb})
sub_lgb.to_csv('/Users/sushant/Downloads/CCFD/submission_lgb.csv', index=False)

sub_xgb = pd.DataFrame({'id': test_ids, 'is_fraud': test_preds_xgb})
sub_xgb.to_csv('/Users/sushant/Downloads/CCFD/submission_xgb.csv', index=False)

sub_rank = pd.DataFrame({'id': test_ids, 'is_fraud': rank_avg(test_preds_lr, test_preds_lgb, test_preds_xgb, test_preds_lgb2, test_preds_et)})
sub_rank.to_csv('/Users/sushant/Downloads/CCFD/submission_rank_ensemble.csv', index=False)

print(f"  Also saved: submission_lgb.csv, submission_xgb.csv, submission_rank_ensemble.csv")

# ── 12. Summary ───────────────────────────────────────────────
print("\n" + "=" * 60)
print("FINAL SUMMARY (Stratified 5-Fold CV)")
print("=" * 60)

print(f"\n{'Model':<30} {'OOF AP':>10}")
print("-" * 42)
for name, ap in sorted(results.items(), key=lambda x: x[1], reverse=True):
    marker = " ◀ best individual" if name == best_individual_name else ""
    print(f"  {name:<28} {ap:>10.6f}{marker}")

print(f"\n{'Ensemble':<30} {'OOF AP':>10}")
print("-" * 42)
for name, (ap, _) in sorted(ensemble_scores.items(), key=lambda x: x[1][0], reverse=True):
    marker = " ◀ BEST" if name == best_ensemble_name else ""
    print(f"  {name:<28} {ap:>10.6f}{marker}")

print(f"\n  Reference: Logistic (balanced, no FE)    ~0.70")
print(f"  Reference: Default gradient boosting      ~0.54")
print(f"  ★ Our best: {final_name}  AP={final_ap:.6f}")

# Save results as JSON for the report
report_data = {
    'individual_models': results,
    'ensemble_scores': {k: v[0] for k, v in ensemble_scores.items()},
    'best_model': final_name,
    'best_ap': final_ap,
    'best_weights': best_weights if best_ensemble_ap > best_individual_ap else None,
    'fraud_rate': fraud_rate,
    'train_shape': list(train.shape),
    'test_shape': list(test.shape),
    'n_features_engineered': len(all_feature_cols),
}
with open('/Users/sushant/Downloads/CCFD/results.json', 'w') as f:
    json.dump(report_data, f, indent=2, default=str)

print("\nDone! Submit submission_best.csv to Kaggle.")
