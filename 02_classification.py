"""
Census Bureau Income Classification Project
Step 2: Classification Model (XGBoost + Logistic Regression baseline)
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, roc_auc_score, confusion_matrix,
                             roc_curve, precision_recall_curve, average_precision_score,
                             ConfusionMatrixDisplay)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

# ── 1. Load preprocessed data ─────────────────────────────────────────────────
df = pd.read_parquet('data_preprocessed.parquet')
print(f"Loaded: {df.shape}")

# ── 2. Feature selection ──────────────────────────────────────────────────────
# Drop: label (raw), weight (sampling artifact), high-cardinality geo/detail codes,
#        year (only 94/95), and derived from target
DROP_COLS = ['label','weight','year',
             'detailed_industry_recode','detailed_occupation_recode',
             'state_of_previous_residence',   # 708 unknowns, ~50 categories
             'country_of_birth_father','country_of_birth_mother','country_of_birth_self',
             'detailed_household_and_family_stat',  # redundant with marital/household summary
             'live_in_this_house_1_year_ago',       # directly encodes migration
             'age_bucket',  # redundant with age (numeric)
             'edu_group',   # keep raw education for model, use this in EDA/viz only
             ]

TARGET = 'income_gt50k'

CAT_COLS = [
    'class_of_worker','education','enroll_in_edu_inst_last_wk','marital_stat',
    'major_industry_code','major_occupation_code','race','hispanic_origin','sex',
    'member_of_a_labor_union','reason_for_unemployment','full_or_part_time_employment_stat',
    'tax_filer_stat','region_of_previous_residence',
    'detailed_household_summary_in_household','citizenship',
    'fill_inc_questionnaire_for_veterans_admin','family_members_under_18',
]

NUM_COLS = [
    'age','wage_per_hour','capital_gains','capital_losses','dividends_from_stocks',
    'num_persons_worked_for_employer','veterans_benefits','weeks_worked_in_year',
    'capital_net','has_capital_activity','has_dividends','is_married',
    'own_business_or_self_employed',
]

feature_cols = CAT_COLS + NUM_COLS
X = df[feature_cols]
y = df[TARGET]

print(f"\nFeatures: {len(feature_cols)} ({len(CAT_COLS)} cat, {len(NUM_COLS)} num)")
print(f"Target balance: {y.mean():.3f} positive rate")

# ── 3. Train / test split (stratified) ───────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\nTrain: {X_train.shape[0]:,}  Test: {X_test.shape[0]:,}")

# ── 4. Preprocessing pipeline ─────────────────────────────────────────────────
cat_pipe = Pipeline([('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
num_pipe = Pipeline([('scaler', StandardScaler())])

preprocessor = ColumnTransformer([
    ('cat', cat_pipe, CAT_COLS),
    ('num', num_pipe, NUM_COLS),
])

# ── 5a. Logistic Regression (baseline) ───────────────────────────────────────
print("\n--- Logistic Regression (baseline) ---")
lr_pipe = Pipeline([
    ('pre', preprocessor),
    ('clf', LogisticRegression(max_iter=500, class_weight='balanced', C=0.1, random_state=42))
])
lr_pipe.fit(X_train, y_train)
y_pred_lr = lr_pipe.predict(X_test)
y_proba_lr = lr_pipe.predict_proba(X_test)[:,1]
print(classification_report(y_test, y_pred_lr, target_names=['<=50K','>50K']))
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba_lr):.4f}")
print(f"Avg Precision: {average_precision_score(y_test, y_proba_lr):.4f}")

# ── 5b. XGBoost (main model) ──────────────────────────────────────────────────
print("\n--- XGBoost ---")

# Encode cats for XGBoost (label encode; XGBoost handles ordinal naturally)
from sklearn.preprocessing import OrdinalEncoder
oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)

X_train_cat = pd.DataFrame(oe.fit_transform(X_train[CAT_COLS]), columns=CAT_COLS)
X_test_cat  = pd.DataFrame(oe.transform(X_test[CAT_COLS]), columns=CAT_COLS)
X_train_enc = pd.concat([X_train_cat, X_train[NUM_COLS].reset_index(drop=True)], axis=1)
X_test_enc  = pd.concat([X_test_cat,  X_test[NUM_COLS].reset_index(drop=True)],  axis=1)

scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
xgb = XGBClassifier(
    n_estimators=500, learning_rate=0.05, max_depth=6,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=scale_pos,
    eval_metric='logloss', random_state=42, n_jobs=-1,
    early_stopping_rounds=30,
)
xgb.fit(X_train_enc, y_train,
        eval_set=[(X_test_enc, y_test)],
        verbose=False)

y_pred_xgb   = xgb.predict(X_test_enc)
y_proba_xgb  = xgb.predict_proba(X_test_enc)[:,1]

print(classification_report(y_test, y_pred_xgb, target_names=['<=50K','>50K']))
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba_xgb):.4f}")
print(f"Avg Precision: {average_precision_score(y_test, y_proba_xgb):.4f}")

# ── 6. Save artifacts ─────────────────────────────────────────────────────────
import joblib
joblib.dump({'model': xgb, 'encoder': oe, 'cat_cols': CAT_COLS, 'num_cols': NUM_COLS},
             'xgb_model.joblib')
joblib.dump({'model': lr_pipe, 'cat_cols': CAT_COLS, 'num_cols': NUM_COLS},
             'lr_model.joblib')

# ── 7. Evaluation plots ───────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# ROC curves
ax = axes[0,0]
for name, proba in [('Logistic Regression', y_proba_lr), ('XGBoost', y_proba_xgb)]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
ax.plot([0,1],[0,1],'k--')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve', fontweight='bold'); ax.legend()

# Precision-Recall
ax = axes[0,1]
for name, proba in [('Logistic Regression', y_proba_lr), ('XGBoost', y_proba_xgb)]:
    p, r, _ = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    ax.plot(r, p, label=f'{name} (AP={ap:.3f})')
ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
ax.set_title('Precision-Recall Curve', fontweight='bold'); ax.legend()

# Confusion matrix - XGBoost
ax = axes[0,2]
cm = confusion_matrix(y_test, y_pred_xgb)
disp = ConfusionMatrixDisplay(cm, display_labels=['<=50K','>50K'])
disp.plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title('XGBoost Confusion Matrix', fontweight='bold')

# Feature importance (XGBoost)
ax = axes[1,0]
feat_names = list(X_train_enc.columns)
fi = pd.Series(xgb.feature_importances_, index=feat_names).sort_values(ascending=False).head(15)
fi[::-1].plot(kind='barh', ax=ax, color='#4C72B0')
ax.set_title('XGBoost Top 15 Feature Importances', fontweight='bold')
ax.set_xlabel('Importance score')

# Score distribution
ax = axes[1,1]
ax.hist(y_proba_xgb[y_test==0], bins=50, alpha=0.6, label='<=50K', density=True, color='#4C72B0')
ax.hist(y_proba_xgb[y_test==1], bins=50, alpha=0.6, label='>50K',  density=True, color='#DD8452')
ax.set_xlabel('Predicted Probability >50K')
ax.set_ylabel('Density')
ax.set_title('Score Distribution by True Class', fontweight='bold')
ax.legend()

# Threshold sensitivity
ax = axes[1,2]
thresholds = np.arange(0.1, 0.91, 0.05)
precisions, recalls, f1s = [], [], []
from sklearn.metrics import f1_score, precision_score, recall_score
for t in thresholds:
    yp = (y_proba_xgb >= t).astype(int)
    precisions.append(precision_score(y_test, yp, zero_division=0))
    recalls.append(recall_score(y_test, yp, zero_division=0))
    f1s.append(f1_score(y_test, yp, zero_division=0))
ax.plot(thresholds, precisions, label='Precision', marker='o', markersize=3)
ax.plot(thresholds, recalls,    label='Recall',    marker='s', markersize=3)
ax.plot(thresholds, f1s,        label='F1',        marker='^', markersize=3)
ax.axvline(0.5, color='k', linestyle='--', alpha=0.4, label='default=0.5')
ax.set_xlabel('Classification Threshold')
ax.set_title('Threshold Sensitivity (XGBoost)', fontweight='bold')
ax.legend()

plt.suptitle('Classification Model Evaluation', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('classification_results.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nClassification plots saved.")
