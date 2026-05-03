"""
Census Bureau Income Classification Project
Step 3: Segmentation Model (K-Means on embedded features)
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# ── 1. Load ───────────────────────────────────────────────────────────────────
df = pd.read_parquet('data_preprocessed.parquet')

# Use a subset of interpretable features for segmentation
SEG_CAT = ['class_of_worker','education','marital_stat','sex',
           'major_industry_code','tax_filer_stat','citizenship']
SEG_NUM = ['age','wage_per_hour','capital_gains','capital_losses',
           'dividends_from_stocks','weeks_worked_in_year',
           'num_persons_worked_for_employer','is_married',
           'has_capital_activity','has_dividends']

X_seg = df[SEG_CAT + SEG_NUM].copy()

# Encode categoricals
oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
X_cat_enc = oe.fit_transform(X_seg[SEG_CAT])
X_num_arr = X_seg[SEG_NUM].values.astype(float)

X_combined = np.hstack([X_cat_enc, X_num_arr])

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_combined)

# ── 2. Choose k via elbow + silhouette (sample for speed) ────────────────────
np.random.seed(42)
sample_idx = np.random.choice(len(X_scaled), size=20000, replace=False)
X_sample = X_scaled[sample_idx]

k_range = range(2, 9)
inertias, sil_scores = [], []
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=5, max_iter=200)
    labels = km.fit_predict(X_sample)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_sample, labels, sample_size=5000))
    print(f"  k={k}  inertia={km.inertia_:.0f}  silhouette={sil_scores[-1]:.4f}")

best_k = k_range.start + np.argmax(sil_scores)
print(f"\nBest k by silhouette: {best_k}")

# ── 3. Fit final KMeans on full data ─────────────────────────────────────────
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10, max_iter=300)
df['segment'] = km_final.fit_predict(X_scaled)
print(f"\nSegment distribution:\n{df['segment'].value_counts().sort_index()}")

# ── 4. Profile segments ───────────────────────────────────────────────────────
seg_profile = df.groupby('segment').agg(
    n=('segment','size'),
    pct_high_income=('income_gt50k','mean'),
    avg_age=('age','mean'),
    avg_weeks_worked=('weeks_worked_in_year','mean'),
    avg_wage_per_hr=('wage_per_hour','mean'),
    pct_married=('is_married','mean'),
    pct_has_capital=('has_capital_activity','mean'),
    avg_dividends=('dividends_from_stocks','mean'),
).round(3)

# Mode for categoricals
for col in ['sex','education','class_of_worker','major_industry_code']:
    seg_profile[f'mode_{col}'] = df.groupby('segment')[col].agg(lambda x: x.mode()[0])

print("\nSegment Profile:")
print(seg_profile.to_string())

# ── 5. PCA visualization ──────────────────────────────────────────────────────
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled[sample_idx])
seg_sample = df['segment'].values[sample_idx]

fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# PCA scatter
ax = axes[0, 0]
colors = ['#4C72B0','#DD8452','#55A868','#C44E52','#8172B2','#937860','#DA8BC3']
for seg in sorted(df['segment'].unique()):
    mask = seg_sample == seg
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], alpha=0.3, s=5,
               color=colors[seg], label=f'Seg {seg}')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
ax.set_title('PCA – Segments', fontweight='bold')
ax.legend(markerscale=3)

# Elbow / Silhouette
ax = axes[0, 1]
ax2 = ax.twinx()
ax.plot(list(k_range), inertias, 'b-o', label='Inertia')
ax2.plot(list(k_range), sil_scores, 'r-s', label='Silhouette')
ax.set_xlabel('k'); ax.set_ylabel('Inertia', color='b')
ax2.set_ylabel('Silhouette Score', color='r')
ax.set_title('Elbow & Silhouette', fontweight='bold')
ax.axvline(best_k, linestyle='--', alpha=0.4)
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1+lines2, labels1+labels2, loc='upper right')

# Segment size
ax = axes[0, 2]
sizes = df['segment'].value_counts().sort_index()
ax.bar([f'Seg {i}' for i in sizes.index], sizes.values,
       color=colors[:len(sizes)])
ax.set_title('Segment Sizes', fontweight='bold')
ax.set_ylabel('Count')

# % >50K per segment
ax = axes[1, 0]
income_rate = df.groupby('segment')['income_gt50k'].mean() * 100
ax.bar([f'Seg {i}' for i in income_rate.index], income_rate.values,
       color=colors[:len(income_rate)])
ax.set_title('% High Income (>50K) per Segment', fontweight='bold')
ax.set_ylabel('% >50K')

# Avg age + weeks worked
ax = axes[1, 1]
x = np.arange(best_k)
w = 0.35
bars1 = ax.bar(x - w/2, seg_profile['avg_age'], w, label='Avg Age', color='#4C72B0')
ax2b = ax.twinx()
bars2 = ax2b.bar(x + w/2, seg_profile['avg_weeks_worked'], w, label='Avg Weeks Worked', color='#DD8452')
ax.set_xticks(x); ax.set_xticklabels([f'Seg {i}' for i in range(best_k)])
ax.set_ylabel('Avg Age', color='#4C72B0')
ax2b.set_ylabel('Avg Weeks Worked', color='#DD8452')
ax.set_title('Age & Weeks Worked per Segment', fontweight='bold')
lines = [bars1[0], bars2[0]]
ax.legend(lines, ['Avg Age','Avg Weeks Worked'], loc='upper left')

# Pct married + capital activity
ax = axes[1, 2]
x = np.arange(best_k)
ax.bar(x - 0.2, seg_profile['pct_married']*100, 0.35, label='% Married', color='#55A868')
ax.bar(x + 0.2, seg_profile['pct_has_capital']*100, 0.35, label='% Has Capital Activity', color='#C44E52')
ax.set_xticks(x); ax.set_xticklabels([f'Seg {i}' for i in range(best_k)])
ax.set_ylabel('%')
ax.set_title('Married & Capital Activity per Segment', fontweight='bold')
ax.legend()

plt.suptitle('Customer Segmentation Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('segmentation_results.png', dpi=150, bbox_inches='tight')
plt.close()

# Save segment profiles
seg_profile.to_csv('segment_profiles.csv')
print("\nSegmentation plots and profiles saved.")
