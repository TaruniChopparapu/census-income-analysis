"""
Census Bureau Income Classification Project
Step 1: EDA and Preprocessing
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load ──────────────────────────────────────────────────────────────────
COLS = [
    'age','class_of_worker','detailed_industry_recode','detailed_occupation_recode',
    'education','wage_per_hour','enroll_in_edu_inst_last_wk','marital_stat',
    'major_industry_code','major_occupation_code','race','hispanic_origin','sex',
    'member_of_a_labor_union','reason_for_unemployment','full_or_part_time_employment_stat',
    'capital_gains','capital_losses','dividends_from_stocks','tax_filer_stat',
    'region_of_previous_residence','state_of_previous_residence',
    'detailed_household_and_family_stat','detailed_household_summary_in_household',
    'weight','migration_code_change_in_msa','migration_code_change_in_reg',
    'migration_code_move_within_reg','live_in_this_house_1_year_ago',
    'migration_prev_res_in_sunbelt','num_persons_worked_for_employer',
    'family_members_under_18','country_of_birth_father','country_of_birth_mother',
    'country_of_birth_self','citizenship','own_business_or_self_employed',
    'fill_inc_questionnaire_for_veterans_admin','veterans_benefits','weeks_worked_in_year',
    'year','label'
]

df = pd.read_csv('census-bureau.data', header=None, names=COLS)
for c in df.select_dtypes(include=['object']).columns:
    df[c] = df[c].astype(str).str.strip()

print(f"Dataset shape: {df.shape}")
print(f"\nClass balance:\n{df['label'].value_counts()}")
print(f"\nClass balance (%):\n{df['label'].value_counts(normalize=True).mul(100).round(1)}")

# ── 2. Drop duplicates ────────────────────────────────────────────────────────
n_before = len(df)
df = df.drop_duplicates()
print(f"\nDropped {n_before - len(df)} duplicate rows. New shape: {df.shape}")

# ── 3. Handle ?-missing ───────────────────────────────────────────────────────
# Migration columns: 50% missing → drop them (they encode "didn't move")
MIGRATION_COLS = ['migration_code_change_in_msa','migration_code_change_in_reg',
                  'migration_code_move_within_reg','migration_prev_res_in_sunbelt']
df.drop(columns=MIGRATION_COLS, inplace=True)

# country_of_birth: replace ? with 'Unknown'
for c in ['country_of_birth_father','country_of_birth_mother','country_of_birth_self']:
    df[c] = df[c].replace('?', 'Unknown')

# state_of_previous_residence: replace ? with 'Unknown'
df['state_of_previous_residence'] = df['state_of_previous_residence'].replace('?', 'Unknown')

# ── 4. Feature engineering ─────────────────────────────────────────────────────
# Binary target
df['income_gt50k'] = (df['label'] == '50000+.').astype(int)

# Capital features
df['capital_net'] = df['capital_gains'] - df['capital_losses']
df['has_capital_activity'] = ((df['capital_gains'] > 0) | (df['capital_losses'] > 0)).astype(int)
df['has_dividends'] = (df['dividends_from_stocks'] > 0).astype(int)

# Education grouping
edu_map = {
    'Children': 'No Diploma', 'Less than 1st grade': 'No Diploma',
    '1st 2nd 3rd or 4th grade': 'No Diploma', '5th or 6th grade': 'No Diploma',
    '7th and 8th grade': 'No Diploma', '9th grade': 'No Diploma',
    '10th grade': 'No Diploma', '11th grade': 'No Diploma', '12th grade no diploma': 'No Diploma',
    'High school graduate': 'HS Grad',
    'Some college but no degree': 'Some College',
    'Associates degree-occup /vocational': 'Associates',
    'Associates degree-academic program': 'Associates',
    'Bachelors degree(BA AB BS)': 'Bachelors',
    'Masters degree(MA MS MEng MEd MSW MBA)': 'Graduate',
    'Prof school degree (MD DDS DVM LLB JD)': 'Graduate',
    'Doctorate degree(PhD EdD)': 'Graduate',
}
df['edu_group'] = df['education'].map(edu_map).fillna('Other')

# Age bucket
df['age_bucket'] = pd.cut(df['age'], bins=[0,18,25,35,45,55,65,120],
                          labels=['<18','18-25','25-35','35-45','45-55','55-65','65+'])

# Marital simplified
df['is_married'] = df['marital_stat'].str.contains('Married', case=False, na=False).astype(int)

print("\nFeature engineering complete.")
print(f"Final columns: {df.shape[1]}")

# ── 5. EDA Plots ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14))
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# 5a. Class imbalance
ax0 = fig.add_subplot(gs[0, 0])
counts = df['income_gt50k'].value_counts()
ax0.bar(['<=50K', '>50K'], counts.values, color=['#4C72B0','#DD8452'])
ax0.set_title('Income Class Distribution', fontweight='bold')
ax0.set_ylabel('Count')
for i, v in enumerate(counts.values):
    ax0.text(i, v + 500, f'{v:,}', ha='center', fontsize=9)

# 5b. Age distribution
ax1 = fig.add_subplot(gs[0, 1])
df.groupby('income_gt50k')['age'].plot(kind='hist', bins=30, alpha=0.6, ax=ax1,
                                        legend=True, density=True)
ax1.set_title('Age Distribution by Income', fontweight='bold')
ax1.set_xlabel('Age')
ax1.legend(['<=50K', '>50K'])

# 5c. Education vs income rate
ax2 = fig.add_subplot(gs[0, 2])
edu_rate = df.groupby('edu_group')['income_gt50k'].mean().sort_values()
ax2.barh(edu_rate.index, edu_rate.values * 100, color='#4C72B0')
ax2.set_title('>50K Rate by Education', fontweight='bold')
ax2.set_xlabel('% earning >50K')

# 5d. Weeks worked
ax3 = fig.add_subplot(gs[1, 0])
df.groupby('income_gt50k')['weeks_worked_in_year'].plot(kind='hist', bins=20, alpha=0.6,
                                                          ax=ax3, density=True)
ax3.set_title('Weeks Worked by Income', fontweight='bold')
ax3.set_xlabel('Weeks worked / year')
ax3.legend(['<=50K', '>50K'])

# 5e. Sex
ax4 = fig.add_subplot(gs[1, 1])
sex_rate = df.groupby('sex')['income_gt50k'].mean() * 100
ax4.bar(sex_rate.index, sex_rate.values, color=['#DD8452','#4C72B0'])
ax4.set_title('>50K Rate by Sex', fontweight='bold')
ax4.set_ylabel('% >50K')

# 5f. Capital gains (log)
ax5 = fig.add_subplot(gs[1, 2])
cap_pos = df[df['capital_gains'] > 0]['capital_gains']
ax5.hist(np.log1p(cap_pos), bins=30, color='#4C72B0', alpha=0.8)
ax5.set_title('Log Capital Gains (>0)', fontweight='bold')
ax5.set_xlabel('log(capital gains + 1)')

# 5g. Marital status
ax6 = fig.add_subplot(gs[2, 0])
marital_rate = df.groupby('marital_stat')['income_gt50k'].mean().sort_values()
ax6.barh(marital_rate.index, marital_rate.values * 100, color='#55A868')
ax6.set_title('>50K Rate by Marital Status', fontweight='bold')
ax6.set_xlabel('% earning >50K')

# 5h. Race
ax7 = fig.add_subplot(gs[2, 1])
race_rate = df.groupby('race')['income_gt50k'].mean().sort_values()
ax7.barh(race_rate.index, race_rate.values * 100, color='#C44E52')
ax7.set_title('>50K Rate by Race', fontweight='bold')
ax7.set_xlabel('% earning >50K')

# 5i. Age bucket
ax8 = fig.add_subplot(gs[2, 2])
age_rate = df.groupby('age_bucket', observed=True)['income_gt50k'].mean() * 100
ax8.bar(age_rate.index.astype(str), age_rate.values, color='#8172B2')
ax8.set_title('>50K Rate by Age Bucket', fontweight='bold')
ax8.set_ylabel('% >50K')
ax8.set_xlabel('Age Group')

fig.suptitle('Census Bureau Income Data – Exploratory Analysis', fontsize=16, fontweight='bold', y=1.01)
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nEDA plots saved.")

# ── 6. Save preprocessed data ─────────────────────────────────────────────────
df.to_parquet('data_preprocessed.parquet', index=False)
print("Preprocessed data saved.")
