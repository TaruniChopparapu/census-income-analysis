# Census Bureau Income Classification & Segmentation Project

## Overview
This project addresses two objectives for a retail business client:
1. **Income Classification**: Predict whether an individual earns >$50K or ≤$50K
2. **Customer Segmentation**: Identify distinct demographic groups for targeted marketing

## Requirements
```
Python 3.10+
pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn, pyarrow, joblib
```

Install all dependencies:
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn pyarrow joblib
```

## Data Setup
Place the raw data files in the same directory:
- `census-bureau.data` — main dataset (comma-delimited, no header)
- `census-bureau.columns` — column names file

Update the path constants at the top of `01_eda_and_preprocessing.py` if needed.

## Execution Order

### Step 1: EDA & Preprocessing
```bash
python 01_eda_and_preprocessing.py
```
**Outputs:**
- `data_preprocessed.parquet` — cleaned, feature-engineered dataset
- `eda_plots.png` — exploratory analysis visualizations

### Step 2: Classification Model
```bash
python 02_classification.py
```
**Outputs:**
- `xgb_model.joblib` — trained XGBoost classifier + encoders
- `lr_model.joblib` — trained Logistic Regression pipeline (baseline)
- `classification_results.png` — ROC, PR curves, confusion matrix, feature importance

### Step 3: Segmentation Model
```bash
python 03_segmentation.py
```
**Outputs:**
- `segmentation_results.png` — PCA scatter, cluster profiles, comparisons
- `segment_profiles.csv` — per-segment summary statistics

## Key Results Summary

### Classification
| Model | ROC-AUC | Avg Precision | Notes |
|---|---|---|---|
| Logistic Regression | 0.945 | 0.613 | Baseline, interpretable |
| XGBoost | 0.953 | 0.673 | Best performer |

### Segmentation (7 clusters)
| Segment | N | %>50K | Profile |
|---|---|---|---|
| 0 | 15K | 1.7% | Elderly, retired, low activity |
| 1 | 17K | 3.4% | Working-age women, lower wage, unmarried |
| 2 | 17K | 21.6% | Educated women, higher wage, some capital |
| 3 | 10K | 30.6% | Married men, high income, capital activity |
| 4 | 65K | 6.7% | Large middle class, full-time employed |
| 5 | 72K | 0.2% | Children/minors — not marketing targets |
| 6 | 390 | 88.2% | Affluent investors — top-tier prospects |

## Project Structure
```
census_project/
├── 01_eda_and_preprocessing.py
├── 02_classification.py
├── 03_segmentation.py
├── README.md
├── data_preprocessed.parquet   (generated)
├── xgb_model.joblib            (generated)
├── lr_model.joblib             (generated)
├── eda_plots.png               (generated)
├── classification_results.png  (generated)
├── segmentation_results.png    (generated)
└── segment_profiles.csv        (generated)
```
