# 🏦 Banking Fraud Detection Pipeline with Outlier Capping & Precision-Recall Diagnostics

An end-to-end Machine Learning + Streamlit application for highly imbalanced credit-card fraud detection.

## Project Overview

The project safely handles numerical outliers, missing values, class imbalance, probability-based predictions, threshold tuning, and Precision-Recall diagnostics. Accuracy is intentionally treated as a secondary metric.

## Problem Statement

Fraud datasets often contain extreme numerical values and very few positive fraud examples. A naive model can achieve high accuracy by predicting nearly everything as legitimate. This project instead emphasizes Precision, Recall, F1-score, Average Precision (PR-AUC), and Precision-Recall curves.

## Features

- CSV upload and automatic/manual target detection
- Data exploration and validation
- Missing-value analysis
- IQR outlier capping without deleting transactions
- StandardScaler for numerical variables
- OneHotEncoder for categorical variables
- Stratified train/test split
- Class Weight, SMOTE, or no balancing
- Logistic Regression, Random Forest, HistGradientBoosting, optional XGBoost
- Precision, Recall, F1, PR-AUC, ROC-AUC, Accuracy
- Confusion matrix counts: TN, FP, FN, TP
- Interactive Precision-Recall curves
- Threshold slider from 0.01 to 0.99
- Automatic F1-maximizing threshold
- Single transaction prediction
- Batch CSV prediction + downloadable results
- Joblib model persistence
- Professional multi-page Streamlit dashboard

## Dataset

A typical dataset can look like:

```text
Time, V1, V2, ..., V28, Amount, Class
```

`Class=0` means legitimate and `Class=1` means fraud.

No dataset is bundled because the application is designed to accept the user's CSV through the UI. Put a dataset in `data/creditcard.csv` or upload it in Streamlit.

## Machine Learning Pipeline

```text
Raw Data
   ↓
Data Validation
   ↓
Stratified Train/Test Split
   ↓
Missing Value Handling
   ↓
IQR Outlier Capping
   ↓
Feature Scaling / One-Hot Encoding
   ↓
Class Imbalance Handling
   ↓
Model Training
   ↓
Probability Prediction
   ↓
Threshold Optimization
   ↓
PR Diagnostics
   ↓
Fraud Prediction
```

## Data Leakage Prevention

The implementation splits the data before fitting transformations. IQR bounds and scaling parameters are learned only from the training partition. SMOTE is placed inside an imbalanced-learn pipeline, so it is executed only during fitting on training data. The test partition remains untouched until evaluation.

## Why Outlier Capping?

An extreme value is not automatically an error. In fraud detection, unusual transaction amounts or feature values may be meaningful signals. Therefore, the project caps values outside the training-set IQR limits instead of deleting rows.

## Why Accuracy Is Not Enough

Suppose fraud is only 0.2% of all transactions. A model that predicts every transaction as legitimate can have about 99.8% accuracy while detecting zero fraud. Precision, Recall, F1, and PR-AUC give a more useful view of positive-class performance.

## Why Precision-Recall?

Precision measures how many transactions flagged as fraud are actually fraud. Recall measures how much of the actual fraud is detected. PR-AUC summarizes the precision-recall relationship across probability thresholds and is especially informative for rare positive classes.

## Threshold Tuning

The default classification threshold is not assumed to be optimal. The application lets the user select a threshold between 0.01 and 0.99 and also provides an F1-maximizing threshold. In a real banking system, the final threshold should be chosen using business costs for false positives and false negatives.

## Models

1. Logistic Regression
2. Random Forest
3. HistGradientBoosting
4. XGBoost (optional; the application works without it)

## Imbalance Strategies

### Class Weight
Simple and fast. Penalizes minority-class mistakes more heavily when the estimator supports class weights.

### SMOTE
Creates synthetic minority samples during training. It can improve minority learning, but may be less suitable when feature semantics make interpolation unrealistic.

### None
Useful as a baseline.

## Evaluation Metrics

Primary:
- Precision
- Recall
- F1-score
- Average Precision / PR-AUC

Secondary:
- ROC-AUC
- Accuracy

Also reported:
- TN, FP, FN, TP

## Streamlit Pages

- Dashboard
- Data Explorer
- Preprocessing
- Model Training
- Model Comparison
- PR Diagnostics
- Fraud Prediction

## Installation

```bash
git clone <repository-url>
cd banking-fraud-detection
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

If you do not want XGBoost, remove/comment its line from `requirements.txt`; the application will still work.

## Run

```bash
streamlit run app.py
```

Then upload the CSV from the sidebar.

## Project Structure

```text
banking-fraud-detection/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── README.md
├── models/
│   └── saved_models/
│       └── README.md
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── outlier.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   ├── prediction.py
│   └── utils.py
├── pages/
│   ├── 1_Data_Explorer.py
│   ├── 2_Preprocessing.py
│   ├── 3_Model_Training.py
│   ├── 4_Model_Comparison.py
│   ├── 5_PR_Diagnostics.py
│   └── 6_Fraud_Prediction.py
└── notebooks/
    └── exploratory_analysis.ipynb
```

## Error Handling

The app handles missing datasets, empty/invalid CSVs, target selection issues, single-class targets, missing prediction features, untrained models, unavailable XGBoost, and many SMOTE failures with user-facing Streamlit messages.

## Model Persistence

Each trained model is stored as a Joblib bundle. The bundle includes the complete fitted preprocessing/model pipeline, evaluation data needed by the dashboard, selected threshold, model name, balancing method, target column, and feature columns. `best_model.joblib` is selected by highest PR-AUC.

## Interview Demonstration

1. Upload the credit-card CSV.
2. Show the severe class imbalance on Data Explorer.
3. Explain why accuracy is not the primary metric.
4. Open Preprocessing and explain training-only IQR capping.
5. Train Logistic Regression and Random Forest with Class Weight.
6. Train another model with SMOTE.
7. Compare PR-AUC, Recall, Precision, and F1.
8. Open PR Diagnostics and demonstrate the threshold slider.
9. Explain the precision-recall trade-off.
10. Use Fraud Prediction for one transaction.
11. Upload a batch CSV and download `fraud_predictions.csv`.

## Future Enhancements

- SHAP explainability
- Real-time transaction monitoring
- Database integration
- REST API deployment
- Alerting
- Scheduled model retraining
- Data/model drift detection
- Cost-sensitive threshold optimization
- Model registry and experiment tracking
