# SME Credit Risk Predictor

An interpretable, AI-based early-warning framework that predicts SME loan default probability and analyses loan default trends in the Sri Lankan banking industry. Benchmarks traditional statistical models against modern ML/ensemble approaches with SHAP-based explainability.

---

## Objectives

1. Analyse SME loan default patterns and trends across sectors, regions, and time.
2. Engineer borrower-level, behavioural, and macroeconomic features predictive of default.
3. Quantify the impact of Sri Lankan macroeconomic conditions (AWPLR, inflation, GDP) on SME credit risk.
4. Compare logistic regression baselines against ML models (Decision Tree, Random Forest, XGBoost, AdaBoost).
5. Evaluate models using ROC-AUC, PR-AUC, KS statistic, and calibration — optimising for default-class recall.
6. Deliver a SHAP-based interpretability layer and a risk-tiering early-warning scheme.

---

## Repository Structure

```
sme-credit-risk-predictor/
├── data/
│   ├── raw/              # untouched source data (never edited)
│   ├── interim/          # cleaned, not yet feature-engineered
│   └── processed/        # model-ready datasets
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_ml_models.ipynb
│   ├── 05_ensembles_tuning.ipynb
│   └── 06_interpretability.ipynb
├── src/
│   ├── data_prep.py      # cleaning & feature engineering functions
│   ├── features.py
│   ├── train.py
│   └── evaluate.py
├── models/               # saved model artifacts (.pkl / .json)
├── reports/
│   └── figures/          # charts for the dissertation
├── Implementation_Plan.md
├── requirements.txt
└── README.md
```

> `data/` is gitignored — no raw or processed data is committed to this repository.

---

## Setup

**Requirements:** Python 3.11+

```bash
git clone https://github.com/autonomous-accounting/SME-credit-risk-predictor.git
cd SME-credit-risk-predictor
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Launch notebooks:

```bash
jupyter notebook notebooks/
```

---

## Tech Stack

| Category | Libraries |
|---|---|
| Data processing | `pandas`, `numpy` |
| Visualisation | `matplotlib`, `seaborn` |
| Modelling | `scikit-learn`, `xgboost`, `lightgbm` |
| Imbalance handling | `imbalanced-learn` |
| Interpretability | `shap` |
| Statistical baselines | `statsmodels` |

All random seeds fixed at `42` for reproducibility.

---

## Models

| Type | Models |
|---|---|
| Baseline (statistical) | Logistic Regression, WoE Scorecard |
| Machine Learning | Decision Tree, Random Forest, AdaBoost, XGBoost, LightGBM |

Imbalance handling is evaluated as a controlled experiment: no treatment vs. `class_weight='balanced'` vs. SMOTE inside CV folds. Hyperparameter tuning uses `RandomizedSearchCV` or Optuna, optimising PR-AUC.

---

## Evaluation Metrics

ROC-AUC · PR-AUC · F1 (default class) · Recall · KS Statistic · Gini · Brier Score · Calibration Curve

Threshold selection is driven by a business constraint (recall ≥ 0.75 on defaults) rather than defaulting to 0.5.

---

## Early-Warning Risk Tiers

| Tier | Predicted Default Probability |
|---|---|
| Low | < 5% |
| Watch | 5–15% |
| High | 15–35% |
| Critical | > 35% |

The intended workflow is: model flags Watch+ accounts → credit officer reviews with the SHAP explanation → human makes the final decision.

---

## Ethics & Data Protection

- No PII stored in this repository; `data/` is excluded via `.gitignore`.
- Any real bank data is anonymised at source and handled under NDA.
- Compliant with Sri Lanka's Personal Data Protection Act No. 9 of 2022.
- This tool is designed as decision support, not automated lending decisions.

---

## License

Academic research project — University of Westminster. Not licensed for commercial use.
