# SME Credit Risk Predictor

An interpretable, AI-based early-warning framework that predicts SME loan default probability and analyses loan default trends in the Sri Lankan banking industry. Benchmarks traditional statistical models against modern ML/ensemble approaches with SHAP-based explainability.

---

## Objectives

1. Analyse SME loan default patterns and trends across sectors, regions, and time.
2. Engineer borrower-level, behavioural, and macroeconomic features predictive of default.
3. Quantify the impact of macroeconomic conditions (lending rate, inflation, exchange rate, sector stress indices) on SME credit risk.
4. Compare a logistic regression baseline against ML models (Random Forest, XGBoost, LightGBM, CatBoost).
5. Evaluate models using ROC-AUC, PR-AUC, KS statistic, Gini and calibration — optimising for default-class recall.
6. Deliver a SHAP-based interpretability layer and a risk-tiering early-warning scheme.

---

## Data Provenance and Limitations

- **The data is synthetic.** `Customer_Loan_Dataset_10000.csv` (10,000 loans, 5,712 customers) and `External_Risk_Environment_Dataset.csv` (24 months × 9 provinces × 14 sectors) are simulated, and both say so in every row. Results demonstrate a transferable methodology on a simulated Sri Lankan SME portfolio; they are not measurements of real default behaviour.
- **Target definition: 90+ DPD (primary).** `default_90dpd` = 1 when `days_past_due_current` ≥ 90 (494 of 10,000 loans, 4.9%). This is default under Sri Lankan non-performing classification and the SLFRS 9 default presumption. The shipped `default_status` is the more-than-30-days-past-due flag (SLFRS 9 Stage 2, 13.1%); it is kept as a secondary target, `default_30dpd`, and the full experiment is repeated for it in notebook 06.
- **Performance ceiling.** The dataset ships `estimated_probability_of_default`, the generator of the shipped labels. It is excluded as leakage, but it fixes the achievable ceiling. On the test split, for 90+ DPD it scores ROC-AUC 0.793 / PR-AUC 0.188 and the champion (CatBoost, 0.780 / 0.183) is statistically indistinguishable from it (DeLong p = 0.16); for 30+ DPD it scores 0.813 / 0.441 against the champion's (logistic regression) 0.807 / 0.442 (p = 0.16).
- **Macro signal.** National macro series take one value per period, so they contain only 24 distinct observations. Macro conclusions carry that limitation. There is no GDP series in the data.
- **Split.** Train / validation / test (≈70/15/15) is grouped by `customer_id`, so no borrower appears in two partitions, and stratified on DPD severity (0-30 / 31-89 / 90+) so both targets are balanced across partitions. The dataset's own `model_training_split` column is not used, because it placed 1,557 customers in more than one split. A temporal (out-of-time) split was considered and not used: 24 months of data leave too few recent defaults for a meaningful out-of-time test set.
- **`restructuring_flag` is excluded.** A loan is usually restructured because the borrower is already in difficulty, and the data has no timestamp showing the flag precedes the snapshot. Notebook 04 reports the champion with it added back as a sensitivity check.

---

## Repository Structure

```
sme-credit-risk-predictor/
├── data/
│   ├── raw/              # untouched source data (never edited)
│   ├── interim/          # merged and cleaned, split into train / validation / test
│   └── processed/        # model-ready encoded (Track A) and native (Track B) datasets
├── notebooks/            # run in order, top to bottom, on a fresh kernel
│   ├── 01_eda.ipynb                     # merge + Objective 1 figures (fig01-fig10)
│   ├── 02_preprocessing.ipynb           # feature engineering, grouped split, dual-track encoding
│   ├── 03_baseline_models.ipynb         # untuned logistic regression reference
│   ├── 04_ml_models.ipynb               # tuning, ablation, imbalance experiment, final evaluation, tiers
│   ├── 05_interpretability.ipynb        # SHAP global / local, macro dependence, SHAP-vs-LR check
│   ├── 06_target_robustness.ipynb       # full experiment repeated for the 30+ DPD target
│   ├── 07_s2_data_prep.ipynb            # Study 2: real macro join, feature groups, time splits
│   ├── 08_s2_eda.ipynb                  # Study 2: default cycle, sectors, relief, applications (s2_fig01-06)
│   ├── 09_s2_models.ipynb               # Study 2: 10 model families, crisis stress test, macro ablation
│   ├── 10_s2_backtest.ipynb             # Study 2: rolling yearly backtest 2019-2024
│   ├── 11_s2_survival.ipynb             # Study 2: discrete-time hazard model, scenario PDs
│   ├── 12_s2_interpretability.ipynb     # Study 2: SHAP vs truth, fairness, reject inference, stress
│   ├── 13_s2_export.ipynb               # Study 2: model bundles for the banker app
│   ├── 14_s2_payment_delays.ipynb       # Study 2: short payment delays, monotone model (s2-2026.04)
│   ├── 15_s2_delinquency_calibration.ipynb # Study 2: calibration by delinquency group (negative result)
│   └── loan_default_prediction.ipynb    # legacy prototype on the U.S. SBA dataset (not part of results)
├── src/                  # reusable functions imported by the notebooks
│   ├── data_prep.py      # merge, targets (90+ / 30+ DPD), engineered features, grouped split
│   ├── preprocessing.py  # domain imputation, Track A / Track B ColumnTransformers
│   ├── features.py       # feature sets, column selection, VIF pruning, category alignment
│   ├── models.py         # model factory, SMOTE/SMOTENC, Optuna tuning with grouped CV
│   ├── evaluate.py       # KS, Gini, DeLong, bootstrap CIs, threshold selection, risk tiers
│   └── study2/           # Study 2: data + macro features, time splits, model zoo, tuning, survival, evaluation
├── simulator/            # Study 2 data generator (real Sri Lankan inputs, simulated loan book)
├── tests/                # pytest unit tests for src/ (run: python -m pytest)
├── models/               # joblib artifacts (gitignored); study2/bundles/ holds model cards and specs
├── reports/
│   └── figures/          # charts for the dissertation (fig01-fig19)
├── Implementation_Plan.md
├── requirements.txt
└── README.md
```

> `data/` and model binaries are gitignored. Re-running notebooks 01 → 06 regenerates Study 1 from `data/raw/`. For Study 2, run `python -m simulator.run --sample-fraction 0.18 --oracle-reps 20` and then notebooks 07 → 15 (about 45 minutes, mostly tuning in 09).
>
> The simulator records short payment delays (paid in full a few days late), and notebooks 07 → 15 all use that data. Notebook 14 also compares it with the original loan book without short delays: check out tag `results-v2` and run the first command with `--out data/raw/study2_original`. Tag `results-v2` holds the earlier Study 2 results on the original data.

---

## Study 2: Ten-Year Simulation With Real Sri Lankan Conditions

Study 1's data is a static, 24-month synthetic snapshot whose labels come from a near-linear generator. Study 2 tests the same questions on a loan book that behaves like real credit data:
- **Real drivers.** It is simulated month by month from 2013 to 2025, driven by real Sri Lankan inflation, AWPR, USD/LKR, fuel and electricity prices, tourist arrivals, GDP, unemployment, district rainfall, 69 dated shocks and the CBSL relief timeline (`simulator/README.md`).
- **Size.** It holds 97,773 quarterly snapshots (2016–2024, including months paid in full but a few days late), 47,572 applications, approved and declined (declined ones carry counterfactual outcomes), and 2.3 million monthly payment records.
- **Ceiling.** The true default probability of every snapshot is known (the oracle).

The headline evaluation is a **crisis stress test**: models are frozen on 1 January 2022 (train 2016–19, calibrate 2020) and scored unchanged on 2022–24.

| Finding | Evidence |
|---|---|
| Tree models beat logistic regression by a wide margin under stress | Champion XGBoost: crisis ROC-AUC 0.840, PR-AUC 0.544. Logistic regression: 0.772 / 0.420. The oracle: 0.953 / 0.802 (notebook 09) |
| The WoE scorecard is the best interpretable model | 0.833 / 0.520 (notebook 09) |
| Every model under-predicts a crisis | Mean PD is 27–67% of the observed 2022 default rate (notebook 09) |
| Macro data adds no ranking power | Changes PR-AUC by under 0.005 for LightGBM and EBM in every form. It harms logistic regression, except as a z-score against the past 36 months (notebooks 09, 10) |
| Macro data modestly improves the PD level | Rolling backtest calibration error falls from 0.35–0.39 to 0.30–0.34 for tree models (notebook 10) |
| Tree SHAP explanations track the true drivers | Spearman ρ = 0.89 with a truth surrogate; logistic regression coefficients reach 0.51 (notebook 12) |
| Location can be dropped at no cost | ΔPR-AUC −0.001 [−0.004, +0.001] (notebook 12) |
| Training on approved loans only understates risk | 15% predicted vs 38% actual for declined applicants; parcelling raises this to 21% (notebook 12) |
| Paying in full a few days late is not a missed instalment | The monotone behavioural model gives it 1.0% PD against 0.9% on time (4.5% before short delays were recorded; notebook 14) |
| Fitted macro effects mix shock and policy | The two-stage model learns that a tourism collapse lowers PD, because 2020–21 came with moratoria (notebook 12) |

Study 2's results describe how methods behave under realistic simulated conditions. They are not measurements of real Sri Lankan banks.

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

Run the unit tests (seconds; no data needed):

```bash
python -m pytest
```

---

## Tech Stack

| Category | Libraries |
|---|---|
| Data processing | `pandas`, `numpy` |
| Visualisation | `matplotlib`, `seaborn` |
| Modelling | `scikit-learn`, `xgboost`, `lightgbm`, `catboost` |
| Tuning | `optuna` |
| Imbalance handling | `imbalanced-learn` (SMOTE, SMOTENC) |
| Interpretability | `shap` |
| Diagnostics | `statsmodels` (VIF), `scipy` |

All random seeds are fixed at `42`. `requirements.txt` pins the versions the notebooks were last executed with.

---

## Models

| Type | Models |
|---|---|
| Baseline (statistical) | Logistic Regression |
| Machine Learning | Random Forest, XGBoost, LightGBM, CatBoost |

- **Tuning:** Optuna, maximising PR-AUC by grouped 3-fold CV on the training data. Tree counts are tuned, so nothing is early-stopped on validation.
- **Ablation:** three cumulative feature sets: FS1 borrower, FS2 + behavioural, FS3 + macro.
- **Imbalance:** a controlled three-arm experiment comparing no treatment, class weights, and SMOTE / SMOTENC. Each model keeps the same inputs in every arm.
- **Linear-model inputs:** exact linear dependencies and seven near-collinear features (removed by iterative VIF pruning, threshold 10) are excluded for the logistic regression only, so every remaining VIF is below 10 (max 7.6). Tree models keep all columns.
- **Champion:** selected on validation PR-AUC, Platt-calibrated on validation, and evaluated once on test. At 90+ DPD this is CatBoost (FS3), ahead of logistic regression by 0.002 validation PR-AUC, a difference that is not significant (DeLong p = 0.68); on test the two are also tied (p = 0.43). At 30+ DPD logistic regression is champion.

---

## Evaluation Metrics

ROC-AUC · PR-AUC (with bootstrap 95% CIs) · Brier Score · Gini · KS Statistic · Precision / Recall / F1 (default class) · Confusion Matrix · Calibration Curve · DeLong test for model comparison

The operating threshold is the largest cut-off reaching recall ≥ 0.75 on defaults **on the validation set**. It is then applied unchanged to test.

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

- The current datasets are synthetic and contain no personal data; `data/` is still excluded via `.gitignore`.
- If real bank data is introduced, it must be anonymised at source, handled under the data provider's agreement, and processed in line with Sri Lanka's Personal Data Protection Act No. 9 of 2022.
- This tool is designed as decision support, not automated lending decisions.

---

## License

Academic research project. Not licensed for commercial use.
