# End-to-End Implementation Plan
## SME Credit Risk Prediction & Loan Default Trend Analysis

---

## 1. Project Overview & Success Criteria

**Goal:** Deliver an interpretable, AI-based early-warning framework that predicts SME loan default probability, benchmarked against traditional statistical approaches, using borrower-level, behavioural, and macroeconomic features.

**Definition of done (technical):**
- A reproducible Python pipeline: raw data → cleaned dataset → engineered features → trained models → evaluation report → interpretability outputs.
- At least one baseline statistical model (logistic regression) and at least three ML/ensemble models (e.g., Decision Tree, Random Forest, XGBoost, AdaBoost) trained and compared.
- Evaluation on a held-out test set using ROC-AUC, PR-AUC, F1, recall (on the default class), KS statistic, and calibration analysis.
- SHAP-based interpretability layer identifying key default drivers.
- A risk-tiering scheme (e.g., Low / Watch / High / Critical) demonstrating the early-warning use case.

**Definition of done (academic):**
- Dissertation chapters mapped to objectives 1–6 of the proposal.
- Every objective has at least one concrete result/figure/table supporting it.

---

## 2. Phase 0 — Project Setup (Week 1)

### 2.1 Environment
- Python 3.11+ via Anaconda or venv.
- Core stack: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`, `lightgbm`, `imbalanced-learn`, `shap`, `statsmodels`, `jupyter`.
- Version control: Git + private GitHub repository from day one. Commit after every meaningful step.
- Reproducibility: fix random seeds everywhere (`random_state=42`), record package versions in `requirements.txt` or `environment.yml`.

### 2.2 Recommended repository structure
```
sme-credit-risk/
├── data/
│   ├── raw/              # untouched source data (never edited)
│   ├── interim/          # cleaned but not feature-engineered
│   └── processed/        # model-ready datasets
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_ml_models.ipynb
│   ├── 05_ensembles_tuning.ipynb
│   └── 06_interpretability.ipynb
├── src/
│   ├── data_prep.py      # cleaning & feature functions (reusable)
│   ├── features.py
│   ├── train.py
│   └── evaluate.py
├── models/               # saved model artifacts (.pkl / .json)
├── reports/figures/      # all charts for the dissertation
├── requirements.txt
└── README.md
```
Rationale: notebooks for exploration, `src/` for functions you reuse — this prevents the "one giant notebook" problem and makes the methodology chapter easy to write.

---

## 3. Phase 1 — Data Acquisition (Weeks 1–3)

This is your **highest-risk phase**; start immediately and pursue tracks in parallel.

### 3.1 Track A — Real Sri Lankan bank data (preferred, uncertain)
- Draft a formal data request letter (with supervisor's endorsement) to 2–3 banks or a bank where you have a contact. Request **anonymized** SME loan-level records: loan amount, tenor, interest rate, sector, region, disbursement date, repayment history/arrears buckets, collateral type, borrower financials if available, and final status (performing / NPL / written off).
- Expect a Non-Disclosure Agreement and ethics clearance requirement. Begin your university ethics application in Week 1 in parallel.
- Set a **hard decision deadline (end of Week 3)**: if data is not confirmed by then, proceed on Track B/C without waiting.

### 3.2 Track B — Public proxy datasets (reliable fallback)
No public dataset is a perfect Sri Lankan SME match, so frame this in the dissertation as "SME-representative data with methodology transferable to Sri Lankan bank data." Candidates (verify current availability before committing):
- **U.S. SBA loan dataset** ("Should This Loan Be Approved or Denied?", ~900k SME loans with default flags) — the strongest SME-specific public option.
- **Home Credit Default Risk** (Kaggle) — rich borrower-level and behavioural features.
- **Taiwan Credit Card Default** (UCI) — small, clean, good for pipeline prototyping only.
- **Lending Club** — large, but consumer rather than SME; use only as a supplement.

### 3.3 Track C — Synthetic/simulated Sri Lankan overlay
- Calibrate a synthetic SME portfolio using published Sri Lankan aggregates (CBSL annual reports: sector NPL ratios, average lending rates, SME loan size distributions). Tools: `SDV` (Synthetic Data Vault) or CTGAN, or a rule-based simulator.
- Use this to demonstrate local applicability and to run the macroeconomic-linkage analysis with genuine Sri Lankan macro series even if loan-level data is foreign.

### 3.4 Macroeconomic data (needed regardless of track)
Download from the **Central Bank of Sri Lanka** (Annual Reports, monthly bulletins, CBSL statistics portal):
- AWPLR / AWLR (average weighted prime/lending rates), policy rates (SDFR/SLFR or the current single policy rate), CCPI inflation, GDP growth, USD/LKR exchange rate, sector-level NPL ratios.
- Store as a monthly/quarterly time series table keyed by date, so it can be merged with loan records via origination/observation date.

**Deliverable for Phase 1:** a data dictionary (every column: name, type, meaning, source, missingness %) — this becomes a dissertation appendix.

---

## 4. Phase 2 — Data Understanding & Cleaning (Weeks 3–5)

1. **Define the target variable precisely.** Recommended: default = 90+ days past due within the observation window (Basel-aligned) or the dataset's charged-off flag. Document the definition explicitly — examiners will look for this.
2. **Leakage audit (critical).** Remove any feature only knowable *after* default (e.g., recovery amounts, restructure flags, final settlement figures). Data leakage is the most common fatal flaw in credit-scoring dissertations.
3. Missing values: quantify per column; use median/mode imputation for baselines, and consider missingness-indicator flags (missing financials can itself be predictive for SMEs).
4. Outliers: winsorize financial ratios at 1st/99th percentiles rather than dropping rows.
5. Categorical encoding: one-hot for low-cardinality (sector, region); target/WoE encoding for high-cardinality — but compute WoE **inside cross-validation folds only** to avoid leakage.
6. **Class imbalance measurement:** record the default rate now (typically 3–15%). Decide handling in Phase 4 (class weights vs. SMOTE) — never resample the test set.
7. **Train/test protocol:** if dates are available, use a **temporal split** (train on earlier originations, test on later) — this honestly simulates an early-warning system. Otherwise stratified 70/15/15 train/validation/test. Fix this split once and never touch the test set until final evaluation.

---

## 5. Phase 3 — EDA & Feature Engineering (Weeks 5–8)

### 5.1 EDA (Objective 1: default patterns and trends)
- Default rate over time (vintage analysis: default rate by origination year/quarter) — this *is* your "loan default trend analysis."
- Default rate by sector, region, loan size band, tenor, collateral type.
- Correlation heatmap and default-rate lift plots for continuous features.
- Overlay macro series (lending rate, inflation) on the default-rate time series (Objective 3).

### 5.2 Feature engineering (Objectives 2–3)
- **Financial:** leverage (debt/assets), liquidity (current ratio), profitability (ROA, margin), debt-service coverage, loan-to-income or instalment-to-revenue.
- **Behavioural:** number of prior delinquencies, max days-past-due in prior 12 months, credit utilisation, months since last arrears, payment regularity.
- **Loan structure:** interest rate spread over AWPLR at origination, tenor, collateralisation ratio.
- **Macroeconomic (merged by origination or observation date):** lending rate level and 12-month change, inflation, GDP growth, exchange-rate depreciation. Include *lagged* values (e.g., rate 6 months prior) since macro shocks hit repayment with delay.
- Feature selection: start with domain shortlist → remove one of any pair with |correlation| > 0.9 → use L1-regularised logistic and tree importances to prune; check VIF for the logistic baseline.

**Deliverables:** 8–12 polished EDA figures saved to `reports/figures/`, and a finalized feature matrix in `data/processed/`.

---

## 6. Phase 4 — Modelling (Weeks 8–13)

### 6.1 Baseline (Objective 4)
- **Logistic regression** (with scaling, L2 regularisation) — the industry standard and your comparison anchor. Also report its coefficients/odds ratios as an interpretable benchmark.
- Optionally a simple **scorecard-style** model (WoE-binned logistic) to represent "traditional" banking practice faithfully.

### 6.2 Machine learning models (Objectives 4–5)
- Decision Tree (interpretable single model), Random Forest, AdaBoost, Gradient Boosting / **XGBoost**, optionally LightGBM.
- **Imbalance handling — run as a controlled experiment:** (a) no treatment, (b) `class_weight='balanced'` / `scale_pos_weight`, (c) SMOTE applied **inside** an `imblearn` pipeline within CV folds. Report how each affects recall and PR-AUC; this comparison is itself a dissertation contribution.
- **Hyperparameter tuning:** 5-fold stratified CV on the training set using `RandomizedSearchCV` (or Optuna), optimising **PR-AUC or F2** rather than accuracy — accuracy is misleading under imbalance, and your literature review already criticises prior local studies for relying on it.

### 6.3 Evaluation protocol (Objective 5)
On the untouched test set, report for every model:
- ROC-AUC, **PR-AUC**, precision/recall/F1 on the default class, confusion matrix at the chosen threshold, **KS statistic and Gini** (standard in credit risk), Brier score + calibration curve.
- **Threshold selection:** don't default to 0.5. Choose the operating threshold from the validation set to satisfy a business constraint (e.g., recall ≥ 0.75 on defaults) or by maximising F2 — justify the choice in terms of the cost asymmetry (a missed default costs far more than a false alarm).
- Statistical comparison: DeLong test for AUC differences or 5×2cv paired test, so "model X outperforms Y" is defensible.
- A single summary comparison table (models × metrics) — this becomes the centrepiece table of your results chapter.

---

## 7. Phase 5 — Interpretability & Early-Warning Framework (Weeks 13–16)

### 7.1 Explainability (Objective 6, and the AI-adoption concern in §3.8 of your proposal)
- **Global:** SHAP summary/beeswarm plot for the best ensemble; permutation importance; partial-dependence plots for the top 5 drivers (especially the macro features — this directly answers Objective 3).
- **Local:** SHAP force/waterfall plots for 3–4 illustrative borrowers (one true positive, one false negative, etc.) to show how a credit officer would read an individual prediction.
- Cross-check SHAP drivers against the logistic regression coefficients — agreement strengthens credibility; disagreement is worth discussing.

### 7.2 Early-warning system design
- Map predicted probabilities to **risk tiers** (e.g., PD < 5% Low, 5–15% Watch, 15–35% High, > 35% Critical) using calibrated probabilities (`CalibratedClassifierCV` if needed).
- Define the intended workflow: model flags Watch+ accounts → credit officer reviews with the SHAP explanation → human makes the decision. This operationalises "decision support, not automation" from your ethics section.
- Optional stretch (only if ahead of schedule): a simple Streamlit dashboard demo — impressive in a viva, but strictly a bonus.

---

## 8. Phase 6 — Writing & Submission (Weeks 14–24, overlapping)

Map chapters to what you've already written and what the phases produce:

| Dissertation chapter | Source |
|---|---|
| 1. Introduction | Proposal §1 (expand) |
| 2. Literature Review | Proposal §3 (expand, add 2025–26 sources) |
| 3. Methodology | Phases 2–5 design decisions, incl. leakage controls, split protocol, imbalance experiment |
| 4. Data & EDA | Phase 1–3 outputs, data dictionary appendix |
| 5. Results | Phase 4 comparison table + figures |
| 6. Discussion | SHAP findings vs. literature; macro-factor effects; implications for Sri Lankan banks |
| 7. Conclusion & limitations | Data-source caveats, transferability, future work |

Write the methodology chapter *while* doing Phases 2–4, not after — decisions are freshest then.

---

## 9. Consolidated Timeline (24 weeks, Gantt-style)

| Phase | W1–2 | W3–4 | W5–6 | W7–8 | W9–10 | W11–12 | W13–14 | W15–16 | W17–18 | W19–20 | W21–22 | W23–24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Setup, ethics, data requests | ██ | ██ | | | | | | | | | | |
| Data acquisition (all tracks) | ██ | ██ | █ | | | | | | | | | |
| Cleaning & target definition | | ██ | ██ | | | | | | | | | |
| EDA & feature engineering | | | ██ | ██ | █ | | | | | | | |
| Baseline models | | | | ██ | █ | | | | | | | |
| ML & ensemble models + tuning | | | | | ██ | ██ | █ | | | | | |
| Evaluation & comparison | | | | | | █ | ██ | | | | | |
| Interpretability & EWS design | | | | | | | ██ | ██ | | | | |
| Dissertation writing | | | | █ | █ | █ | ██ | ██ | ██ | ██ | ██ | █ |
| Review, proofing, submission | | | | | | | | | | | ██ | ██ |

**Milestones:** M1 (end W3) data source locked · M2 (end W8) model-ready dataset · M3 (end W13) all models trained & tuned · M4 (end W16) interpretability complete · M5 (end W20) full draft to supervisor · M6 (W24) submission.

---

## 10. Risk Register & Contingencies

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| No access to real Sri Lankan bank data | High | High | Track B/C fallback; hard decision deadline W3; frame study as transferable methodology |
| Severe class imbalance degrades models | High | Medium | Class weights + SMOTE-in-pipeline experiment; optimise PR-AUC not accuracy |
| Data leakage inflating results | Medium | Very high | Explicit leakage audit; temporal split; freeze test set |
| Macro merge impossible (no dates in proxy data) | Medium | Medium | Use synthetic overlay (Track C) for the macro objective; discuss as limitation |
| Compute limits for tuning | Low | Low | RandomizedSearch instead of grid; LightGBM for speed; sample down for prototyping |
| Timeline slippage | Medium | High | Writing overlaps modelling; Streamlit demo is cut first; M5 buffer of 4 weeks |
| Ethics approval delays | Medium | Medium | Submit application Week 1; proxy datasets need no new approval |

---

## 11. Ethics, Legal & Data Protection Checklist

- [ ] University ethics application submitted (Week 1) and approved before touching any bank data.
- [ ] All bank data anonymized at source; no PII ever stored in the repo; `data/` in `.gitignore`.
- [ ] NDA signed if a bank participates; data stored encrypted, deleted per agreement after the project.
- [ ] Compliance with Sri Lanka's Personal Data Protection Act No. 9 of 2022 for any local data.
- [ ] Fairness check: examine whether model errors differ across sectors/regions; discuss bias implications.
- [ ] Explicit framing throughout: decision-support tool, not automated lending decisions.

---

## 12. Final Deliverables Checklist

1. Dissertation (per university template) with all objectives evidenced.
2. Reproducible code repository with README, requirements file, and run instructions.
3. Data dictionary appendix + model comparison table + SHAP figures.
4. Saved final model artifact and calibration/thresholding notes.
5. (Optional) Streamlit early-warning demo.
6. Viva slide deck: problem → data → pipeline → results table → SHAP story → EWS workflow → limitations.

---

## 13. Deviations from the Plan (as built)

The plan above is kept as written. This section records where the delivered project differs, and why, so the methodology chapter can state each decision explicitly.

| Area | Plan | As built | Reason |
|---|---|---|---|
| Data source | Track A real bank data, with Track B/C fallbacks | A provided synthetic Sri Lankan SME dataset (10,000 loans, 24 months) plus a synthetic external-risk table | No real loan-level data was obtained. Consequence: the labels come from the dataset's own `estimated_probability_of_default`, which sets a performance ceiling (reported in notebook 04). |
| Target | 90+ DPD (Basel-aligned) | **Primary: 90+ DPD** (`days_past_due_current >= 90`). **Secondary: more than 30 DPD** (the shipped `default_status`), with the full experiment repeated in notebook 06 | 90 days past due is default under Sri Lankan non-performing classification and the SLFRS 9 default presumption. 30+ DPD is the SLFRS 9 Stage 2 backstop and is kept as an early-warning robustness check. |
| Leakage audit | Remove features only knowable after default, e.g. restructure flags | `restructuring_flag` excluded from every feature set; a sensitivity check in notebook 04 adds it back. `days_past_due_current`, the generator column and its risk bands are dropped | No timestamp shows the restructuring flag precedes the snapshot, so excluding it is the conservative choice. |
| Split | Temporal if dates allow, otherwise stratified 70/15/15 | Stratified 70/15/15, **grouped by customer** (stratified on DPD severity so both targets are balanced) | 1,557 customers hold loans in more than one of the shipped splits, so a loan-level split leaks borrowers. A 24-month window is too short for a meaningful out-of-time test set. |
| Models | Decision Tree, Random Forest, AdaBoost, XGBoost, optionally LightGBM | Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost | CatBoost handles the categorical sector and region fields natively; a single tree and AdaBoost are dominated by the boosting libraries. |
| Tuning | 5-fold stratified CV, RandomizedSearchCV or Optuna, PR-AUC | Optuna, PR-AUC, **grouped 3-fold CV** on training data; the number of trees is tuned, so nothing is early-stopped on validation | Grouping prevents borrower leakage inside CV. Three folds keep enough defaults per fold at the 90+ DPD rate and fit the compute budget. |
| SMOTE | Inside an `imblearn` pipeline within CV folds | Applied to the training set only, in a controlled three-arm experiment scored on validation (SMOTE on the encoded track, SMOTENC on the native track) | The comparison is made on held-out validation data, so synthetic rows never reach an evaluation set. SMOTE is not used during tuning. |
| Feature selection | Correlation > 0.9 pruning, L1 logistic, VIF | For the logistic regression only: exact linear dependencies removed, then iterative VIF pruning (threshold 10) removes seven near-collinear features (`VIF_EXCLUDE`); notebook 04 reproduces the pruning from training data and reports VIFs before (11 of 79 above 10, max 29.4) and after (none above 10, max 7.6). Tree models keep all columns | VIF pruning replaces the correlation and L1 steps: it handles collinearity among several columns at once, not only pairs. Removing the seven features cost the logistic regression only 0.0004 validation PR-AUC at a fixed C; re-tuning on the pruned inputs chose a smaller C (0.0013 vs 0.0026), which cost a further 0.004. The total drop (0.1807 → 0.1766) is not significant (paired bootstrap 95% CI [−0.017, +0.004]), but it made CatBoost the champion at 90+ DPD by a non-significant 0.002 PR-AUC margin. The pre-set selection rule (highest validation PR-AUC) was kept rather than changed after seeing this. |
| Macro features | Lending rate level and 12-month change, inflation, GDP growth, exchange rate, lags of e.g. 6 months | Lending rate, inflation, exchange rate and sector stress indices; 3-month lags and 3-month change; no GDP; the lending rate is generic, not AWPLR | The data has no GDP series and does not identify the rate as AWPLR. With 24 monthly values, longer lags would discard a large share of the series. |
| Outliers | Winsorize financial ratios at 1st/99th percentiles | Not applied | Tree models are insensitive to outliers. For the logistic regression this remains a possible refinement. |
| Scorecard | Optional WoE-binned logistic scorecard | Not built | Optional in the plan; the tuned logistic regression is the traditional benchmark. |
| Interpretability | SHAP, permutation importance, partial dependence plots | SHAP beeswarm, importance, dependence plots for macro drivers, three local waterfalls, and a SHAP-vs-logistic agreement check in which both sides are mean absolute log-odds contributions (the tuned logistic regression's coefficient × centred value) | SHAP dependence plots replace partial dependence plots. Permutation importance is not computed. Comparing raw coefficients instead would rank 0/1 one-hot columns on a different scale. |
| Repository | Notebooks 01-06 with `05_ensembles_tuning` and `06_interpretability`; `src/train.py` | Tuning and ensembles in 04, interpretability in 05, target robustness in 06; `src/models.py`, plus `src/preprocessing.py` and a `tests/` suite | `models.py` describes the module's content (model factory, resampling, tuning). Unit tests guard the split, tiers and threshold logic. |
| Ethics checklist | Fairness check of errors across sectors and regions | Not yet done | Worth adding to the results chapter: compare recall and calibration by sector and province on the test set. |
| Optional demo | Streamlit dashboard | Not built | Optional in the plan. |
