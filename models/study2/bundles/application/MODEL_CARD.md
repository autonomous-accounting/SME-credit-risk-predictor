# Model card: application PD model (s2-2026.01)

**Use.** 12-month probability of 90+ DPD default for a new SME loan application, from information available at the decision date. Decision aid for a credit officer.

**Model.** LightGBM (tuned in notebook 09), trained on applications 2016-2023 with parcelling for declined applicants (their outcomes imputed from an approved-only model with risk doubled), Platt-calibrated on approved 2024 loans. Inputs: 49 features (firm profile, latest accounts, CRIB score, proposed terms, collateral, location, real macro at the decision date).

**Performance.** All 2024 applicants (approved and declined): ROC-AUC 0.804, PR-AUC 0.478, Brier 0.1363. Mean PD 6.4% against an observed 17.2% across all applicants: probabilities are calibrated to *approved* loans, so for applicants the bank would normally decline they are far too low. Treat the PD as a ranking for such profiles.

**Known limitations.**
- Without repayment history, discrimination is much lower than the behavioural model.
- Trained on approved loans plus imputed outcomes: risk for profiles the bank historically declined is still understated (notebook 12).
- Simulated data; revalidate on real bank data before use.
