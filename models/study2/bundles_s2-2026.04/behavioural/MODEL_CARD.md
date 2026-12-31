# Model card: behavioural PD model (s2-2026.04)

**Use.** 12-month probability of 90+ DPD default for an existing SME borrower with at least 3 months of repayment history. For monitoring, renewal and top-up decisions, as a decision aid for a credit officer, not an automatic decision.

**Model.** XGBoost with monotone constraints (hyperparameters from Study 2 notebook 09), Platt-calibrated. Inputs: 77 features (application, behavioural and real macro data in 12-month change form plus district rainfall). A worse payment record can never lower the PD. Trained on simulated snapshots 2016-2023, calibrated on 2024.

**Data.** Study 2 simulated Sri Lankan SME loan book (simulator/README.md), with short payment delays recorded. Macro, prices, tourism, rainfall and policy timelines are real; businesses and repayment are simulated. **Not trained on real bank data.**

**Performance.** Out-of-time check (train 2016-22, calibrate 2023, test 2024): ROC-AUC 0.880, PR-AUC 0.501, Brier 0.0467. Mean PD 3.8% against an observed 6.7%: the ranking is strong but the level was too low. Crisis stress test (train 2016-19, test 2022-24): ROC-AUC 0.838, PR-AUC 0.541.

**Change from s2-2026.01.** The earlier model treated paying in full one day late almost like a missed instalment (notebook 14). s2-2026.02 was this model with hyperparameters tuned on the original data; s2-2026.04 is retuned on the data with short delays.

**Known limitations.**
- How often borrowers pay in full but late (about 10% of months, 6 days on average) is an assumption, not a measured figure.
- PDs lag the default level after a regime change, for every delinquency group (notebook 15). Borrowers who have just missed a first instalment are the most underestimated group even in the calibration year (actual about 1.3 times the PD); raising that group alone would break the worse-record guarantee.
- PD *levels* lag regime changes in both directions: calibrated on 2020, mean PD was about half the observed 2022 rate. In the 2024 check, recovered macro values (arrivals back to peak, rupee appreciating) pulled PDs down while defaults stayed elevated from crisis scarring. Recalibrate at least yearly, monitor mean PD against observed default rates monthly, and apply management overlays.
- Macro inputs shift every borrower's PD together (the tourism drawdown is a top contributor even outside tourism): they act as a time-level adjustment, not a borrower-specific signal.
- Macro inputs add no measurable ranking power; their role is a modest improvement in PD level. Live macro values outside the 2016-2025 range are clipped by the trees (no extrapolation).
- Province and district are inputs. Removing them cost nothing measurable (notebook 12); a bank deployment should consider dropping them.
- Must be revalidated on real bank data before any real lending decision.
