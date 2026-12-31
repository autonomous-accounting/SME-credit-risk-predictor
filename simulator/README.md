# Study 2 simulator: Sri Lankan SME loans, 2016–2025

This generator produces a realistic **simulated** SME loan book for a ten-year simulation study of credit risk under
real Sri Lankan macro conditions. It replaces the linear, formula-based labels of the Study 1 dataset with a
monthly cash-flow process driven by real data.

> **What this dataset is and is not.** The macro, tourism, price, rainfall and event inputs are real. The
> businesses, loans and defaults are simulated. A model trained on it learns the behaviour built into this
> generator, so results describe the method under realistic conditions. They are not evidence about any
> real bank's borrowers. Report it as a simulation study.

## Regenerate

```bash
python -m simulator.run                 # about 25 s; writes data/raw/study2/ (ignored by git)
python -m simulator.validate            # realism checks on the generated data
python -m simulator.calibrate           # re-run the calibration grid search (several minutes)
pytest tests/test_simulator.py
```

The run is deterministic: the same seed (`config.SEED`) and reference files produce byte-identical output.

## How defaults arise

Every month, for 36,000 businesses from Jan 2013 to Dec 2025:

1. **Revenue**: each business starts from a base revenue. That base is scaled by:
   - the price level (real CCPI);
   - its sector's seasonality;
   - the shock for its sector and district from the environment;
   - a persistent business-specific shock;
   - occasional sudden events (illness, a lost key customer, unpaid receivables, theft or fraud), which often also wipe out cash.
2. **Costs**: variable costs move with imported-input, fuel and electricity prices beyond general inflation. Fixed costs move with the price level.
3. **Cash buffer**: the surplus, less owner drawings, builds a buffer, and the loan is paid from it. A shortfall may be covered by informal money (family, pawned gold, supplier credit), depending on the owner's hidden quality and willingness to pay.
4. **Arrears**: unpaid amounts accumulate. **Three overdue instalments means 90+ days past due, which is a default.** Loans also cure, get restructured at 60 days past due (more often under the 2022–2025 relief schemes), or go on moratorium.
5. **Policy**:
   - Floating rates reprice quarterly with the real AWPR.
   - Moratoria follow the real relief timeline: 2019 tourism; 2020–21 COVID phases; 2022–23 crisis concessions. Interest capitalised during a moratorium raises the instalment afterwards.
   - Disaster-hit borrowers get three-month reliefs.
   - In 2020–21, 15% of new loans were concessional 4% loans (Saubagya).
6. **Origination** (every application is recorded, approved or declined; see `applications.py`):
   - Businesses apply at a rate that follows real private-credit growth and lending rates.
   - The bank approves on a noisy score (reported DSCR, a CRIB-style bureau score, digital usage, its view of the sector) and tightens in 2022–23.
   - It sizes the loan so that the **reported** DSCR is 1.25–1.8. Businesses that overstate their accounts therefore carry more risk than the bank sees.

The non-linearities are not written as a formula; they come out of this process:
- thresholds: buffers run out and three missed instalments trigger default;
- leverage × rate shocks: floating instalments jumped in 2022;
- sector × macro interactions;
- cliffs when moratoria end;
- re-defaults after restructuring;
- selection effects from underwriting.

Declined applications get a counterfactual outcome: a copy of the business receives the proposed loan and its next 12 months are simulated. This supports a reject-inference study, which real banks cannot do because they never see what declined applicants would have done.

## Real inputs (`reference/`)

| File | Content | Source (see the `*_notes.md` files) |
|---|---|---|
| `macro_monthly.csv` | CCPI and NCPI inflation, AWPR, AWLR, USD/LKR, private-credit growth, exports, imports, remittances | CBSL, DCS, IMF |
| `macro_quarterly.csv` | GDP growth (total, agriculture, industry, services), unemployment | DCS (2015 base), IMF |
| `fuel_prices.csv`, `policy_and_prices_changes.csv` | Dated fuel price, electricity tariff and policy-rate changes | CPC, PUCSL, CBSL |
| `tourism_monthly.csv` | Monthly tourist arrivals 2015–2026 | SLTDA |
| `rainfall_monthly.csv` | Monthly rainfall per district centroid, z-score against the 1991–2020 normal | ERA5 reanalysis via the Open-Meteo archive |
| `events_timeline.csv` | 69 dated shocks with channels, sectors, districts and severity | DMC, ReliefWeb, CBSL, news (see `events_notes.md`) |
| `relief_and_regulation_timeline.csv` | Moratoria, concessions, rate caps, recovery rules | CBSL circulars |
| `banking_asset_quality.csv` | Bank NPL and Stage 3 ratios (calibration target only) | CBSL FSR, IMF, World Bank |
| `district_profiles.csv`, `sector_profiles.md` | District exposures and sector sensitivities | DCS, CBSL, EDB, SLTDA |

Severities, channel mappings and sector exposures (`config.EXPOSURE`) are judgements based on those sources. They are listed in `config.py` and `environment.py` so they can be challenged and changed.

## Calibration

Four global settings (cash buffer, owner drawings, overall shock scale and frequency of sudden events) were chosen by a grid search in `calibrate.py`. The target was the shape of the banking sector's bad-loan path, converted to an annual SME default rate. **No year-specific adjustment is used**: the rises and falls come from the real drivers.

| Year | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|
| Simulated annual default rate (%) | 2.4 | 3.1 | 3.9 | 4.6 | 3.3 | 6.7 | 11.7 | 11.1 | 6.0 | 6.0 |
| Target (%) | 3.0 | 3.0 | 3.6 | 4.6 | 3.6 | 4.6 | 9.0 | 10.0 | 6.5 | 4.5 |

## Validation (`python -m simulator.validate`, default seed)

97,773 snapshots, 29,354 customers, 6.6% defaulted (90+ DPD) within 12 months and 10.1% went 30+ DPD.

| Customer-grouped split (25% test customers) | ROC-AUC | PR-AUC |
|---|---|---|
| Oracle ceiling (true simulated PD) | 0.954 | 0.788 |
| Logistic regression, application data only | 0.763 | 0.210 |
| LightGBM, application data only | 0.772 | 0.210 |
| Logistic regression, all bank data | 0.847 | 0.454 |
| LightGBM, all bank data | 0.860 | 0.501 |
| Logistic regression, bank + real macro | 0.859 | 0.467 |
| LightGBM, bank + real macro | 0.873 | 0.509 |

| Out-of-time (train 2016–2021, test 2022–2024) | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic regression, all bank data | 0.838 | 0.514 |
| LightGBM, all bank data | 0.851 | 0.540 |
| Logistic regression, bank + real macro | 0.744 | 0.369 |
| LightGBM, bank + real macro | 0.851 | 0.546 |

**Applications** (47,572; 75.6% approved): approval is about 85% in 2016–2019 and falls to 48% in 2022 and 38% in 2023. Declined applicants would have defaulted about 30% of the time if funded (approved: 5.6%). An application model trained only on approved loans underestimates declined applicants' risk (mean predicted PD 0.20 against 0.30 actual). Training on all applicants largely removes that bias (0.27).

What this shows:
- **Realistic discrimination.** These figures sit in the range published for SME scorecards. No single ratio dominates: each scores 0.58–0.66 on its own.
- **Measurable non-linearity.** LightGBM beats logistic regression.
- **Measurable macro signal.** Real macro data adds signal under a random split.
- **Extrapolation risk.** When the test period is a crisis outside the training range (60% inflation, 28% lending rates), raw macro inputs break a linear model while trees stay stable. This is a finding Study 2 can examine.

The oracle uses hidden information (owner quality, willingness to pay, the cash buffer) that no bank sees. The gap between it and the bank models is the unobservable risk.

## Known limitations

- The SME default targets are inferred from bank-wide NPL and Stage 3 ratios. No public SME default-rate series exists. The definition change in 2022 (to Stage 3) cannot be separated from the crisis.
- Sector exposures, event severities and behavioural parameters are informed judgements, not estimates from data.
- One loan per business at a time. Other lenders appear only as an existing-loans count, other debt service and the bureau score.
- Rainfall is taken at each district's centroid. Disasters damage businesses at random within affected districts.
- How often borrowers pay in full but a few days late (about 10% of months, 6 days on average) is a judgement, not a measured figure. It affects only the days-past-due columns, never balances or defaults.
- Recovery after default (collateral sales, write-offs) is not simulated.
- The synthetic sector and district indices in `environment_monthly.csv` (`sector_district_revenue_shock`, `shock_*`) are the generator's internal drivers. Use them for analysis only, not as model features: a bank would never see them. The realistic macro features are the real series in the same file.
