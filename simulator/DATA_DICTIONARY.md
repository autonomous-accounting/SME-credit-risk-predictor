# Study 2 data dictionary (`data/raw/study2/`)

Money is in LKR million (nominal) unless a name says otherwise. Periods are `YYYY-MM`.

## `sme_loan_snapshots.parquet` / `.csv`: one row per sampled loan per quarter (97,773 rows)

Each quarter-end from 2016-03 to 2024-12, about 18% of seasoned, performing loans (3 or more months on book, under 90 days past due) are sampled. A loan can appear in several quarters, so **split by `customer_id`**.

| Column | Meaning |
|---|---|
| `snapshot_id`, `loan_id`, `customer_id` | Keys. `customer_id` groups all of a business's loans and snapshots |
| `observation_period` | Snapshot month. Every feature is as known at its end |
| `province`, `district`, `sme_sector`, `sector_category` | Location and sector (25 districts, 14 sectors, same names as Study 1) |
| `business_age_years`, `number_of_employees` | Firm profile |
| `annual_revenue_lkr_mn`, `net_profit_margin_pct`, `current_ratio`, `debt_service_coverage_ratio`, `debt_to_income_ratio` | Latest reported annual accounts (Apr–Mar financial year, published each October). Noisy, sometimes overstated. Margin and current ratio are missing for about 4% |
| `financials_age_months` | Months since those accounts |
| `account_turnover_score` | 0–100. Recent account inflows relative to reported revenue |
| `digital_payment_usage_score` | 0–100. Rises over time, with a step after mid-2020 |
| `existing_loans_count` | Facilities with other lenders |
| `crib_score` | Credit-bureau style score, 250–900 |
| `previous_default_flag` | The business defaulted on an earlier loan in the book |
| `loan_type` | Working Capital, Term Loan, Overdraft, Project Loan, Trade Finance or Equipment Finance |
| `loan_amount_lkr_mn`, `outstanding_balance_lkr_mn`, `loan_term_months` | Loan size, current balance (including capitalised interest) and term |
| `interest_rate_pct`, `rate_type` | Current rate. Fixed; Floating (AWPR plus a spread, repriced quarterly); or Concessional (4%, 2020–21) |
| `monthly_installment_lkr` | Current instalment, in LKR |
| `collateral_type`, `collateral_value_lkr_mn`, `loan_to_value_ratio` | Collateral. Value is empty for Personal Guarantee and Unsecured |
| `disbursement_date`, `months_since_disbursement` | Loan age |
| `repayment_score_m01_oldest` … `repayment_score_m12_latest` | Monthly repayment score, 0–100. Empty before disbursement and during full moratoria |
| `repayment_score_12m`, `repayment_score_last_3m`, `repayment_score_volatility_12m` | Summaries of the monthly scores |
| `missed_payments_12m`, `max_days_past_due_12m`, `avg_days_past_due_12m`, `days_past_due_at_snapshot` | Arrears history |
| `moratorium_months_12m`, `on_moratorium_at_snapshot` | Relief usage |
| `restructured_flag`, `months_since_restructure` | Restructured **before** the snapshot. Timestamped, so no leakage |
| **`default_90dpd_12m`** | **Primary target.** Reached 90+ DPD within the next 12 months |
| **`default_30dpd_12m`** | Secondary target. Went over 30 DPD within the next 12 months |
| `months_to_default`, `outcome_12m` | Outcome details (default, repaid, prepaid, active). **Never use as features** |

## `oracle_pd.csv`

`snapshot_id`, `oracle_pd_12m`: the true simulated 12-month default probability. It comes from 20 re-simulations of each loan's next year from its exact state, including information no bank sees. **For the ceiling comparison only; never a feature.**

## `environment_monthly.csv`: one row per month × district × sector, 2015-01 to 2025-12 (46,200 rows)

Join on `observation_period = period`, `district`, `sme_sector`.

| Columns | Provenance |
|---|---|
| `ccpi_yoy_pct`, `awpr_pct`, `usd_lkr`, `diesel_rs_l`, `petrol92_rs_l`, `electricity_tariff_index`, `tourist_arrivals`, `gdp_growth_*`, `unemployment_rate`, `private_credit_growth_pct`, `exports_usd_mn`, `remittances_usd_mn` | **Real** national series (quarterly series held for each month of the quarter) |
| `rainfall_z` | **Real** district rainfall anomaly (ERA5) |
| `power_cut_hours` | **Real**, approximate typical daily scheduled power cuts in 2022–23 |
| `district_tourism_dependence`, `district_flood_exposure`, `district_drought_exposure` | Research-based ratings (low/med/high) |
| `exposure_*` | Simulator assumption: sector sensitivity to each channel |
| `shock_*`, `sector_district_revenue_shock`, `sector_cost_multiplier`, `disaster_damage_probability` | **Simulator internals.** For analysis only, not realistic features |

`macro_national_monthly.csv` holds the real national series once per month.

## `loan_applications.parquet` / `.csv`: one row per application at the decision date, 2016-01 to 2024-12 (47,572 rows)

For the **new-applicant model**. Each row holds only information available at application. Split by `customer_id`.

| Column | Meaning |
|---|---|
| `application_id`, `application_period`, `customer_id` | Keys and decision month |
| `province` … `digital_payment_usage_score`, `existing_loans_count`, `crib_score`, `previous_default_flag` | Firm profile, latest reported accounts (or the application pack for first-time applicants) and bureau score, as in the snapshots |
| `loan_type`, `loan_amount_lkr_mn`, `loan_term_months`, `interest_rate_pct`, `rate_type`, `proposed_installment_lkr`, `collateral_type`, `collateral_value_lkr_mn`, `loan_to_value_ratio` | Proposed terms (the sized amount, or the requested amount if declined for capacity) |
| `decision` | `approved`, `declined_score` (bank score below cut-off) or `declined_capacity` (affordable amount below the minimum loan) |
| `loan_id` | The booked loan, for approved applications |
| **`default_90dpd_12m`** | 90+ DPD within 12 months of the decision. Observed for approved loans; **counterfactual** (simulated as if approved) for declined ones |
| `outcome_source` | `observed` or `counterfactual`. A real bank would only have the observed rows |

## `loans.parquet`: one row per loan (67,278)

Origination terms (`start_month`, `loan_type`, `collateral_type`, `amount`, `term`, `rate_at_origination`, `rate_type`, `collateral_value`), location and sector, and how the loan ended (`end_month`, `end_reason`: default, repaid, prepaid or active_at_end).

## `loan_monthly_performance.parquet`: one row per loan per month (2.3 million)

`outstanding_lkr_mn`, `instalment_lkr_mn`, `amount_due_lkr_mn`, `amount_paid_lkr_mn`, `days_past_due`, `interest_rate_pct`, and `status` (current, in_arrears, moratorium, default_90dpd, repaid or prepaid). Use it for roll-rate, survival or time-to-default analysis.
