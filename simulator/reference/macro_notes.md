# Sri Lanka macro calibration data, Jan 2015 – Dec 2026: sources and caveats

Collected on 2026-12-27. No value is invented. Values are either published figures, or simple arithmetic on published levels (YoY from index or level, monthly mean of daily rates). Each derived value is labelled in this file or in the row's `flags` column.

Files:
- `macro_monthly.csv`: one row per month, 2015-01 to 2026-12.
- `macro_quarterly.csv`: one row per quarter, 2015-Q1 to 2026-Q3.
- `policy_and_prices_changes.csv`: dated list of policy-rate, SRR, fuel-price and electricity-tariff changes.
- Working inputs (kept for audit): `fuel_prices.csv`, `tariffs_policy_rates.csv`, `awpr_credit_news.csv`, `dl/` (raw downloads), `er/` (CBSL Data Library extracts).

## Access notes
- **cbsl.gov.lk** returns HTTP 403 to every automated fetch, so no CBSL web page or PDF was read directly. CBSL figures came from two other routes:
  - the CBSL Economic Data Library at https://www.cbsl.lk/eresearch/ (a different host, which is reachable);
  - news reports citing CBSL.
- **Monthly series in the Data Library stop in Feb/Mar 2024** (AWLR, private credit) or **Dec 2022** (merchandise trade). **Daily series, such as policy rates, run to 24 Dec 2026.**
- **The Department of Census and Statistics site (statistics.gov.lk) is fully accessible.** It supplied CPI, GDP and the Labour Force Survey reports.

---
## Monthly series (`macro_monthly.csv`)

### ccpi_yoy_pct: Colombo Consumer Price Index, headline YoY %
- **Source:** DCS "Movements of the CCPI" tables, read as PDFs.
  - Base 2013=100: https://www.statistics.gov.lk/Resource/en/InflationAndPrices/CCPI/MOVEMENTS_of_CCPI_with_MV_Base2013-100.pdf
  - Base 2021=100: https://www.statistics.gov.lk/Resource/en/InflationAndPrices/CCPI/MOVEMENTS_of_CCPI_with_MV_Base2021.pdf
- **Coverage:** 2015-01 to 2026-11, all published figures (not computed).
- **Base change:** values up to 2023-01 use 2013=100; values from 2023-02 use 2021=100. Column `ccpi_base` records the base for each row.
  - DCS publishes no YoY on the 2021 base for Jan 2023, so 2023-01 takes the 2013-base figure (54.2%).
  - Around the switch the two bases differ by a few points. For Feb 2023, for example, the 2021 base gives 50.6%, while the old base was running about 50–54%. Treat the switch as a small level break.
- **Cross-check:** the IMF CPI dataflow (IMF.STA,CPI LKA, 2021=100 linked index) holds the same index values.
- **Confidence:** high.

### ncpi_yoy_pct: National Consumer Price Index, headline YoY %
- **Source:** DCS "Movements of the NCPI".
  - Base 2013=100: https://www.statistics.gov.lk/Resource/en/InflationAndPrices/NCPI/MovementsOf-NCPI-2013.pdf
  - Base 2021=100: https://www.statistics.gov.lk/Resource/en/InflationAndPrices/NCPI/MovementsOf-NCPI.pdf
- **Coverage:** 2015-01 to 2026-11, all published.
  - 2013 base through 2022-12; 2021 base from 2023-01 (column `ncpi_base`).
- **Confidence:** high.
- **Context:** inflation rose to about 9–10% in H2 2026. NCPI was 9.8% and CCPI 9.4% in Nov 2026, after deflation in late 2024 and early 2025.

### usd_lkr_avg: LKR per USD, monthly average
- **Source:** US Federal Reserve H.10 / G.5 data via FRED.
  - Monthly average EXSLUS: https://fred.stlouisfed.org/graph/fredgraph.csv?id=EXSLUS
  - Daily DEXSLUS: https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXSLUS
- **Coverage:** 2015-01 to 2026-11 published.
  - 2026-12 is the mean of daily rates up to 18 Dec 2026 and is flagged as a partial month.
- **Differences from CBSL:** these are New York noon buying rates. They track the CBSL middle rate closely, but they are not the CBSL official series.
- **The float:** the rupee was held near 200–203 until early March 2022. The float of 7–8 March 2022 moved it to about 360 by May 2022.
- **Confidence:** high.

### awpr_pct: Average Weighted Prime Lending Rate
- **What each value is:** one weekly AWPR reading per month, not a monthly average.
  - Normally the last week of the month. Where that week was not found, the latest week found in the month.
  - The exact week is in `flags` as "awpr=weekly reading w/e YYYY-MM-DD".
- **Sources:**
  - CBSL Weekly Economic Indicators PDFs, quoted through search results because cbsl.gov.lk itself is blocked;
  - Treasury Weekly Economic Reports (treasury.gov.lk) for 2016–17;
  - CBSL Recent Economic Developments for end-2015 and end-Sep 2016;
  - news reports citing CBSL;
  - tradingeconomics only for Oct–Nov 2026, as a cross-check.
  - URLs for every value are in `awpr_credit_news.csv`.
- **Coverage:** 2015-01 to 2026-11.
  - 134 months observed and 9 linearly interpolated: 2015-02, -03, -04, -05, -07, -10, -11, 2016-01 and 2016-03. Each is flagged "awpr INTERPOLATED".
  - Dec 2026 is not yet published.
- **Caveat:** single-week readings are noisier than monthly averages. For example, Oct 2018 reads 12.82, a spike during the political crisis, against 11.74 in Sep and 12.03 in Nov.
- **Data Library check:** the CBSL Data Library lists AWPR (item IDs 8629 and 12921) but returned no observations.
- **Confidence:** medium-high.

### awlr_pct: Average Weighted Lending Rate, all outstanding loans of licensed commercial banks (extra column)
- **Source:** CBSL Data Library, item 8630, monthly.
- **Coverage:** 2015-01 to 2024-02 from the Data Library, then 2024-04 to 2026-02 from news citing CBSL.
  - Missing months: 2024-03, 2024-05 and 2024-08.
- **Confidence:** high up to 2024-02; medium afterwards.

### private_credit_growth_yoy_pct: credit to the private sector by commercial banks, YoY %
- **Source:** CBSL Data Library.
  - Item 8647: "Credit to the Private Sector", LKR mn, from the M2b monetary survey of licensed commercial banks (DBUs + OBUs).
  - Item 13442: "Credit to the Private Sector Annual change (%)".
- **Method:** YoY is computed from the monthly levels.
  - Computed values match CBSL's published annual change to within 0.01pp for every month of 2022-01 to 2024-02 (24 months checked).
  - 2024-03 is the published CBSL figure (3.60%).
- **Coverage:** 2015-01 to 2024-03 from the Data Library.
  - Levels for Jul–Sep 2023 are missing from the Library. 2023-09 uses CBSL's published %; 2023-07 and 2023-08 are blank.
  - 2024-04 to 2026-08 come from news reports citing CBSL monetary-sector releases (`awpr_credit_news.csv`), with 2024-05 missing. YoY growth reached about 24–26% in 2026.
  - 2026-09 onwards is not yet found.
- **Confidence:** high up to 2024-03; medium (news-sourced) afterwards.

### exports_usd_mn / imports_usd_mn: merchandise trade, USD million
- **Main columns:** IMF International Merchandise Trade Statistics (IMTS).
  - Series: XG_FOB_USD (exports, fob) and MG_CIF_USD (imports, cif), counterpart G001 (world).
  - API: https://api.imf.org/external/sdmx/2.1/data/IMF.STA,IMTS/LKA..G001.M
  - Coverage: 2015-01 to 2026-08. The series is a single consistent source.
- **Extra columns `exports_cbsl_usd_mn` / `imports_cbsl_usd_mn`:** CBSL official figures (Data Library items 8484 and 8485), 2015-01 to 2022-12.
- **The two sources differ in level.** In 2015 the IMF values run about 10–15% below CBSL's. In 2019–2022 they run about 1–4% below for exports and 3–7% below for imports.
  - Likely causes: CBSL adjusts Customs data for coverage and timing, and IMF IMTS draws on unadjusted Customs or DOTS data.
  - For headline levels, use the CBSL columns. For a consistent monthly path through 2026, use the IMF columns.
- **Gap:** CBSL monthly trade for 2023-01 onwards was not collected.
- **Confidence:** medium-high.

### workers_remittances_usd_mn: workers' remittances, USD million, monthly (extra column)
- **Source:** CBSL Data Library, item 8625, balance-of-payments secondary income.
- **Coverage:** 2015-01 to 2025-08.
- **Annual sums (USD mn):** 2015 6,980; 2016 7,242; 2017 7,164; 2018 7,023; 2019 6,717; 2020 7,104; 2021 5,492; 2022 3,789; 2023 5,970; 2024 6,576; Jan–Aug 2025 5,116.
- **World Bank cross-check:** indicator BX.TRF.PWKR.CD.DT, "personal remittances", which has a broader definition. It gives USD 6.72bn for 2024 and 8.31bn for 2025.
  - https://api.worldbank.org/v2/country/LKA/indicator/BX.TRF.PWKR.CD.DT
- **Confidence:** high.

---
## Quarterly series (`macro_quarterly.csv`)

### GDP growth, real, YoY %: total and Agriculture / Industry / Services
- **Source:** DCS "Quarterly time series of GDP at constant (2015) prices", Excel file ts_Q_constant.xls, last updated 15 Dec 2026.
  - https://www.statistics.gov.lk/NationalAccounts/StaticalInformation/2015/Reports/ts_Q_constant
- **Method:** growth is computed from the constant-price levels.
  - Total = GDP at market prices; the sectors are the gross value added of each sector.
  - Every computed value equals the file's own "% growth" sheet to 0.1pp.
  - 2026-Q3 = 2.6%, matching the DCS headline.
- **Coverage:** 2016-Q1 to 2026-Q3.
  - 2015 quarters are blank because the 2015-base series has no 2014 comparator. The older 2010-base series (2015 annual growth about 5.0%) was not used.
- **Revisions:** 2025 figures are revised; 2026 figures are provisional.
- **2018-Q4 to 2019-Q2 checked again:** 2018-Q4 is −3.5% (industry −18.1%), 2019-Q1 −0.1% and 2019-Q2 −1.8%. These are the current official figures of the DCS 2015-base series.
  - IMF QNEA, which is sourced from DCS, gives real GVA growth of −3.4%, −0.1% and −1.8% for the same quarters.
  - Annual sums match DCS's 2015-base annual growth: 2018 +2.3%, 2019 −0.2%, 2020 −4.6%.
  - The negative 2018-Q4 is a feature of the rebased series. Construction GVA falls from Rs 500bn in 2017-Q4 to Rs 299bn in 2018-Q4.
  - The first-published 2010-base figure was positive (about +1.8%). The affected rows are flagged in the file.
- **Confidence:** high.

### unemployment_rate: % of labour force, population aged 15+
- **Source:** DCS Sri Lanka Labour Force Survey quarterly reports, one PDF per quarter.
  - Index page: https://www.statistics.gov.lk/LabourForce/StaticalInformation/QuarterlyReports
  - Example file: https://www.statistics.gov.lk/Resource/en/LabourForce/Quarterly_Reports/2025Q4report.pdf
- **Extraction:** each headline was read from the sentence "the unemployment rate for the … quarter … is X percent" in that quarter's report. Three exceptions are flagged in the file:
  - 2016-Q2: computed from the report table.
  - 2019-Q1 and 2019-Q2: taken from the Selected Indicators table in the 2019-Q4 report.
  - 2021-Q3 and 2022-Q3 to 2024-Q4: taken from the data labels of Figure 3 in later reports.
- **Coverage:** 2015-Q1 to 2026-Q2. 2026-Q3 is not yet released.
- **IMF series not used:** the IMF Labour Statistics dataflow (IMF.STA,LS) has a quarterly series to 2024-Q4 that runs 0.0–0.2pp below DCS headlines, for example 2020-Q3 5.63 vs 5.8.
- **Survey break:** 2025 onward appears to use updated (Census 2024) population weights. The household population aged 15+ drops from 17.5m (2024) to 16.9–17.1m (2025–26), so read the step down to about 3.8% in 2025 with that in mind.
- **Confidence:** high; medium for the figure-label quarters.

---
## Dated changes (`policy_and_prices_changes.csv`)

### Policy rates
- **Content:** SDFR/SLFR changes 2015–2024. From 27 Nov 2024 the single OPR, with SDFR/SLFR = OPR ± 50bp. The `note` column starts with [SDFR]/[SLFR]/[OPR].
- **Holds:** OPR hold decisions for 2025–2026 are listed with new_value equal to the current level.
- **Sources:** CBSL press-release URLs taken from search results (not fetched), and news reports.
- **Verification:** every level from 2015 to 2026 was cross-checked against the CBSL Data Library daily series: SDFR item 8780, SLFR 8784, OPR 14343. Those series run to 24 Dec 2026.
  - All levels agree.
  - Library dates are the first business day at the new rate. They can sit 1–4 days after the announcement date used in the file, for example 8 Apr 2022 vs 11 Apr 2022.
  - The Library also confirms the latest move: on 20 Nov 2026, OPR 9.00, SDFR 8.50, SLFR 9.50.
- **Corrections to commonly quoted dates:**
  - the 2016 hikes were in Feb and Jul;
  - the Jul 2022 decision was a +100bp hike;
  - May 2022 was a hold.
- **SRR rows** have item = "other". The SRR has been 2.00% since 16 Aug 2023.

### Fuel prices (fuel_petrol92 / fuel_diesel), LKR per litre, CPC
- **Main source:** CPC's official price archive JSON: https://api.ceypetco.gov.lk/api/admin/historical-prices/active
  - The archive columns are LP92 (Petrol 92) and LAD (Auto Diesel).
  - About 35 revisions were cross-checked against news, Treasury and Ministry releases, and all matched.
- **Coverage:** level in force on 1 Jan 2015 (Rs 150 petrol / Rs 111 diesel) plus 66 revisions up to 30 Nov 2026 (Rs 394 / Rs 397).
- **Dates:** each date is the first full day at the new price. Archive-only rows may be off by one day.
- **Price freezes:** no Petrol 92 or diesel change Feb 2015 – Apr 2018 or Oct 2019 – May 2021. Only the CPC archive confirms these freezes.
- **LIOC:** Lanka IOC priced above CPC in late 2018 and Feb–Apr 2022. These rows hold CPC prices only.

### Electricity tariffs (item = electricity_tariff)
- **Units:** new_value is the PUCSL-approved average % change. Sector-specific changes are in the note.
- **2015–2021:** no revisions. PUCSL's decision list jumps from 2014 to Aug 2022.
- **Revisions from 2022:**

| Effective | Average change |
|---|---|
| Aug 2022 | +75% |
| Feb 2023 | +66% |
| Jul 2023 | −14.2% |
| Oct 2023 | +18% |
| Mar 2024 | −21.9% |
| Jul 2024 | −22.5% |
| Jan 2025 | −20% |
| Jun 2025 | +15% |
| Apr 2026 | +10% |
| 11 May 2026 | blank: +18% for large categories only, with about 95% of consumers held at 0% by subsidy; no system average published |

- **No-change decisions** (Oct 2025, Jan 2026, Jul 2026, Nov 2026) are recorded as 0.
- **Known conflicts:**
  - Jan 2025 start date: 17 vs 18 Jan.
  - Jul 2024 sector cuts differ between outlets.

---
## Known gaps (summary)
1. **AWPR:** 9 interpolated months in 2015–16. Every value is a single weekly reading, not a monthly average. Dec 2026 is missing.
2. **Private credit YoY:** 2023-07, 2023-08, 2024-05 and 2026-09 onwards are missing.
3. **AWLR:** 2024-03, 2024-05, 2024-08 and 2026-03 onwards are missing.
4. **Trade:** no data after 2026-08. No CBSL-basis monthly trade from 2023 onwards (IMF IMTS used instead).
5. **GDP:** no 2015 quarterly growth on the 2015 base.
6. **Unemployment:** 2026-Q3 not yet published.
7. **Remittances:** monthly data stop at 2025-08.
8. **USD/LKR:** Dec 2026 is a partial month.
