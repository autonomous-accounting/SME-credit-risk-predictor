# Sri Lanka tourism and bank credit-quality research notes (for calibrating synthetic SME loan data)

Research date: 2026-12-27. Every number below comes from a cited source. Anything approximate, secondary or inferred is labelled.
**Access note:** cbsl.gov.lk returned HTTP 403 to automated fetches, and so did imf.org and CEIC. CBSL figures were therefore taken from (a) IMF country reports hosted on adb.org, (b) a mirror of the CBSL Financial Stability Review 2026 (srilankamirror.com, PDF checked as the genuine CBSL FSR 2026, ISBN 978-624-6764-32-6), (c) World Bank WDI (IMF FSI), and (d) press reports of CBSL releases (Daily FT, Daily Mirror, EconomyNext, Echelon). Rows sourced "via search summary" were not opened at the original page, so confidence is lower.

## 1. Files
- `tourism_monthly.csv`: monthly tourist arrivals, Jan 2015 to Nov 2026 (Dec 2026 not yet published). 143 data months plus 1 blank.
- `banking_asset_quality.csv`: 78 rows covering annual and quarterly NPL / Stage 3 ratios, finance companies, sectors and SMEs.
- `relief_and_regulation_timeline.csv`: 29 events covering moratoria, rate caps, definition changes, parate suspension and shocks.

## 2. Tourism
**Arrivals 2015 to 2023**: SLTDA Annual Statistical Report 2023, Table 15. The script checks that every row's months sum to the published annual total. https://www.sltda.gov.lk/storage/common_media/Annual_Statistical_Report_2023.pdf
**2024 and 2025**: SLTDA Monthly Arrivals Report, December 2025, Table 1. 2024 total 2,053,465; 2025 total 2,362,521 (+15.1%, a record).
**2026, Jan to Nov**: SLTDA 2026 reports page. These figures are provisional. The YTD total is 2,082,843.

Annual tourism earnings (USD mn):
| Year | USD mn | Source |
|---|---|---|
| 2015 | 2,980.6 | SLTDA ASR 2023 Table 12 |
| 2016 | 3,518.5 | same |
| 2017 | 3,924.9 | same |
| 2018 | 4,380.6 | same |
| 2019 | 3,606.9 | same |
| 2020 | 682.1 | same |
| 2021 | 506.9 | same |
| 2022 | 1,136.3 | same (ASR text: USD 1,136.3 mn) |
| 2023 | 2,067.9 | same (ASR text: USD 2,067.9 mn) |
| 2024 | ~3,169 (3.17 bn) | CBSL data via The Star / Daily Mirror (secondary) |
| 2025 | 3,219.2 (+1.6%) | Daily Mirror citing CBSL (secondary). Per-tourist spend fell from ~USD 1,543 to ~USD 1,363 |
Table 12 of the ASR came out garbled in pdftotext. Its earnings row was matched by order and cross-checked against the ASR's own text for 2022 and 2023, so confidence is medium-high.
2026 data point: March 2026 earnings were USD 223.7 mn, down 37% y/y (Daily FT, Middle East war).

Discrepancy: the 2020 arrivals total is 507,311 in Table 15 but 507,704 in Table 12.

Key shocks visible in arrivals (y/y change):
- **Easter attacks (21 Apr 2019):** May 2019 -70.8%, Jun -57.0%. Arrivals were still 9.5% below 2018 in Nov 2019 and 4.5% below in Dec 2019.
- **COVID:** zero arrivals Apr–Dec 2020. 2021 total was 194,495.
- **2022 crisis:** arrivals sagged again May–Sep 2022 (roughly 30–47k per month).
- **Recovery:** full by 2024–2025.
- **Cyclone Ditwah (late Nov 2025):** dampened Dec 2025 (+4.2%).
- **Middle East war:** Mar 2026 -19.8%, Apr 2026 -22.3%.

## 3. Banking asset quality: definitions and breaks
1. **Before 2018:** CBSL regulatory NPL classification (gross NPL ratio). Annual values are 3.24 / 2.63 / 2.50 for 2015–17 (World Bank WDI FB.AST.NPER.ZS, sourced from IMF FSI).
2. **1 Jan 2018:** SLFRS 9 (IFRS 9 ECL) became effective for accounting. CBSL issued adoption guidelines in Circular 04/2018 (31 Dec 2018). The headline "gross NPL ratio" still used the regulatory definition: 3.4% (2018), 4.7% (2019), 4.9% (2020), 4.5% (2021).
3. **1 Jan 2022:** Banking Act Direction No. 13 of 2021 (issued 14 Sep 2021) aligned loan classification with SLFRS 9. CBSL then switched its headline to the **Stage 3 loans ratio**. This is a structural break: 4.5% at end-2021 versus 8.4% in 2022-Q1. Part of the jump is definitional and part is the crisis. The two cannot be separated with the data found here.
4. **Stage 3 series (CBSL headline, "including undrawn amounts"):** 11.3 (end-22), 12.8 (end-23), 12.3 (end-24), 9.7 (end-25), 9.1 (2026-Q2). The peak was 13.6 in 2023-Q3. Source: IMF CR 26/111 Table 7. The raw PDF text order was used to map rows correctly: the first asset-quality row is excl.-undrawn, the second is incl.-undrawn. The CBSL headline numbers match the incl.-undrawn row.
5. **Two bases differ:** the World Bank / IMF FSI annual values for 2022–2025 (11.97 / 13.11 / 12.96 / 9.87) are slightly above the CBSL headline values. Keep the two bases separate.
6. **Moratoria artificially suppressed NPL recognition in 2020–2021.** Loans under moratorium were not classified NPL, and CBSL attributed the Q4-2020 NPL fall to rescheduling and moratoria. Bankers expected 10–20% of loans exiting moratoria to become troubled (Daily Mirror, 22 Apr 2021). For a synthetic generator, this means delinquency during moratorium months should be masked, with a catch-up wave when relief ends (2022 onward).

Quarterly pre-2022 points found: 2020-Q1 5.1, May-2020 5.6, 2020-Q2 5.4, 2021-Q1 4.6, 2021-Q2 5.0.
Quarterly points not found: 2015–2019, 2020-Q3, 2021-Q3.

## 4. Sector and SME asset quality (confidence: medium; mostly CBSL FSR 2026 text plus secondary reports)
- **Tourism Stage 3:** ~40% in 2024-Q2 (Echelon citing FSR 2024, secondary), 38.3% in 2025-Q2, 28.4% in 2026-Q2 (FSR 2026). Tourism default risk has been "persistently high since the latter part of 2022". Tourism is about 3.1% of bank credit.
- **Transportation:** 45.2% (2026-Q2), driven by one SOE.
- **Real estate:** 14.0% (2025-Q2), 10.4% (2026-Q2). Real estate is 13.7% of loans.
- **Manufacturing, trade and construction** (each above 10% of bank credit): "relatively high" Stage 3, declining. Values are in a chart only and were not extracted.
- **Construction:** 15.0% gross Stage 3 in 2022, the highest of any sector, with 20.2% of all Stage 3 loans. Source is the FSSR 2022 snippet; the exact date was not verified and confidence is low-medium.
- **Pre-2022 sector NPLs (press, CBSL data):**
  - End-Sep 2020: manufacturing 9.0, agriculture 7.3, trade 7.3.
  - End-2020 (preliminary): manufacturing 8.7, trade 7.4.
- **SMEs:**
  - SME NPL/Stage 3 ratio 21.9% at 2024-Q2, against 16.9% for non-financial corporations and 7.6% for individuals (Echelon citing CBSL FSR 2024, secondary). This is the only SME-specific ratio found.
  - FSR 2026: tourism- and construction-related MSMEs above 20% Stage 3 at 2026-Q2. Most MSME sectors were elevated but improving.
  - 72.8% of MSME credit sits in trade, agriculture, manufacturing and construction.
  - SME loans are about 11% of the banking loan portfolio (FSR 2026).
- **Stage 3 build-up, 1 Apr 2019 to 30 Sep 2024** (EconomyNext, 16 Jan 2025): about 494,000 loans worth Rs 886 bn were classified Stage 3 across the industry, and 99% of them were below Rs 25 mn.
- **Credit concentration, end-2023** (ADB RRP 58208): construction 15.5% of credit, agriculture 8.1%.
- **CBSL MSME size definition** (FSR 2026 footnote): micro, turnover ≤ Rs 15 mn; small, Rs 15–250 mn; medium, Rs 250 mn–1 bn.

## 5. SME lending volumes, rates and loan types
- **SME share:** about 11% of bank loans (FSR 2026). No annual SME credit stock or growth series was retrievable because the CBSL MSME credit survey pages were blocked.
- **SME rate series:** CBSL has run a monthly MSME credit survey since Jul 2020. It publishes AWSR (rate on the outstanding MSME loan stock) and AWNSR (rate on new MSME lending).
  - End-2020: AWSR 10.95%; AWNSR (Dec 2020) 8.53%.
  - Aug 2025: AWSR 11.66%, AWNSR 10.79% (Jul 2025: 11.78% and 10.77%).
  - CBSL said in Oct 2025 that small-business loan rates were back to about 10%, the early-2022 level.
  - Sources: Daily Mirror 7 and 21 Oct 2025, and CBSL MPR snippets, all via search.
- **AWPR (prime rate), annual averages:** 6.96 (2015), 10.49 (2016), 11.57 (2017), 11.55 (2018), 11.24 (2019). Source: World Bank WDI FR.INR.LEND (IMF IFS); 2020 onward is null in WDI.
- **AWPR, year-end weekly values for 2018–2024** (CBSL AER 2024 Key Economic Indicators, column mapping inferred, medium confidence): 12.09, 9.74, 5.81, 8.61, 27.24, 12.13, 8.90.
- **Other AWPR points:** peak ~29.7% in Sep 2022 (MSME federation citing CBSL). 8.94% in the week to 26 Dec 2025 (CBSL WEI).
- **Rate-cap regimes:** listed in the timeline CSV (2020–22 caps, 2023–24 caps).
- **Loan types seen in relief rules:** term/investment loans, working-capital loans, overdrafts (TODs), trade finance, leasing, pawning (gold-backed), and housing/personal loans. Moratorium rules differed by product, for example 3 months for personal loans ≤ Rs 1 mn and 6 months for business loans in 2020 (EconomyNext FAQ).
- **Concessionary schemes:**
  - Saubagya COVID-19 Renaissance Facility: working capital at 4% over 2 years; investment loans at AWPR + 1.5% over 5 years.
  - 2019 tourism working-capital loans at 3.4%.
  - 2025 budget SME window: Rs 20 bn, of which Rs 15 bn for performing SMEs and Rs 5 bn for viable defaulters.
  - RE-MSME PLUS scheme: Rs 25 bn earmarked for 2026.

## 6. Credit-loss calibration facts
- **Stage 3 impairment coverage** (CBSL via IMF CR 26/111): 45.2% (end-22), 49.0% (end-23), 54.1% (end-24), 55.5% (2025-Q3). One minus coverage gives a crude system-level proxy for expected loss given default, but coverage is not a realised recovery rate.
- **Net Stage 3 ratio:** 7.4% (2024-Q2) and 5.6% (2024-Q4) (IMF CR 25/162).
- **Recovery and insolvency** (World Bank Doing Business 2020, Colombo):
  - Secured-creditor recovery rate: 43.0 cents per USD.
  - Time to resolve: 1.7 years. Cost: 10% of the estate.
  - Typical outcome: piecemeal sale rather than going concern.
  - Source: subnational.doingbusiness.org LKA profile, via search.
- **Parate execution** (out-of-court foreclosure, Recovery of Loans by Banks (Special Provisions) Act No. 4 of 1990):
  - The SLBA claims that less than 1% of NPLs reached parate in 2019–2023, and that parate typically comes only after 3–4 years of moratoria, restructuring and revival efforts.
  - A 2025 report says Rs 38 bn was recovered from 557 borrowers through parate, about 0.4% of loans.
  - About 1,080–1,400 SME parate gazettings in 2024 (two sources disagree).
  - These are industry or advocacy figures, so confidence is low.
- **Relief scale:** across all phases from 2020 to early 2023, financial institutions approved over 3.3 mn concession requests worth Rs 5,994 bn (CBSL, Mar 2023).
- **Stage migration:** FSR 2026 states that climate shocks first show up as Stage 1→2 migration, then Stage 3. Bank Stage 2 loans rose 10.4% q/q in 2026-Q2, concentrated in overseas, trade and tourism lending. Finance-company Stage 2 loans rose sharply after Ditwah and the Middle East shock.
- **Not found:** no published days-past-due roll rates, cure rates, or re-default rates for restructured loans in Sri Lanka. Treat these as calibration assumptions and document them as such. One anchor is the bankers' 10–20% troubled-exit estimate for loans leaving moratoria (2021).

## 7. Gaps and confidence
- **High confidence:** SLTDA monthly arrivals for 2015–2025; Stage 3 quarterly series for 2022-Q1 to 2025-Q3 (IMF table, CBSL source); annual NPL for 2015–2021 (WDI/IMF FSI).
- **Medium confidence:** tourism earnings for 2024–25; quarterly 2020–21 NPL points (press); sector Stage 3 figures from FSR 2026 text; timeline dates from press reports of CBSL circulars.
- **Low or partial confidence:** construction 15.0% (2022, snippet); SME 21.9% and tourism ~40% for 2024-Q2 (secondary); parate statistics.
- **Gaps:**
  - No quarterly NPL for 2015–2019.
  - No sector-wise NPL for 2015–2019 or 2022–2023 (FSR 2023 and 2024 blocked).
  - No SME NPL time series beyond 2024-Q2.
  - No SME credit-volume series.
  - The Mar 2021 general (non-tourism) COVID moratorium terms are unconfirmed.
  - No 2016 flood relief directive found; no 2024 flood relief found.
  - Exact dates for the Apr 2022 cap removal and the Aug 2023 cap start are approximate.
  - Dec 2026 tourist arrivals are not yet published.
- **Re-checking blocked pages:** the CBSL FSR 2023/2024 PDFs, the CBSL MSME credit survey and the Financial Soundness Indicators PDFs would fill most gaps. They need a browser download, because cbsl.gov.lk blocks automated fetches.

## 8. Source URLs
- SLTDA ASR 2023: https://www.sltda.gov.lk/storage/common_media/Annual_Statistical_Report_2023.pdf
- SLTDA Dec 2025 monthly report: https://www.sltda.gov.lk/storage/common_media/Monthly_Tourits_Arrivals_Report-December-2025-Final.pdf
- SLTDA 2026 monthly reports: https://www.sltda.gov.lk/en/monthly-tourist-arrivals-reports-2026
- IMF CR 26/111 (5th/6th EFF reviews, 2026): https://www.adb.org/sites/default/files/project-documents/59296/59296-001-ld-1192141-en.pdf
- IMF CR 25/162 (4th EFF review, Jul 2025): https://www.adb.org/sites/default/files/linked-documents/58023-001-imf.pdf
- CBSL Financial Stability Review 2026 (mirror): https://srilankamirror.com/media/wordpress/uploads/2026/10/5106c2065e6ba6596545-CBSL.pdf (original: https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/publications/fssr/fsr_2026e.pdf)
- ADB RRP 58208-001 (Oct 2024): https://www.adb.org/sites/default/files/project-documents/58208/58208-001-rrp-en.pdf
- World Bank WDI NPL: https://api.worldbank.org/v2/country/LKA/indicator/FB.AST.NPER.ZS?format=json
- World Bank WDI lending rate: https://api.worldbank.org/v2/country/LKA/indicator/FR.INR.LEND?format=json
- Daily FT, 8 May 2019 (tourism relief): https://www.ft.lk/top-story/Billions-in-support-to-boost-battered-tourism/26-677805
- Daily Mirror, 21 Sep 2021 (tourism moratorium to Jun 2022): https://dailymirror.lk/print/business-news/COVID-relief-on-tourism-sector-loans-extended-to-June-2022/273-220797
- Daily FT, 21 Jul 2022 (2022 concessions): https://www.ft.lk/Front-Page/CBSL-directs-banks-to-extend-debt-moratorium-to-all-for-six-more-months/44-737747
- Daily Mirror, 22 Jul 2022: https://dailymirror.lk/print/business-news/Tourism-sector-welcomes-CBSL-directive-to-banks-to-extend-moratoria/273-241578
- EconomyNext, 21 Jun 2020 (COVID FAQ): https://economynext.com/sri-lankas-central-bank-explains-covid-19-credit-scheme-in-faqs-71302/
- Daily FT, 3 Mar 2023: https://ft.lk/front-page/CBSL-announces-new-concessions-to-debt-of-MSMEs-and-individuals/44-745901
- Daily Mirror, 27 Mar 2024 (2023 caps repeal): https://www.dailymirror.lk/business/Ends-interest-rate-caps-and-forced-reduction-in-overall-lending-rates/215-279670
- Daily Mirror, 25 Apr 2022 (caps lifted): https://dailymirror.lk/print/business-news/Central-Bank-lifts-rate-caps-on-lending-products-as-rates-soar/273-235625
- Ada Derana, 26 Feb 2024 (parate suspension): https://adaderana.lk/news/97546/cabinet-decides-to-suspend-parate-executions
- Daily Mirror, 11 Dec 2024: https://dailymirror.lk/business-news/SMEs-gain-breathing-space-as-suspension-on-parate-execution-extended-till-March-2025/273-297842
- Daily Mirror, 10 Apr 2025: https://www.dailymirror.lk/business-news/SMEs-get-further-reprieve-on-parate-law-execution/273-306461
- Daily FT, 23 Dec 2024 (Circular 4/2024): https://www.ft.lk/front-page/CBSL-announces-relief-measures-to-assist-troubled-SMEs/44-770922
- EconomyNext, 16 Jan 2025: https://economynext.com/sri-lanka-announces-relief-package-for-smes-199823/
- Daily FT, 8 Dec 2025 (Ditwah relief): https://www.ft.lk/top-story/CBSL-directs-banks-on-debt-relief-for-disaster-hit-borrowers/26-785381
- Daily Mirror, 31 Aug 2021 (quarterly NPL 2021): https://www.dailymirror.lk/business-news/Banking-sector-asset-quality-sour-slightly-in-2Q-reversing-gains-made-in-1Q/273-219368
- Daily Mirror, 22 Apr 2021: https://www.dailymirror.lk/Business-News/Most-NPLs-from-those-who-didnt-apply-for-moratorium-Survey/273-210372
- Sunday Times, 24 Nov 2019: https://www.sundaytimes.lk/191124/business-times/sri-lankan-banking-sector-feels-the-distress-amidst-rising-npls-379249.html
- Echelon, 9 Dec 2024 (FSR 2024 sector figures): https://echelon.lk/mitigating-banking-industry-risks-needs-fiscal-reforms
