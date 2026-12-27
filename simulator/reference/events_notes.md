# Notes on events_timeline.csv: sources, confidence and how severity was scored

The research date is 27 Dec 2026. The timeline has 69 events, sorted by start date: one pre-period event (Dec 2014) followed by 2015-2026.

## How severity_0_to_1 was scored (my judgement)

The score is the shock's effect on a typical affected SME's ability to repay, at national scale. One calibration point was fixed first: the 2022 rupee-float, inflation and interest-rate shock scores 0.95.

| Score | Meaning | Examples |
|---|---|---|
| 0.85-0.95 | National, multi-channel, more than 6 months of income loss | 2022 FX and inflation; COVID first wave; 2022 fuel crisis; Cyclone Ditwah |
| 0.55-0.80 | National, or very hard on several sectors | Default; power cuts; construction freeze; Easter attacks; Delta lockdown; 2026 Middle East war; fertiliser ban; 2016-17 drought |
| 0.30-0.50 | Regional disasters, or national single-channel shocks | Roanu; May 2017 floods; second and third COVID waves; tax hikes; US tariffs |
| 0.05-0.25 | Local or short shocks, or policy with small effects | Riots; minor floods; elections |

Positive shocks, such as rate cuts, the IMF programme, GSP+ and tariff cuts, carry a small positive severity and are labelled "POSITIVE" in magnitude_facts. Their channels end in "_positive". The dataset generator should apply them as risk reductions, not increases.

Severity is national. For district-specific events, scale it by the district list. For sector-specific events, scale it by the sector list.

**recovery_months_estimate:**
- It means months after end_date until sector activity is back to its pre-shock trend.
- 0 means a persistent or structural policy, or a positive event with no recovery needed.

**Date fields:**
- When an event is still running at 27 Dec 2026, end_date is set to 2026-12-27. This applies to the 2026 drought and to the 2026 rupee and policy-rate episode.
- The fertiliser-ban row uses end_date 2022-12-31, when fertiliser supply had broadly normalised. The ban itself was lifted around 21-24 Nov 2021.

## Monthly power cuts, 2022 to early 2023 (approximate)

| Month | Typical scheduled cut per day | Confidence |
|---|---|---|
| Jan 2022 | Sporadic, under 1 h | low |
| Feb 2022 | Started, about 4.5-7 h on some days late in the month | medium |
| Mar 2022 | 7.5-10 h, peaking at about 13 h on 30-31 Mar | medium (the 13 h figure is cited by Xinhua via DT Next) |
| Apr 2022 | About 3-4 h | medium |
| May 2022 | About 3-4 h after the 9 May unrest; brief longer cuts | low |
| Jun 2022 | About 2-3 h | medium |
| Jul 2022 | About 2-3 h | medium |
| Aug 2022 | 1-3 h; 3 h approved 16-19 Aug | medium-high (Daily FT) |
| Sep 2022 | About 1-2 h (extended from 23 Sep) | medium |
| Oct 2022 | About 1-2.5 h. The CBSL 2022 timeline also mentions cuts of over 10 h; this conflicts and may refer to Mar 2022 | low |
| Nov 2022 | About 2-2.3 h | medium |
| Dec 2022 | About 2h20m (1 h day plus 1h20m night); none on 24-26 Dec | high (PUCSL) |
| Jan 2023 | About 2 h (for example, 24 Jan) | high |
| Feb 2023 onward | Phased out after the 15 Feb 2023 tariff hike | medium (end date not confirmed) |

## Main sources used, by topic

**Cyclone Ditwah (2025)**
- ReliefWeb and OCHA situation reports (Dec 2025)
- World Bank GRADE press release, 22 Dec 2025
- CBSL relief circular, 5 Dec 2025
- Open Magazine, 13 Apr 2026
- Greenpeace brief, Feb 2026

**2026 Middle East war and its effects**
- Al Jazeera, 27 Mar 2026
- Malay Mail, 22 Mar 2026
- Bloomberg, 17 Apr 2026 (Hormuz reopened)
- Daily FT tourism articles, Mar-Apr 2026
- SLTDA (weekly and monthly reports)
- PUCSL, through Daily FT and Newsfirst (tariffs)
- NewsOnAir and Trading Economics (OPR hike to 8.75% on 26 May 2026)
- Ada Derana Biz (rupee at Rs 354 on 21 May 2026)
- Daily FT, 16 Dec 2026 (Q3 GDP 2.6%; sector detail)

**2026 drought**
- Newsfirst, 2 Sep 2026 (DMC figures)
- UCA News
- AP (Oct 2026)

**Aug 2026 central highlands floods:** Al Jazeera, 4 Aug 2026.

**Nov 2026 Colombo flash floods:** EconomyNext, 9 Nov 2026.

**US tariffs**
- Ada Derana and Newsfirst (Aug 2025)
- Holland & Knight and Cozen O'Connor (Supreme Court ruling, 20 Feb 2026; Section 122)
- Daily Mirror, 25 Jul 2026 (Section 301 10% tier)
- IPS, via Ada Derana Biz

**Older events**
- Cyclone Roanu: OCHA, GFDRR and UNDP PDNA.
- May 2017 floods: Wikipedia, UNICEF and ACAPS.
- 2016-17 drought: ReliefWeb, WFP and FAO.
- Easter attacks: CBSL Annual Report 2019 Box 9; Daily FT.
- Fertiliser ban: Al Jazeera 2021, Mongabay 2022 and the IPS/MSU study.
- June 2024 floods: ADRC, ECHO and Wikipedia.
- Cyclone Fengal (Nov 2024): ReliefWeb.
- Tea: Daily FT and Daily Mirror (Tea Board figures).
- Coconut: Daily Mirror and Sunday Times.

**Political events (from memory, standard facts):** Wikipedia articles on the 2018 constitutional crisis, the 2018 and 2019 anti-Muslim riots, the 2022 protests, COVID-19 in Sri Lanka, X-Press Pearl and Cyclone Burevi.

## Confidence by item

**High: verified this session, or well known with exact dates**
- Easter attacks
- COVID lockdown dates
- 2018 constitutional crisis
- 2022 default date
- Aragalaya milestones
- IMF EFF approval, 20 Mar 2023
- 2024 elections
- US tariff path: 44%, 30%, 20%, then 10%
- Ditwah figures
- 2026 fuel and QR measures
- 2026 tourism figures
- 2026 OPR hike
- 2026 drought figures (as of Sep and Dec)
- 2025 and 2026 GDP

**Medium: from memory, not re-fetched**
- VAT, SSCL and income-tax dates and rates
- Electricity tariff percentages for 2022-2025
- Import-restriction dates
- The rupee at about 360-370 in 2022
- Inflation peak of 69.8%
- GDP for 2020 and 2022
- Apparel export values by year
- Tourism arrivals for 2015-2017 and 2020-2024
- Tea output for 2015-2019
- Construction contraction of about -19% in 2022
- Kerosene price of Rs 87 to Rs 340

**Low: flagged in the CSV with "approximate" or "not re-verified"**
- Magnitudes for the Dec 2014 floods, May 2018 floods, Dec 2018 northern floods, June 2021 floods, Nov 2021 floods, Cyclone Burevi, fall armyworm and the Aug 2023 drought
- Parate-execution suspension dates
- Coconut output in 2017
- Rubber production series
- Gem export values
- Share of tea exports going to the Middle East
- Whether 2026 fuel rationing and the four-day week were still in force by end-2026. Not found; one unverified headline mentions a November 2026 fuel price revision.

## Known conflicts in the sources

- **Roanu damage:** the PDNA preliminary figure is above USD 572 m; Wikipedia gives about USD 2 bn.
- **Ditwah deaths:** 618 to 643 depending on the date of the report. Missing: 173 to 183.
- **Ditwah paddy damage:** a UN/Reuters figure of 575,000 ha destroyed, against a Greenpeace survey finding 12% lower average paddy output. These are different measures and should not be compared.
- **Fertiliser ban paddy effect:** a ministry survey finds -53% for Maha 2021/22 yields, while the IPS matched-sample study finds no significant farm-level effect.
- **Start of the 2026 four-day week:** reported as 16 Mar or 18 Mar.
- **2025 arrivals:** 2,362,521 (SLTDA headline); one SLTDA report gives 2,333,797.

## Suggested use in the synthetic generator

1. Build a monthly shock intensity for each district and sector:
   - Take each event's severity.
   - Multiply it by a 0/1 match on district and sector.
   - Apply a time profile: a linear ramp from start_date to peak_date, a plateau to end_date, then exponential decay with a half-life of about recovery_months_estimate / 2.
2. Add the district exposure columns to weather-driven events:
   - flood_exposure and landslide_exposure, as low/med/high mapped to 0.3/0.6/1.0, for floods and landslides.
   - drought_exposure for droughts.
3. Use tourism_dependence for tourism-channel events.
4. Apply lagged effects:
   - Coconut: about 12 months after drought.
   - Tea: 3-6 months.
   - Default events: 3-9 months, since 90 days past due needs time to accrue after the shock.
   - Shift effects past moratorium windows: Mar 2020 to about 2021-22 for COVID moratoria (tourism longer), and Dec 2025 to Jun 2026 for Ditwah relief.
