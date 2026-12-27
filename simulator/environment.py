"""Monthly economic environment for the simulator, built from real Sri Lankan reference data.

Real inputs (simulator/reference/): CCPI inflation, AWPR, USD/LKR, retail fuel prices, electricity tariff
revisions, quarterly sector GDP growth, unemployment, private-credit growth, exports, tourist arrivals,
district rainfall (ERA5 via Open-Meteo), a dated event timeline and the debt-relief timeline.

Output: national drivers per month, and per (month, district, sector) a log revenue shock and a cost
multiplier. Months before ENV_START (the 2013-2014 burn-in used only to season loans) reuse the 2015
average values.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

REF = Path(__file__).resolve().parent / "reference"

# Scheduled power cuts, typical hours per day (events_notes.md, approximate; midpoints of the ranges).
POWER_CUT_HOURS = {"2022-02": 3.0, "2022-03": 9.0, "2022-04": 3.5, "2022-05": 3.5, "2022-06": 2.5,
                   "2022-07": 2.5, "2022-08": 2.0, "2022-09": 1.5, "2022-10": 1.8, "2022-11": 2.2,
                   "2022-12": 2.3, "2023-01": 2.0, "2023-02": 1.0}

# Events whose effect is not already carried by a real data series, mapped to the channel they act on.
# Tourism, inflation, FX, rates, fuel prices and rainfall come from data, so the matching events are not
# applied a second time. Severity comes from events_timeline.csv.
EVENT_CHANNEL = {  # event -> (channel, scale)
    "E017": ("mobility", 0.35), "E022": ("mobility", 1.0), "E024": ("mobility", 0.6), "E027": ("mobility", 0.5),
    "E031": ("mobility", 0.8), "E039": ("mobility", 0.4), "E035": ("fuel_shortage", 1.0),
    "E063": ("fuel_shortage", 0.6), "E026": ("import_shortage", 1.0), "E023": ("import_shortage", 0.6),
    "E028": ("fertiliser", 1.0), "E037": ("construction", 1.0), "E020": ("export_demand", 1.0),
    "E043": ("export_demand", 1.0), "E059": ("export_demand", 0.8), "E041": ("real_income", 1.0),
    "E014": ("confidence", 1.0), "E003": ("confidence", 0.5), "E040": ("confidence", 1.0),
    "E011": ("confidence", 0.5), "E018": ("confidence", 0.5), "E008": ("export_demand", 0.5),
    "E009": ("export_demand", 0.8), "E045": ("confidence", 1.0), "E049": ("confidence", 1.0),
}
# Months an event keeps acting after its end date, capped per channel: curfews and fuel queues stop
# hurting soon after they end; sentiment and sector freezes fade more slowly.
RECOVERY_CAP = {"mobility": 1, "fuel_shortage": 2, "confidence": 6, "export_demand": 6, "import_shortage": 3,
                "fertiliser": 12, "construction": 12, "real_income": 3}
# Curfew-type events whose recorded end date covers a longer aftermath: mobility effect limited to these months.
MOBILITY_MONTHS = {"E017": 1, "E039": 4}
DISASTER_CATEGORY = "disaster"
LEVEL = {"low": 0.6, "med": 1.0, "high": 1.4}


def months(start=C.SIM_START, end=C.SIM_END):
    return pd.period_range(start, end, freq="M")


def _monthly(df, col, idx, how="ffill"):
    s = df.set_index("period")[col].astype(float)
    s.index = pd.PeriodIndex(s.index, freq="M")
    s = s.reindex(idx)
    s = s.interpolate(limit_area="inside") if how == "interp" else s
    return s.ffill().bfill()


def _step_series(dates, values, idx, start_value):
    """Piecewise-constant monthly series from dated revisions (value in force for most of the month)."""
    s = pd.Series(np.nan, index=idx)
    s.iloc[0] = start_value
    for d, v in sorted(zip(pd.to_datetime(dates), values)):
        p = (d + pd.Timedelta(days=15)).to_period("M")  # a change late in a month counts from the next
        if p in s.index:
            s.loc[p] = v
    return s.ffill()


def event_intensity(events, idx, cap=None, max_months=None):
    """Monthly intensity in [0, 1] per event: 1 from start to end, then a linear decay over recovery."""
    out = {}
    cap, max_months = cap or {}, max_months or {}
    pos = {p: i for i, p in enumerate(idx)}
    for _, e in events.iterrows():
        s = pd.Timestamp(e.start_date).to_period("M")
        f = pd.Timestamp(e.end_date).to_period("M")
        rec = int(e.recovery_months_estimate) if pd.notna(e.recovery_months_estimate) else 0
        rec = min(rec, cap.get(e.event_id, rec))
        if e.event_id in max_months:
            f = min(f, s + max_months[e.event_id] - 1)
        v = np.zeros(len(idx))
        for p, i in pos.items():
            if s <= p <= f:
                v[i] = 1.0
            elif f < p and rec > 0:
                k = (p - f).n
                v[i] = max(0.0, 1 - k / (rec + 1))
        out[e.event_id] = v
    return pd.DataFrame(out, index=idx)


def load_reference(ref=REF):
    r = {name: pd.read_csv(ref / f"{name}.csv") for name in [
        "macro_monthly", "macro_quarterly", "fuel_prices", "policy_and_prices_changes", "tourism_monthly",
        "events_timeline", "district_profiles", "rainfall_monthly", "relief_and_regulation_timeline"]}
    return r


def national_drivers(r, idx):
    m = r["macro_monthly"]
    env = pd.DataFrame(index=idx)
    env["ccpi_yoy_pct"] = _monthly(m, "ccpi_yoy_pct", idx, "interp")
    env["awpr_pct"] = _monthly(m, "awpr_pct", idx, "interp")
    env["usd_lkr"] = _monthly(m, "usd_lkr_avg", idx, "interp")
    env["private_credit_growth_pct"] = _monthly(m, "private_credit_growth_yoy_pct", idx, "interp")
    env["exports_usd_mn"] = _monthly(m, "exports_usd_mn", idx, "interp")
    env["remittances_usd_mn"] = _monthly(m, "workers_remittances_usd_mn", idx, "interp")

    q = r["macro_quarterly"].copy()
    q["p"] = pd.PeriodIndex(q.period.str.replace("-", ""), freq="Q")
    for col in ["gdp_growth_total", "gdp_growth_agriculture", "gdp_growth_industry", "gdp_growth_services",
                "unemployment_rate"]:
        s = q.set_index("p")[col].astype(float)
        env[col] = s.reindex(idx.asfreq("Q")).to_numpy()
        env[col] = env[col].interpolate(limit_area="inside").ffill().bfill()

    t = r["tourism_monthly"]
    env["tourist_arrivals"] = _monthly(t, "tourist_arrivals", idx, "interp")

    f = r["fuel_prices"]
    env["diesel_rs_l"] = _step_series(f.date, f.auto_diesel_rs_per_litre, idx, f.auto_diesel_rs_per_litre.iloc[0])
    env["petrol92_rs_l"] = _step_series(f.date, f.petrol92_rs_per_litre, idx, f.petrol92_rs_per_litre.iloc[0])

    p = r["policy_and_prices_changes"]
    el = p[(p["item"] == "electricity_tariff") & p.new_value.notna()].sort_values("date")
    level, dates, values = 100.0, [], []
    for d, pct in zip(el.date, el.new_value):
        level *= 1 + pct / 100
        dates.append(d); values.append(level)
    env["electricity_tariff_index"] = _step_series(dates, values, idx, 100.0)

    env["power_cut_hours"] = [POWER_CUT_HOURS.get(str(x), 0.0) for x in idx]

    # Burn-in months before ENV_START take the 2015 average of every real series.
    burn = idx < pd.Period(C.ENV_START, "M")
    first_year = (idx >= pd.Period(C.ENV_START, "M")) & (idx <= pd.Period("2015-12", "M"))
    for col in env.columns:
        if col != "power_cut_hours":
            env.loc[burn, col] = env.loc[first_year, col].mean()

    # Price level from year-on-year inflation, anchored at 1.0 in Jan 2015.
    price = np.ones(len(idx))
    yoy = env["ccpi_yoy_pct"].to_numpy() / 100
    for i in range(12, len(idx)):
        price[i] = price[i - 12] * (1 + yoy[i])
    j0 = list(idx).index(pd.Period(C.ENV_START, "M"))
    env["price_level"] = price / price[j0]

    # Derived drivers (12-month log changes; tourism relative to the 2017-2018 same-month norm).
    lg = np.log
    env["fx_12m"] = lg(env.usd_lkr / env.usd_lkr.shift(12)).fillna(0)
    env["fuel_12m"] = lg(env.diesel_rs_l / env.diesel_rs_l.shift(12)).fillna(0)
    env["elec_12m"] = lg(env.electricity_tariff_index / env.electricity_tariff_index.shift(12)).fillna(0)
    env["exports_12m"] = lg(env.exports_usd_mn.rolling(3, min_periods=1).mean()
                            / env.exports_usd_mn.rolling(3, min_periods=1).mean().shift(12)).fillna(0)
    norm = env.tourist_arrivals[(idx.year >= 2017) & (idx.year <= 2018)]
    norm = norm.groupby(norm.index.month).mean()
    env["tourism_gap"] = np.clip(lg(env.tourist_arrivals.clip(lower=1000) / idx.month.map(norm).to_numpy()), -3, 0.5)
    return env


def channel_shocks(r, env, idx):
    """National channel shocks (log revenue or cost effects) per month; district channels separate."""
    ev = r["events_timeline"]
    caps = {e: RECOVERY_CAP.get(c, 99) for e, (c, _) in EVENT_CHANNEL.items()}
    inten = event_intensity(ev, idx, caps, MOBILITY_MONTHS)
    sev = ev.set_index("event_id").severity_0_to_1
    sh = pd.DataFrame(index=idx)

    def from_events(channel):
        ids = [e for e, (c, _) in EVENT_CHANNEL.items() if c == channel and e in inten]
        if not ids:
            return np.zeros(len(idx))
        positive = ev.set_index("event_id").channels.str.contains("_positive")
        signed = [(-1 if positive[e] else 1) * sev[e] * EVENT_CHANNEL[e][1] for e in ids]
        return (inten[ids] * signed).sum(axis=1).clip(-1, 1.2).to_numpy()

    real_dep = env.fx_12m - 0.6 * np.log1p(env.ccpi_yoy_pct / 100)
    sh["tourism"] = (0.55 * env.tourism_gap).clip(lower=-1.2)   # domestic tourism keeps some revenue
    sh["export_demand"] = 0.6 * env.exports_12m.clip(-0.5, 0.4) - 0.35 * from_events("export_demand")
    sh["import_cost"] = (0.45 * real_dep.clip(-0.1, 0.6) + 0.15 * from_events("import_shortage")).to_numpy()
    sh["import_shortage"] = -0.25 * from_events("import_shortage")
    sh["fx_export_gain"] = 0.35 * real_dep.clip(0, 0.6)
    sh["fuel_cost"] = 0.25 * env.fuel_12m.clip(-0.3, 1.3)
    sh["fuel_shortage"] = -0.45 * from_events("fuel_shortage")
    sh["electricity_cost"] = 0.12 * env.elec_12m.clip(-0.5, 1.0)
    sh["power_cuts"] = -0.03 * env.power_cut_hours
    sh["mobility"] = -0.75 * from_events("mobility")
    sh["real_income"] = ((-0.5 * (env.ccpi_yoy_pct.clip(lower=8) - 8) / 100).clip(lower=-0.25)
                         + 0.6 * (env.gdp_growth_services - 3.5) / 100
                         - 0.15 * from_events("real_income"))
    sh["rate_demand"] = -1.2 * (env.awpr_pct - 11.0) / 100
    sh["construction"] = 0.5 * (env.gdp_growth_industry - 4) / 100 - 0.3 * from_events("construction")
    sh["fertiliser"] = -0.35 * from_events("fertiliser")
    sh["confidence"] = -0.12 * from_events("confidence")
    return sh, inten


def district_rain(r, idx):
    """Drought (6-month mean z below -0.6) and excess-rain (monthly z above 1.5) channels per district."""
    rain = r["rainfall_monthly"].copy()
    rain["p"] = pd.PeriodIndex(rain.period, freq="M")
    z = rain.pivot(index="p", columns="district", values="rain_z").reindex(idx)
    z = z.fillna(0.0)
    drought = -(z.rolling(6, min_periods=1).mean() + 0.6).clip(upper=0)   # positive when dry
    excess = (z - 1.5).clip(lower=0)
    return z, drought, excess


def disaster_hits(r, idx):
    """Per (month, district) probability that a business suffers physical damage from a disaster event."""
    ev = r["events_timeline"]
    dp = r["district_profiles"].set_index("district")
    flood_w = dp.flood_exposure.map(LEVEL).fillna(1.0) * 0.5 + dp.landslide_exposure.map(LEVEL).fillna(1.0) * 0.5
    hits = pd.DataFrame(0.0, index=idx, columns=list(C.DISTRICTS))
    for _, e in ev[ev.category == DISASTER_CATEGORY].iterrows():
        if "drought" in e["name"].lower() or "armyworm" in e["name"].lower():
            continue  # droughts act through the rainfall channel, not as physical damage
        p = pd.Timestamp(e.start_date).to_period("M")
        if p not in hits.index:
            continue
        ds = list(C.DISTRICTS) if str(e.districts_affected).strip().upper() == "ALL" else \
            [d.strip() for d in str(e.districts_affected).split(";") if d.strip() in C.DISTRICTS]
        for d in ds:
            hits.loc[p, d] = min(0.5, hits.loc[p, d] + 0.12 * e.severity_0_to_1 * flood_w.get(d, 1.0))
    return hits


def build(ref=REF):
    """Return the environment object used by the engine and the exported environment table."""
    r = load_reference(ref)
    idx = months()
    env = national_drivers(r, idx)
    sh, inten = channel_shocks(r, env, idx)
    z, drought, excess = district_rain(r, idx)
    hits = disaster_hits(r, idx)
    dp = r["district_profiles"].set_index("district")
    tour_w = dp.tourism_dependence.map(LEVEL).reindex(list(C.DISTRICTS)).fillna(1.0).to_numpy()

    S, D, T = len(C.SECTORS), len(C.DISTRICTS), len(idx)
    X = np.array([C.EXPOSURE[s] for s in C.SECTORS])            # S x channels
    ci = {c: i for i, c in enumerate(C.CHANNELS)}
    scale = C.CALIBRATION["macro_scale"]

    # Log revenue shock per (t, d, s).
    rev = np.zeros((T, D, S))
    for s in range(S):
        x = X[s]
        nat = (x[ci["tourism"]] * sh.tourism.to_numpy()[:, None] * tour_w[None, :]
               + (x[ci["export_demand"]] * sh.export_demand + x[ci["fx_export_gain"]] * sh.fx_export_gain
                  + x[ci["import_cost"]] * sh.import_shortage
                  + x[ci["fuel"]] * sh.fuel_shortage + x[ci["electricity"]] * sh.power_cuts
                  + x[ci["mobility"]] * sh.mobility + x[ci["real_income"]] * sh.real_income
                  + x[ci["rate_demand"]] * sh.rate_demand + x[ci["construction"]] * sh.construction
                  + x[ci["fertiliser"]] * sh.fertiliser + sh.confidence).to_numpy()[:, None])
        rain = -x[ci["rain_agri"]] * (0.22 * drought.to_numpy() + 0.08 * excess.to_numpy())
        rev[:, :, s] = scale * (nat + rain)

    # Cost multiplier per (t, s): imported inputs, fuel and electricity prices beyond general inflation.
    cost = np.ones((T, S))
    for s in range(S):
        x = X[s]
        cost[:, s] = 1 + scale * (x[ci["import_cost"]] * sh.import_cost + x[ci["fuel"]] * sh.fuel_cost
                                  + x[ci["electricity"]] * sh.electricity_cost).clip(-0.15, 0.30).to_numpy()

    season = np.array([np.array(C.SEASONALITY[s]) / np.mean(C.SEASONALITY[s]) for s in C.SECTORS])  # S x 12

    return dict(idx=idx, env=env, shocks=sh, intensity=inten, rain_z=z, drought=drought, excess=excess,
                disaster_hits=hits, rev_shock=rev, cost_mult=cost, season=season, ref=r)
