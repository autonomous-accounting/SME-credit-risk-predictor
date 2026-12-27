"""Generate the Study 2 dataset.

    python -m simulator.run [--businesses 36000] [--sample-fraction 0.2] [--oracle-reps 20] [--out data/raw/study2]

Outputs (all keyed by loan_id / customer_id / observation_period):
  sme_loan_snapshots.parquet / .csv  one row per sampled loan per quarter: features + 12-month outcomes
  loan_applications.parquet / .csv   one row per application (approved and declined) with 12-month outcome
  loans.parquet                      one row per loan: origination terms and how it ended
  loan_monthly_performance.parquet   one row per loan per month: balance, due, paid, DPD, status
  environment_monthly.csv            per month x district x sector: real drivers + simulated shock indices
  macro_national_monthly.csv         per month: the real national series used
  oracle_pd.csv                      ground-truth 12-month PD per snapshot (ceiling only; never a feature)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import applications, config as C, engine, environment, snapshots

STATUS = {0: "current", 1: "in_arrears", 2: "moratorium", 4: "default_90dpd", 5: "repaid", 6: "prepaid"}


def environment_table(E):
    idx = E["idx"]
    keep = idx >= pd.Period(C.ENV_START, "M")
    env = E["env"].loc[keep].copy()
    nat_cols = ["ccpi_yoy_pct", "awpr_pct", "usd_lkr", "diesel_rs_l", "petrol92_rs_l", "electricity_tariff_index",
                "power_cut_hours", "tourist_arrivals", "gdp_growth_total", "gdp_growth_agriculture",
                "gdp_growth_industry", "gdp_growth_services", "unemployment_rate", "private_credit_growth_pct",
                "exports_usd_mn", "remittances_usd_mn"]
    nat = env[nat_cols].round(3)
    nat.index = nat.index.astype(str); nat.index.name = "period"
    sh = E["shocks"].loc[keep].round(4); sh.index = sh.index.astype(str)
    sh.columns = [f"shock_{c}" for c in sh.columns]
    rain = E["rain_z"].loc[keep]; rain.index = rain.index.astype(str)
    dp = E["ref"]["district_profiles"].set_index("district")
    rows = []
    periods = list(nat.index)
    ti = np.flatnonzero(keep)
    for d_i, d in enumerate(C.DISTRICTS):
        for s_i, s in enumerate(C.SECTORS):
            rows.append(pd.DataFrame({
                "period": periods, "province": C.DISTRICTS[d][0], "district": d, "sme_sector": s,
                "sector_category": C.SECTOR_CATEGORY[s],
                "rainfall_z": rain[d].round(3).to_numpy(),
                "sector_district_revenue_shock": E["rev_shock"][ti, d_i, s_i].round(4),
                "sector_cost_multiplier": E["cost_mult"][ti, s_i].round(4),
                "disaster_damage_probability": E["disaster_hits"][d].loc[keep].round(4).to_numpy(),
                "district_tourism_dependence": dp.tourism_dependence.get(d), "district_flood_exposure": dp.flood_exposure.get(d),
                "district_drought_exposure": dp.drought_exposure.get(d),
                **{f"exposure_{c}": C.EXPOSURE[s][k] for k, c in enumerate(C.CHANNELS)},
            }))
    tab = pd.concat(rows, ignore_index=True)
    tab = tab.merge(nat.reset_index(), on="period").merge(sh.reset_index().rename(columns={"index": "period"}), on="period")
    return tab, nat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--businesses", type=int, default=C.N_BUSINESSES)
    ap.add_argument("--sample-fraction", type=float, default=0.2)
    ap.add_argument("--oracle-reps", type=int, default=20)
    ap.add_argument("--out", default="data/raw/study2")
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    E = environment.build()
    sim = engine.Simulator(E, n=a.businesses, seed=a.seed)
    sim.app_recorder = applications.ApplicationRecorder(seed=a.seed + 2)
    rec = snapshots.SnapshotRecorder(a.sample_fraction, a.oracle_reps, seed=a.seed + 1)
    sim.run(snapshot_hook=rec)
    print(f"simulated {a.businesses:,} businesses, {sim.next_loan:,} loans in {time.time() - t0:.0f}s", flush=True)

    snap = pd.concat(rec.rows, ignore_index=True)
    snap, panel = snapshots.attach_labels(snap, sim)
    oracle = rec.oracle(sim)
    print(f"oracle PD done ({a.oracle_reps} paths per row) at {time.time() - t0:.0f}s", flush=True)

    apps = sim.app_recorder.finalize(sim)
    apps.to_parquet(out / "loan_applications.parquet", index=False)
    apps.to_csv(out / "loan_applications.csv", index=False)

    snap.insert(0, "snapshot_id", [f"S{i:07d}" for i in range(len(snap))])
    pd.DataFrame({"snapshot_id": snap.snapshot_id, "oracle_pd_12m": oracle.round(4)}).to_csv(out / "oracle_pd.csv", index=False)
    snap = snap.drop(columns=["_t", "_loan"])
    snap.to_parquet(out / "sme_loan_snapshots.parquet", index=False)
    snap.to_csv(out / "sme_loan_snapshots.csv", index=False)

    loans = pd.DataFrame(sim.loans)
    loans["customer_id"] = [f"C{x:06d}" for x in loans.customer]
    loans["loan_id"] = [f"L{x:07d}" for x in loans.loan_id]
    for c in ["start_month", "end_month"]:
        loans[c] = [str(pd.Period(ordinal=int(x), freq="M")) if pd.notna(x) else None for x in loans[c]]
    loans["rate_type"] = loans.rate_kind.map(snapshots.RATE_KIND)
    loans["end_reason"] = loans.end_reason.fillna("active_at_end")
    loans["province"] = [C.DISTRICTS[list(C.DISTRICTS)[sim.pop.district[c]]][0] for c in loans.customer]
    loans["district"] = [list(C.DISTRICTS)[sim.pop.district[c]] for c in loans.customer]
    loans["sme_sector"] = [C.SECTORS[sim.pop.sector[c]] for c in loans.customer]
    loans = loans.drop(columns=["customer", "rate_kind"])
    loans.to_parquet(out / "loans.parquet", index=False)

    panel["loan_id"] = [f"L{int(x):07d}" for x in panel.loan]
    panel["period"] = pd.PeriodIndex.from_ordinals(panel.month.astype(int), freq="M").astype(str)
    panel["status"] = panel.status.astype(int).map(STATUS)
    panel = panel[["loan_id", "period", "outstanding", "inst", "due", "paid", "dpd", "status", "rate"]].rename(columns={
        "outstanding": "outstanding_lkr_mn", "inst": "instalment_lkr_mn", "due": "amount_due_lkr_mn",
        "paid": "amount_paid_lkr_mn", "dpd": "days_past_due", "rate": "interest_rate_pct"})
    for c in ["outstanding_lkr_mn", "instalment_lkr_mn", "amount_due_lkr_mn", "amount_paid_lkr_mn"]:
        panel[c] = panel[c].astype("float32").round(4)
    panel["days_past_due"] = panel.days_past_due.astype("int16")
    panel["interest_rate_pct"] = panel.interest_rate_pct.astype("float32").round(2)
    panel.to_parquet(out / "loan_monthly_performance.parquet", index=False)

    tab, nat = environment_table(E)
    tab.to_csv(out / "environment_monthly.csv", index=False)
    nat.to_csv(out / "macro_national_monthly.csv")

    y = snap.default_90dpd_12m
    print(f"snapshots {len(snap):,} rows, {snap.customer_id.nunique():,} customers, 90+ DPD rate {y.mean():.3%}, "
          f"30+ DPD rate {snap.default_30dpd_12m.mean():.3%}; applications {len(apps):,} "
          f"({(apps.decision == 'approved').mean():.1%} approved); loans {len(loans):,}; panel {len(panel):,} rows; "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
