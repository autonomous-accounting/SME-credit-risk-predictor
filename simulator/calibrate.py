"""Calibrate the global simulator knobs to the shape of Sri Lanka's banking-sector bad-loan path.

Target: annual SME default incidence (loans reaching 90+ DPD during the year / loans active in the year).
No published series measures this directly. The targets below follow the CBSL gross NPL ratio
(2016-2021, pre-2022 definition) and Stage 3 ratio (2022-2025) from reference/banking_asset_quality.csv,
converted from a stock ratio to an annual flow and scaled up for SMEs (the SME Stage 3 ratio, 21.9% in
2024-Q2, was about 1.7x the banking-sector ratio). 2020-2021 are held down by moratoria in both the real
data and the simulator. Only four global knobs are searched; no year-specific adjustment is used.
"""
import itertools
import sys

import numpy as np
import pandas as pd

from . import config as C, engine, environment

TARGET = {2016: 3.0, 2017: 3.0, 2018: 3.6, 2019: 4.6, 2020: 3.6, 2021: 4.6, 2022: 9.0, 2023: 10.0,
          2024: 6.5, 2025: 4.5}


def annual_default_rate(sim):
    panel = pd.DataFrame(np.vstack(sim.panel)[:, [0, 1, 7]], columns=["loan", "month", "status"])
    panel["year"] = pd.PeriodIndex.from_ordinals(panel.month.astype(int), freq="M").year
    active = panel.groupby("year").loan.nunique()
    dflt = panel[panel.status == 4].groupby("year").loan.nunique()
    return (100 * dflt / active).reindex(list(TARGET)).fillna(0)


def loss(rate):
    t = pd.Series(TARGET)
    return float(np.mean((np.log(rate.clip(lower=0.1)) - np.log(t)) ** 2))


def run(cal, n=8000, seed=C.SEED):
    old = dict(C.CALIBRATION)
    C.CALIBRATION.update(cal)
    try:
        env = environment.build()
        sim = engine.Simulator(env, n=n, seed=seed, cal=cal).run()
    finally:
        C.CALIBRATION.clear(); C.CALIBRATION.update(old)
    return annual_default_rate(sim)


def search(grid, n=8000, seeds=(C.SEED, C.SEED + 1)):
    rows = []
    keys = list(grid)
    for vals in itertools.product(*grid.values()):
        cal = dict(zip(keys, vals))
        rate = sum(run(cal, n, s) for s in seeds) / len(seeds)
        rows.append({**cal, "loss": loss(rate), **{y: round(v, 2) for y, v in rate.items()}})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows).sort_values("loss")


if __name__ == "__main__":
    grid = {"buffer_months_median": [2.5, 4.0], "drawings_share": [0.45, 0.6],
            "macro_scale": [0.6, 0.75, 0.9], "idio_vol": [0.07, 0.10]}
    res = search(grid, n=int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
    pd.set_option("display.width", 250)
    print(res.head(10).to_string(index=False))
