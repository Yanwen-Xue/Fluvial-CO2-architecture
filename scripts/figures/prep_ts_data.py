# -*- coding: utf-8 -*-
"""Prepare aligned 2000 m well time-series datasets for Fig. 4 (FR BHP) and Fig. 6 (FP rate & mass).

Reads ONLY from:
    <FLUVIAL_CO2_PROD_ROOT>
    data/baseline/master_240.csv
Writes ONLY to:
    data/figure_data/
"""
from __future__ import annotations

import os

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROD = ROOT.parent / "connectivity_study/03_production_2000m_v1/prod_2000m_v1_20261223"
if not PROD.is_dir():
    PROD = Path(os.environ.get("FLUVIAL_CO2_PROD_ROOT", "./raw_simulations"))

RES = ROOT / "analysis/results"
OUT = ROOT / "draw_figures/figure_data"
OUT.mkdir(parents=True, exist_ok=True)

FR_30D_GRID = np.unique(np.concatenate([
    np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]),
    np.linspace(6.0, 30.0, 25),
]))
INJ_20Y_DAYS = np.unique(np.concatenate([
    np.array([0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 90.0, 180.0, 270.0, 365.25]),
    np.linspace(365.25, 7305.0, 77),
]))


POST_EARLY_OFFSETS = np.array([
    0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 15.0, 30.0, 90.0, 180.0,
    365.25, 730.5, 1095.75, 1826.25,
])


def extract_one(args: tuple[str, str, str]) -> dict:
    name, mode, sr3_str = args
    with h5py.File(sr3_str, "r") as hf:
        mt = hf["General/MasterTimeTable"]
        dmap = {int(i): float(d) for i, d in zip(mt["Index"][:], mt["Offset in days"][:])}
        wv = [v.decode() for v in hf["TimeSeries/WELLS/Variables"][:]]
        wd = np.array([dmap[int(t)] for t in hf["TimeSeries/WELLS/Timesteps"][:]], dtype=np.float64)
        wdata = np.asarray(hf["TimeSeries/WELLS/Data"][:], dtype=np.float64)
        bhp = wdata[:, wv.index("BHP"), 0] / 1000.0
        q = wdata[:, wv.index("GASRATSC"), 0] / 1000.0
        m_kt = wdata[:, wv.index("GASCMASSC(1)"), 0] / 1e6

        active = (wd > 0.0) & (wd <= 7305.0 + 1e-6) & (q > 0.0)
        at, abhp, aq, am = wd[active], bhp[active], q[active], m_kt[active]

        res = dict(name=name, mode=mode)
        if mode == "fr":
            post = (wd > 7305.0 + 1e-6) & (q <= 1e-9)
            res["bhp_30d"] = np.interp(FR_30D_GRID, at, abhp)
            res["bhp_20y"] = np.interp(INJ_20Y_DAYS, at, abhp)
            res["pt"] = wd[post]
            res["pbhp"] = bhp[post]
        else:
            res["q_20y"] = np.interp(INJ_20Y_DAYS, at, aq)
            res["m_20y"] = np.interp(INJ_20Y_DAYS, at, am)
    return res


def main() -> None:
    t0 = time.time()
    df = pd.read_csv(RES / "master_240.csv")
    tasks = [(r["name"], r["mode"], str(PROD / "runs" / r["name"] / f"{r['name']}.sr3")) for _, r in df.iterrows()]

    fr_rows, fp_rows = {}, {}
    for t in tasks:
        r = extract_one(t)
        if r["mode"] == "fr":
            fr_rows[r["name"]] = r
        else:
            fp_rows[r["name"]] = (r["q_20y"], r["m_20y"])

    fr_df = df[df["mode"] == "fr"].sort_values(["target_ntg", "label", "seed"]).reset_index(drop=True)
    fp_df = df[df["mode"] == "fp"].sort_values(["target_ntg", "label", "seed"]).reset_index(drop=True)

    # Use native final SR3 timestamp (no hardcoded 43830 d endpoint extrapolation)
    t_post_end = min(float(fr_rows[n]["pt"][-1]) for n in fr_df["name"])
    post_days = np.unique(np.concatenate([
        7305.0 + POST_EARLY_OFFSETS,
        np.linspace(7305.0 + 1826.25, t_post_end, 96),
    ]))
    bhp_post = np.stack([
        np.interp(post_days, fr_rows[n]["pt"], fr_rows[n]["pbhp"]) for n in fr_df["name"]
    ])

    np.savez_compressed(
        OUT / "fr_bhp_120_ts.npz",
        names=fr_df["name"].values,
        ntgs=fr_df["target_ntg"].values,
        labels=fr_df["label"].values,
        seeds=fr_df["seed"].values,
        days_30d=FR_30D_GRID,
        days_20y=INJ_20Y_DAYS,
        days_post=post_days,
        bhp_30d=np.stack([fr_rows[n]["bhp_30d"] for n in fr_df["name"]]),
        bhp_20y=np.stack([fr_rows[n]["bhp_20y"] for n in fr_df["name"]]),
        bhp_post=bhp_post,
    )
    np.savez_compressed(
        OUT / "fp_rate_mass_120_ts.npz",
        names=fp_df["name"].values,
        ntgs=fp_df["target_ntg"].values,
        labels=fp_df["label"].values,
        seeds=fp_df["seed"].values,
        days_20y=INJ_20Y_DAYS,
        q_20y=np.stack([fp_rows[n][0] for n in fp_df["name"]]),
        m_20y=np.stack([fp_rows[n][1] for n in fp_df["name"]]),
    )
    print(f"Prepared well time-series datasets in {time.time() - t0:.1f}s "
          f"(native post-shut-in end: {t_post_end:.2f} d).")


if __name__ == "__main__":
    main()
