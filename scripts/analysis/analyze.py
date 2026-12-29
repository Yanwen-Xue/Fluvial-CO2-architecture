# -*- coding: utf-8 -*-
"""Unified reproducible formal analysis for the 2000 m FLUMY-GEM baseline manuscript.

Reads ONLY authoritative production files under:
    F:/paper2/connectivity_study/03_production_2000m_v1/prod_2000m_v1_20261223
Never writes to the production directory, never launches GEM/FLUMY, and has
ZERO dependencies on Desktop, legacy 3000 m archives, or temporary caches.

Outputs (all inside F:/paper2/manuscript_new/):
    analysis/results/source_manifest.csv
    analysis/results/models_relocated.csv
    analysis/results/static_120.csv
    analysis/results/master_240.csv
    analysis/results/group_results_30.csv
    analysis/results/contrasts_ribbon_minus_sheet.csv
    analysis/results/paired_k39.csv
    analysis/results/paired_k39_by_arch.csv
    analysis/results/robustness_checks.csv
    analysis/results/layer_gas_y20_240.csv
    analysis/results/fig1_selected_models.csv
    analysis/results/fig7_case_selection.csv
    analysis/results/anchor_verification.json
    draw_figures/figure_data/plot_240.csv
    draw_figures/figure_data/fig3_fr_bhp30_ts.csv
    draw_figures/figure_data/fig5_fp_rate_ts.csv
    draw_figures/figure_data/fig7_layer_profiles.csv
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import binary_propagation, generate_binary_structure, label

ROOT = Path(__file__).resolve().parents[2]
PROD = ROOT.parent / "connectivity_study/03_production_2000m_v1/prod_2000m_v1_20261223"
if not PROD.is_dir():
    PROD = Path(r"F:\paper2\connectivity_study\03_production_2000m_v1\prod_2000m_v1_20261223")

OUT = ROOT / "analysis/results"
FDATA = ROOT / "draw_figures/figure_data"
OUT.mkdir(parents=True, exist_ok=True)
FDATA.mkdir(parents=True, exist_ok=True)

# Grid & physical constants (matching prod_config_v1.py)
NCORE = 150
CORE_DX = 10.0
CORE_NZ = 45
NBUF = 6
NF = 162
NZ = 50
CORE_I0, CORE_I1 = 6, 156
CORE_K0, CORE_K1 = 2, 47
CORE_WI, CORE_WJ = 75, 75
PERF_K0, PERF_K1 = 15, 30  # 0-based core k=15..29 (CMG K=18..32)
INJ_DAYS = 7305.0
SG_THRESH = 0.05

SAND_CODES = (1, 2, 3, 5)
LEVEE_CODES = (7,)
CREVASSE_CODES = (4, 6)
FINE_LOWK_CODES = (4, 6, 8, 9)
ALL_VALID_CODES = frozenset(SAND_CODES + LEVEE_CODES + FINE_LOWK_CODES)

ARCH_ORDER = ["Ribbon", "Standard", "Sheet"]
NTG_ORDER = [0.12, 0.24, 0.31, 0.40, 0.50]

# Common physical time grids for aligned group median/IQR curves
FR_TS_DAYS = np.unique(np.concatenate([
    np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]),
    np.linspace(6.0, 30.0, 25),
]))
FP_TS_DAYS = np.unique(np.concatenate([
    np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]),
    np.array([45.0, 60.0, 90.0, 120.0, 180.0, 270.0, 365.25]),
    np.linspace(365.25, 7305.0, 77),
]))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mean_run_length_1d(arr: np.ndarray, axis: int) -> float:
    """Mean continuous run length of True values along the specified axis (in cells)."""
    a = np.moveaxis(arr.astype(np.int8), axis, -1)
    pad = np.zeros(a.shape[:-1] + (1,), dtype=np.int8)
    d = np.diff(np.concatenate([pad, a, pad], axis=-1), axis=-1)
    starts = np.where(d == 1)
    ends = np.where(d == -1)
    if len(starts[-1]) == 0:
        return 0.0
    lengths = ends[-1] - starts[-1]
    return float(lengths.mean())


def compute_static_one(rec: dict) -> dict:
    """Recompute all static metrics directly from a verified NPZ model."""
    p = Path(rec["final_path"])
    with np.load(p) as d:
        fac = d["fac"]
        kh = d["kh"].astype(np.float64)
        poro = d["poro"].astype(np.float64)
    assert fac.shape == (NCORE, NCORE, CORE_NZ), f"Bad shape {fac.shape} in {p}"
    uniq = set(int(x) for x in np.unique(fac))
    assert uniq.issubset(ALL_VALID_CODES), f"Invalid facies codes {uniq - ALL_VALID_CODES}"

    sand = np.isin(fac, SAND_CODES)
    levee = np.isin(fac, LEVEE_CODES)
    fine = np.isin(fac, FINE_LOWK_CODES)
    crev = np.isin(fac, CREVASSE_CODES)

    actual_ntg = float(sand.mean())
    assert abs(actual_ntg - float(rec["target_ntg"])) <= 0.0061, f"NTG mismatch {actual_ntg} vs {rec['target_ntg']}"

    # L_h: average of mean continuous sand run lengths along I and J axes (m)
    lh_i = mean_run_length_1d(sand, axis=0) * CORE_DX
    lh_j = mean_run_length_1d(sand, axis=1) * CORE_DX
    lh_m = 0.5 * (lh_i + lh_j)
    tz_m = mean_run_length_1d(sand, axis=2) * 1.0

    # C_geo: largest 6-connected sand cluster / total sand cells
    struct6 = generate_binary_structure(3, 1)
    lbl, ncomp = label(sand, structure=struct6)
    n_sand = int(sand.sum())
    if ncomp > 0 and n_sand > 0:
        counts = np.bincount(lbl.ravel())[1:]
        c_geo = float(counts.max() / n_sand)
    else:
        c_geo = 0.0

    # Near-well cylinders across perforated interval k=15..29
    ii, jj = np.indices((NCORE, NCORE))
    dist_m = np.hypot((ii - CORE_WI) * CORE_DX, (jj - CORE_WJ) * CORE_DX)
    fnw_30 = float(sand[dist_m <= 30.0 + 1e-9, PERF_K0:PERF_K1].mean())
    fnw_60 = float(sand[dist_m <= 60.0 + 1e-9, PERF_K0:PERF_K1].mean())
    fnw_90 = float(sand[dist_m <= 90.0 + 1e-9, PERF_K0:PERF_K1].mean())

    # Well column k=15..29
    perf_sand_m = int(sand[CORE_WI, CORE_WJ, PERF_K0:PERF_K1].sum())
    perf_levee_m = int(levee[CORE_WI, CORE_WJ, PERF_K0:PERF_K1].sum())
    perf_fine_m = int(fine[CORE_WI, CORE_WJ, PERF_K0:PERF_K1].sum())
    perf_kh_sum = float(kh[CORE_WI, CORE_WJ, PERF_K0:PERF_K1].sum())

    # Continuous face-adjacent channel-sand path from perforated well cells to k=44
    # restricted to horizontal + upward steps only
    front = np.zeros((NCORE, NCORE), dtype=bool)
    for z in range(PERF_K0, CORE_NZ):
        front &= sand[:, :, z]
        if z < PERF_K1:
            front[CORE_WI, CORE_WJ] = bool(sand[CORE_WI, CORE_WJ, z])
        front = binary_propagation(front, mask=sand[:, :, z])
    up44_path = int(front.any())

    top_k44_sand_pct = float(100.0 * sand[:, :, CORE_NZ - 1].mean())
    crevasse_pct = float(100.0 * crev.mean())

    return dict(
        tag=rec["tag"],
        target_ntg=float(rec["target_ntg"]),
        arch=rec["arch"],
        label=rec["label"],
        isbx=int(rec["isbx"]),
        seed=int(rec["seed"]),
        win_z0=float(rec["win_z0"]),
        win_ztop=float(rec["win_ztop"]),
        actual_ntg=actual_ntg,
        lh_m=lh_m,
        tz_m=tz_m,
        c_geo=c_geo,
        perf_sand_m=perf_sand_m,
        perf_levee_m=perf_levee_m,
        perf_fine_m=perf_fine_m,
        perf_kh_sum_mDm=perf_kh_sum,
        fnw_30=fnw_30,
        fnw_60=fnw_60,
        fnw_90=fnw_90,
        up44_path=up44_path,
        top_k44_sand_pct=top_k44_sand_pct,
        crevasse_pct=crevasse_pct,
        phi_sand_mean=float(poro[sand].mean()) if n_sand else np.nan,
    )


def extract_sr3_one(args: tuple[str, str, str, float, str, int]) -> dict:
    """Extract verified dynamic metrics, exact last-active BHP, aligned curves, and layer gas from SR3."""
    name, mode, sr3_str, target_ntg, label_name, seed = args
    sr3 = Path(sr3_str)
    shape = (NF, NF, NZ)
    with h5py.File(sr3, "r") as hf:
        # Verify Component 1 == CO2 and Mass unit == kg
        comps = [c[0].decode().strip() for c in hf["General/ComponentTable"][:]]
        assert comps[0].upper() == "CO2"
        units = {
            r["Dimensionality"].decode().strip(): r["Output Unit"].decode().strip()
            for r in hf["General/UnitsTable"][:]
        }
        assert units.get("Mass", "").lower() == "kg"

        mt = hf["General/MasterTimeTable"]
        dmap = {int(i): float(d) for i, d in zip(mt["Index"][:], mt["Offset in days"][:])}

        # Wellbore time series
        wv = [v.decode() for v in hf["TimeSeries/WELLS/Variables"][:]]
        wdays = np.array([dmap[int(t)] for t in hf["TimeSeries/WELLS/Timesteps"][:]], dtype=np.float64)
        wdata = np.asarray(hf["TimeSeries/WELLS/Data"][:], dtype=np.float64)
        bhp_kpa = wdata[:, wv.index("BHP"), 0]
        grat_sm3d = wdata[:, wv.index("GASRATSC"), 0]
        gmass_kt = wdata[:, wv.index("GASCMASSC(1)"), 0] / 1e6

        # Last active injection step before shut-in (0 < t <= 7305 d, rate > 0)
        active = (wdays > 0.0) & (wdays <= INJ_DAYS + 1e-6) & (grat_sm3d > 0.0)
        assert active.any(), f"No active injection steps in {name}"
        bhp_last_active_kpa = float(bhp_kpa[active][-1])
        t_last_active_day = float(wdays[active][-1])
        bhp_interp_y20_kpa = float(np.interp(INJ_DAYS, wdays, bhp_kpa))

        # Year-1 cumulative mass (kt) and BHP
        m_y1_kt = float(np.interp(365.25, wdays, gmass_kt))
        bhp_y1_MPa = float(np.interp(365.25, wdays, bhp_kpa) / 1000.0)

        # Aligned curves for Fig 3 (FR 0.12 & 0.40 first 30 days) and Fig 5 (FP 0.12 & 0.40 0-20 yr)
        # Strictly interpolate ONLY within active injection timestamps (no smoothing across shut-in!)
        act_t = wdays[active]
        act_bhp = bhp_kpa[active] / 1000.0
        act_q = grat_sm3d[active] / 1000.0  # 10^3 sm3/d

        fr_ts = None
        if mode == "fr" and target_ntg in (0.12, 0.40):
            # Step-aligned interpolation on physical time grid within [act_t[0], 30.0]
            fr_ts = np.interp(FR_TS_DAYS, act_t, act_bhp)

        fp_ts = None
        if mode == "fp" and target_ntg in (0.12, 0.40):
            fp_ts = np.interp(FP_TS_DAYS, act_t, act_q)

        # Year-20 & Year-120 highest occupied core layer (SG >= 0.05)
        sp = hf["SpatialProperties"]
        sp_keys = sorted([k for k in sp.keys() if k.isdigit()], key=int)
        sp_days = np.array([dmap[int(k)] for k in sp_keys], dtype=np.float64)
        idx_y20 = int(np.argmin(np.abs(sp_days - INJ_DAYS)))
        assert abs(sp_days[idx_y20] - INJ_DAYS) < 1.0, f"y20 day mismatch {sp_days[idx_y20]}"

        def top_occ(sk: str):
            sg = np.asarray(sp[sk]["SG"][:], dtype=np.float64).reshape(shape, order="F")
            sg_c = sg[CORE_I0:CORE_I1, CORE_I0:CORE_I1, CORE_K0:CORE_K1]
            occ_k = np.where(np.any(sg_c >= SG_THRESH, axis=(0, 1)))[0]
            if len(occ_k) == 0:
                return np.nan, np.nan
            km = int(occ_k.max())
            return float(km), float(max(0, km - 29))

        kmax_y20, climb_y20_m = top_occ(sp_keys[idx_y20])
        kmax_y120, climb_y120_m = top_occ(sp_keys[-1])

        # Per-layer cumulative gas volume at day 7305 (standard m^3), parsed via Origins
        lg = hf["TimeSeries/LAYERS"]
        lv = [v.decode() for v in lg["Variables"][:]]
        lt = np.array([dmap[int(i)] for i in lg["Timesteps"][:]], dtype=np.float64)
        lvals = np.asarray(lg["Data"][:, lv.index("GASVOLSC"), :], dtype=np.float64)
        k_orig = np.array([int(k.decode().split(",")[-1][:-1]) for k in lg["Origins"][:]], dtype=int)
        assert sorted(k_orig.tolist()) == list(range(18, 33)), f"Unexpected layer origins {k_orig}"

        # Well cumulative gas volume at day 7305
        w_gvol = wdata[:, wv.index("GASVOLSC"), 0]
        w_vol_y20 = float(np.interp(INJ_DAYS, wdays, w_gvol))
        l_vol_y20 = np.array([float(np.interp(INJ_DAYS, lt, lvals[:, j])) for j in range(lvals.shape[1])])
        # Sort by K=18..32
        order_k = np.argsort(k_orig)
        k_sorted = k_orig[order_k]
        l_sorted = l_vol_y20[order_k]
        rel_err = abs(float(l_sorted.sum()) - w_vol_y20) / w_vol_y20 if w_vol_y20 > 0 else np.nan
        upper5_pct = 100.0 * float(l_sorted[k_sorted >= 28].sum()) / w_vol_y20 if w_vol_y20 > 0 else np.nan

    res = dict(
        name=name,
        bhp_y20_last_active_kPa=bhp_last_active_kpa,
        bhp_y20_last_active_day=t_last_active_day,
        bhp_y20_interp_diff_kPa=abs(bhp_last_active_kpa - bhp_interp_y20_kpa),
        bhp_y1_MPa=bhp_y1_MPa,
        m_y1_kt=m_y1_kt,
        kmax_y20=kmax_y20,
        climb_y20_m=climb_y20_m,
        kmax_y120=kmax_y120,
        climb_y120_m=climb_y120_m,
        well_vol_y20_sm3=w_vol_y20,
        layer_rel_err=rel_err,
        layer_min_sm3=float(l_sorted.min()),
        upper5_pct=upper5_pct,
        fr_ts=fr_ts,
        fp_ts=fp_ts,
    )
    for k_val, v_val in zip(k_sorted, l_sorted):
        res[f"K{int(k_val)}_sm3"] = float(v_val)
    return res


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion k/n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def holm_adjust(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (preserving NaN)."""
    p_arr = np.asarray(pvals, dtype=float)
    valid = np.where(np.isfinite(p_arr))[0]
    m = len(valid)
    adj = np.full_like(p_arr, np.nan)
    if m == 0:
        return adj.tolist()
    order = valid[np.argsort(p_arr[valid])]
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_arr[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def block_bootstrap_diff_median(
    df_sub: pd.DataFrame, col: str, seeds: list[int], rng: np.random.Generator, B: int = 10000
) -> tuple[float, float, float]:
    """Seed-block bootstrap for Ribbon_median - Sheet_median (group median minus group median)."""
    r_map = df_sub[df_sub["label"] == "Ribbon"].set_index("seed")[col].to_dict()
    g_map = df_sub[df_sub["label"] == "Sheet"].set_index("seed")[col].to_dict()
    r_vals = np.array([r_map[s] for s in seeds], dtype=float)
    g_vals = np.array([g_map[s] for s in seeds], dtype=float)
    obs = float(np.nanmedian(r_vals) - np.nanmedian(g_vals))
    idx = rng.integers(0, len(seeds), size=(B, len(seeds)))
    r_boot = np.nanmedian(r_vals[idx], axis=1)
    g_boot = np.nanmedian(g_vals[idx], axis=1)
    diffs = r_boot - g_boot
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return obs, float(lo), float(hi)


def main() -> None:
    t0 = time.time()
    print(f"=== Formal Analysis Start ({PROD}) ===", flush=True)

    # 1. Freeze & verify source manifest
    t_dir = PROD / "tables"
    f_man = t_dir / "final_120_models_manifest.csv"
    f_aud = t_dir / "prod_240_verified_audit.csv"
    f_mas = t_dir / "prod_240_master_analysis.csv"

    m = pd.read_csv(f_man)
    m["original_source_path"] = m["source_path"]
    m["final_path"] = [str(PROD / "models_final_120" / Path(f).name) for f in m["final_path"]]
    assert len(m) == 120 and m["tag"].nunique() == 120

    # Verify SHA-256 of all 120 NPZ files
    npz_hashes = []
    for rec in m.itertuples():
        h = sha256_file(Path(rec.final_path))
        assert h == rec.sha256, f"SHA-256 mismatch for {rec.tag}: {h} != {rec.sha256}"
        npz_hashes.append(h)
    agg_npz_hash = hashlib.sha256("".join(sorted(npz_hashes)).encode()).hexdigest()
    m["source_path"] = m["final_path"]
    m.to_csv(OUT / "models_relocated.csv", index=False)

    d_aud = pd.read_csv(f_aud)
    assert len(d_aud) == 240 and d_aud["name"].nunique() == 240
    assert d_aud["status"].eq("OK").all() and d_aud["norm_term"].all()
    assert d_aud["final_yr"].min() > 119.99
    d_aud["tag"] = d_aud["name"].str[3:]
    assert set(d_aud["tag"]) == set(m["tag"])
    assert d_aud.groupby("tag")["mode"].nunique().eq(2).all()
    assert d_aud.groupby(["mode", "target_ntg", "label"])["seed"].nunique().eq(8).all()
    assert d_aud["t_core_k44_yr"].fillna(-1).eq(d_aud["t_shrink100m_k44_yr"].fillna(-1)).all()
    assert (d_aud["n_overshoot_steps"] == 0).all()
    assert (d_aud["n_ambig_ctrl_steps"] == 0).all()
    assert (d_aud["mbe_pct"].abs() < 0.01).all()
    assert (~d_aud["buf_before_core"]).all()

    # Check repaired case fp_good_t40_s2101
    rep = d_aud[d_aud["name"] == "fp_good_t40_s2101"].iloc[0]
    assert rep["status"] == "OK" and bool(rep["review_pass"]) and rep["fails"] == 0

    manifest_rows = [
        dict(
            artifact="final_120_models_manifest.csv",
            rel_path="connectivity_study/03_production_2000m_v1/prod_2000m_v1_20261223/tables/final_120_models_manifest.csv",
            version="prod_2000m_v1_20261223",
            sha256=sha256_file(f_man),
            n_rows=len(m),
            producer_script="analysis/code/analyze.py",
        ),
        dict(
            artifact="models_final_120/*.npz (120 verified models)",
            rel_path="connectivity_study/03_production_2000m_v1/prod_2000m_v1_20261223/models_final_120/",
            version="prod_2000m_v1_20261223",
            sha256=agg_npz_hash,
            n_rows=120,
            producer_script="analysis/code/analyze.py",
        ),
        dict(
            artifact="prod_240_verified_audit.csv",
            rel_path="connectivity_study/03_production_2000m_v1/prod_2000m_v1_20261223/tables/prod_240_verified_audit.csv",
            version="prod_2000m_v1_20261223",
            sha256=sha256_file(f_aud),
            n_rows=len(d_aud),
            producer_script="analysis/code/analyze.py",
        ),
        dict(
            artifact="prod_240_master_analysis.csv (supplementary cross-check)",
            rel_path="connectivity_study/03_production_2000m_v1/prod_2000m_v1_20261223/tables/prod_240_master_analysis.csv",
            version="prod_2000m_v1_20261223",
            sha256=sha256_file(f_mas),
            n_rows=len(pd.read_csv(f_mas)),
            producer_script="analysis/code/analyze.py",
        ),
    ]
    pd.DataFrame(manifest_rows).to_csv(OUT / "source_manifest.csv", index=False)
    print(f"[1/6] Verified 120 NPZ SHA-256 + 240 audit rows ({time.time()-t0:.1f}s)", flush=True)

    # 2. Recompute static fields directly from models_final_120/*.npz
    static_rows = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(compute_static_one, r._asdict()) for r in m.itertuples(index=False)]
        for fut in as_completed(futs):
            static_rows.append(fut.result())
    df_static = pd.DataFrame(static_rows).sort_values(["target_ntg", "isbx", "seed"]).reset_index(drop=True)
    df_static.to_csv(OUT / "static_120.csv", index=False)

    # Select Fig. 1(c-e) NTG 0.40 representative realizations (closest L_h to group median, smaller seed on tie)
    fig1_sel = []
    sub40 = df_static[df_static["target_ntg"] == 0.40]
    for lab in ARCH_ORDER:
        g = sub40[sub40["label"] == lab].copy()
        med = float(g["lh_m"].median())
        g["abs_dev_lh"] = (g["lh_m"] - med).abs()
        g = g.sort_values(["abs_dev_lh", "seed"])
        best = g.iloc[0]
        fig1_sel.append(dict(
            label=lab, tag=best["tag"], seed=int(best["seed"]),
            actual_ntg=float(best["actual_ntg"]), lh_m=float(best["lh_m"]),
            group_median_lh_m=med, abs_dev_lh=float(best["abs_dev_lh"]),
            c_geo=float(best["c_geo"]), perf_sand_m=int(best["perf_sand_m"]),
        ))
    pd.DataFrame(fig1_sel).to_csv(OUT / "fig1_selected_models.csv", index=False)
    print(f"[2/6] Recomputed 120 static models directly from NPZ ({time.time()-t0:.1f}s)", flush=True)

    # 3. Extract SR3 dynamic metrics, last-active BHP, aligned curves, and layer gas
    tasks = [
        (r["name"], r["mode"], str(PROD / "runs" / r["name"] / f"{r['name']}.sr3"),
         float(r["target_ntg"]), r["label"], int(r["seed"]))
        for _, r in d_aud.iterrows()
    ]
    sr3_rows = []
    fr_ts_records = []
    fp_ts_records = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for fut in as_completed([ex.submit(extract_sr3_one, t) for t in tasks]):
            res = fut.result()
            fr_ts = res.pop("fr_ts")
            fp_ts = res.pop("fp_ts")
            sr3_rows.append(res)
            if fr_ts is not None:
                fr_ts_records.append((res["name"], fr_ts))
            if fp_ts is not None:
                fp_ts_records.append((res["name"], fp_ts))

    df_sr3 = pd.DataFrame(sr3_rows)
    assert df_sr3["layer_rel_err"].max() < 1e-12, f"Layer closure error {df_sr3['layer_rel_err'].max()}"
    assert df_sr3["layer_min_sm3"].min() >= -1e-9, f"Negative layer gas {df_sr3['layer_min_sm3'].min()}"

    # Merge audit + static + sr3 into master 240
    df = d_aud.merge(df_static[["tag", "actual_ntg", "lh_m", "tz_m", "c_geo", "perf_sand_m",
                                "perf_levee_m", "perf_fine_m", "perf_kh_sum_mDm",
                                "fnw_30", "fnw_60", "fnw_90", "up44_path",
                                "top_k44_sand_pct", "crevasse_pct"]],
                     on="tag", validate="many_to_one")
    df = df.merge(df_sr3, on="name", validate="one_to_one")
    assert len(df) == 240

    # Derived boolean indicators & convenient units
    df["bhp_max30_MPa"] = df["bhp_max30_kPa"] / 1000.0
    df["bhp_y20_MPa"] = df["bhp_y20_last_active_kPa"] / 1000.0
    df["q_peak_ksm3d"] = df["q_peak_sm3d"] / 1000.0
    df["hit34_y20"] = (df["t_core_k34_yr"] <= 20.00001).fillna(False).astype(int)
    df["hit39_y20"] = (df["t_core_k39_yr"] <= 20.00001).fillna(False).astype(int)
    df["hit44_y20"] = (df["t_core_k44_yr"] <= 20.00001).fillna(False).astype(int)
    df["hit44_y120"] = df["t_core_k44_yr"].notna().astype(int)
    df["bhp_limited"] = (df["cum_bhp_ctrl_days"] > 0.0).astype(int)
    df["buf_crossed"] = (df["buf_max_sg_all_time"] >= SG_THRESH).astype(int)

    df = df.sort_values(["mode", "target_ntg", "label", "seed"]).reset_index(drop=True)
    df.to_csv(OUT / "master_240.csv", index=False)
    df.to_csv(FDATA / "plot_240.csv", index=False)

    # Save layer gas table matching check_layers_1224 schema
    layer_cols = ["name", "mode", "target_ntg", "label", "seed", "well_vol_y20_sm3",
                  "layer_rel_err", "upper5_pct", "layer_min_sm3", "climb_y20_m"] + [f"K{k}_sm3" for k in range(18, 33)]
    df[layer_cols].to_csv(OUT / "layer_gas_y20_240.csv", index=False)

    # Save aligned time series for Fig 3(c,d) and Fig 5(a,b)
    meta_map = df.set_index("name")[["target_ntg", "label", "seed"]].to_dict("index")
    fr_ts_rows = []
    for nm, arr in fr_ts_records:
        mm = meta_map[nm]
        for day, val in zip(FR_TS_DAYS, arr):
            fr_ts_rows.append(dict(name=nm, target_ntg=mm["target_ntg"], label=mm["label"],
                                   seed=mm["seed"], day=float(day), bhp_MPa=float(val)))
    pd.DataFrame(fr_ts_rows).to_csv(FDATA / "fig3_fr_bhp30_ts.csv", index=False)

    fp_ts_rows = []
    for nm, arr in fp_ts_records:
        mm = meta_map[nm]
        for day, val in zip(FP_TS_DAYS, arr):
            fp_ts_rows.append(dict(name=nm, target_ntg=mm["target_ntg"], label=mm["label"],
                                   seed=mm["seed"], day=float(day), year=float(day / 365.25), q_ksm3d=float(val)))
    pd.DataFrame(fp_ts_rows).to_csv(FDATA / "fig5_fp_rate_ts.csv", index=False)

    # Fig 7(c,d) normalized 15-layer mean profiles (per-case normalized to 100%, then averaged -> sums to 100%)
    prof_rows = []
    fr_31_40 = df[(df["mode"] == "fr") & (df["target_ntg"].isin([0.31, 0.40]))].copy()
    for ntg in (0.31, 0.40):
        for lab in ARCH_ORDER:
            sub = fr_31_40[(fr_31_40["target_ntg"] == ntg) & (fr_31_40["label"] == lab)]
            mat = np.column_stack([sub[f"K{k}_sm3"].values / sub["well_vol_y20_sm3"].values * 100.0 for k in range(18, 33)])
            means = mat.mean(axis=0)
            stds = mat.std(axis=0, ddof=1)
            assert abs(means.sum() - 100.0) < 1e-9, f"Layer profile sum {means.sum()} != 100"
            for idx_k, k_gem in enumerate(range(18, 33)):
                # GEM K=18 is core k=15 (depth 1985.0 m center); K=32 is core k=29 (depth 1971.0 m center)
                # Verify depth: core top k=44 is 1955.5-1956.5 (center 1956.0 m); core base k=0 is 1999.5-2000.5 (center 2000.0 m)
                # So core k has center 2000.0 - k = 1971.0 + (29 - k) = 1971.0 + (32 - k_gem)
                depth_m = 2000.0 - (k_gem - 3)  # k_core = k_gem - 3
                prof_rows.append(dict(
                    target_ntg=ntg, label=lab, gem_K=k_gem, core_k=k_gem - 3,
                    depth_m=depth_m, mean_pct=float(means[idx_k]), sd_pct=float(stds[idx_k]),
                    is_upper5=int(k_gem >= 28),
                ))
    pd.DataFrame(prof_rows).to_csv(FDATA / "fig7_layer_profiles.csv", index=False)

    # Fig 7(e,f) pre-registered case selection table (FR 0.40 Ribbon & Sheet)
    sel7_rows = []
    for lab in ("Ribbon", "Sheet"):
        sub = df[(df["mode"] == "fr") & (df["target_ntg"] == 0.40) & (df["label"] == lab)].copy()
        med = float(sub["upper5_pct"].median())
        sub["abs_dev_pct"] = (sub["upper5_pct"] - med).abs()
        # Tie threshold 1e-8 percentage points -> smaller seed wins
        sub["sort_dev"] = np.where(sub["abs_dev_pct"] < 1e-8, 0.0, sub["abs_dev_pct"])
        sub = sub.sort_values(["sort_dev", "seed"]).reset_index(drop=True)
        for rank, r in sub.iterrows():
            sel7_rows.append(dict(
                label=lab, rank=rank + 1, name=r["name"], tag=r["tag"], seed=int(r["seed"]),
                upper5_pct=float(r["upper5_pct"]), group_median_upper5_pct=med,
                abs_dev_pct=float(r["abs_dev_pct"]), climb_y20_m=float(r["climb_y20_m"]),
                kmax_y20=float(r["kmax_y20"]), perf_sand_m=int(r["perf_sand_m"]),
                fnw_60=float(r["fnw_60"]), selected=int(rank == 0),
            ))
    df_sel7 = pd.DataFrame(sel7_rows)
    df_sel7.to_csv(OUT / "fig7_case_selection.csv", index=False)
    print(f"[3/6] Extracted 240 SR3 metrics, time series, and layer gas ({time.time()-t0:.1f}s)", flush=True)

    # 4. 30-group summary table
    grp_rows = []
    for mode in ("fr", "fp"):
        for ntg in NTG_ORDER:
            for lab in ARCH_ORDER:
                g = df[(df["mode"] == mode) & (df["target_ntg"] == ntg) & (df["label"] == lab)]
                n = len(g)
                h39 = int(g["hit39_y20"].sum())
                h44_20 = int(g["hit44_y20"].sum())
                h44_120 = int(g["hit44_y120"].sum())
                w39_lo, w39_hi = wilson_ci(h39, n)
                w44_20_lo, w44_20_hi = wilson_ci(h44_20, n)
                w44_120_lo, w44_120_hi = wilson_ci(h44_120, n)
                grp_rows.append(dict(
                    mode=mode, target_ntg=ntg, label=lab, n=n,
                    lh_med=float(g["lh_m"].median()), cgeo_med=float(g["c_geo"].median()),
                    perf_sand_med=float(g["perf_sand_m"].median()),
                    fnw60_med=float(g["fnw_60"].median()),
                    up44_path_n=int(g["up44_path"].sum()),
                    bhp_max30_med=float(g["bhp_max30_MPa"].median()),
                    bhp_max30_iqr=float(g["bhp_max30_MPa"].quantile(0.75) - g["bhp_max30_MPa"].quantile(0.25)),
                    bhp_y20_med=float(g["bhp_y20_MPa"].median()),
                    bhp_limited_n=int(g["bhp_limited"].sum()),
                    q_peak_med=float(g["q_peak_ksm3d"].median()),
                    m_y1_med=float(g["m_y1_kt"].median()),
                    cum_kt_med=float(g["cum_kt_well"].median()),
                    cum_kt_iqr=float(g["cum_kt_well"].quantile(0.75) - g["cum_kt_well"].quantile(0.25)),
                    t50_med=float(g["t50_yr"].median()),
                    climb_y20_med=float(g["climb_y20_m"].median()),
                    climb_y20_missing_n=int(g["climb_y20_m"].isna().sum()),
                    climb_y120_med=float(g["climb_y120_m"].median()),
                    hit34_y20_n=int(g["hit34_y20"].sum()),
                    hit39_y20_n=h39, hit39_wilson_lo=w39_lo, hit39_wilson_hi=w39_hi,
                    hit44_y20_n=h44_20, hit44_y20_wilson_lo=w44_20_lo, hit44_y20_wilson_hi=w44_20_hi,
                    hit44_y120_n=h44_120, hit44_y120_wilson_lo=w44_120_lo, hit44_y120_wilson_hi=w44_120_hi,
                    y20_f2_med=float(g["y20_f2_km2"].median()),
                    y120_f2_med=float(g["y120_f2_km2"].median()),
                    y120_ac_med=float(g["y120_ac_km2"].median()),
                    upper5_pct_med=float(g["upper5_pct"].median()),
                ))
    df_grp = pd.DataFrame(grp_rows)
    df_grp.to_csv(OUT / "group_results_30.csv", index=False)

    # 5. Directional Ribbon - Sheet contrasts + seed-block bootstrap + Holm-adjusted exploratory tests
    rng = np.random.default_rng(20261224)
    seeds = sorted(df["seed"].unique().tolist())
    cont_endpoints = [
        ("fr", "bhp_max30_MPa", "MPa"),
        ("fr", "bhp_y20_MPa", "MPa"),
        ("fr", "climb_y20_m", "m"),
        ("fr", "y20_f2_km2", "km2"),
        ("fr", "y120_ac_km2", "km2"),
        ("fp", "q_peak_ksm3d", "10^3 sm3/d"),
        ("fp", "cum_kt_well", "kt"),
        ("fp", "climb_y20_m", "m"),
        ("fp", "y20_f2_km2", "km2"),
        ("fp", "y120_ac_km2", "km2"),
    ]
    c_rows = []
    for mode, col, unit in cont_endpoints:
        p_raw = []
        tmp = []
        for ntg in NTG_ORDER:
            sub = df[(df["mode"] == mode) & (df["target_ntg"] == ntg)]
            rr = sub[sub["label"] == "Ribbon"][col].dropna()
            rs = sub[sub["label"] == "Standard"][col].dropna()
            rg = sub[sub["label"] == "Sheet"][col].dropna()
            diff, ci_lo, ci_hi = block_bootstrap_diff_median(sub, col, seeds, rng, B=10000)
            # Mann-Whitney U with tie handling (asymptotic when ties exist, exact otherwise)
            has_ties = len(np.unique(np.concatenate([rr.values, rg.values]))) < (len(rr) + len(rg))
            mwu_method = "asymptotic" if has_ties else "exact"
            pval = float(stats.mannwhitneyu(rr, rg, alternative="two-sided", method=mwu_method).pvalue)
            p_raw.append(pval)
            tmp.append(dict(
                mode=mode, metric=col, unit=unit, target_ntg=ntg,
                ribbon_med=float(rr.median()), standard_med=float(rs.median()), sheet_med=float(rg.median()),
                diff_R_minus_S=diff, boot_ci_lo=ci_lo, boot_ci_hi=ci_hi,
                test_method=f"Mann-Whitney U ({mwu_method})", p_raw=pval,
            ))
        p_adj = holm_adjust(p_raw)
        for rec, pa in zip(tmp, p_adj):
            rec["p_holm"] = pa
            c_rows.append(rec)

    # Proportion endpoints (hit39_y20, hit44_y20, hit44_y120)
    for mode in ("fr", "fp"):
        for col in ("hit39_y20", "hit44_y20", "hit44_y120"):
            p_raw = []
            tmp = []
            for ntg in NTG_ORDER:
                sub = df[(df["mode"] == mode) & (df["target_ntg"] == ntg)]
                kr = int(sub[sub["label"] == "Ribbon"][col].sum())
                ks = int(sub[sub["label"] == "Standard"][col].sum())
                kg = int(sub[sub["label"] == "Sheet"][col].sum())
                pval = float(stats.fisher_exact([[kr, 8 - kr], [kg, 8 - kg]]).pvalue)
                p_raw.append(pval)
                tmp.append(dict(
                    mode=mode, metric=col, unit="proportion (of 8)", target_ntg=ntg,
                    ribbon_med=kr / 8.0, standard_med=ks / 8.0, sheet_med=kg / 8.0,
                    diff_R_minus_S=(kr - kg) / 8.0, boot_ci_lo=np.nan, boot_ci_hi=np.nan,
                    test_method="Fisher exact (two-sided)", p_raw=pval,
                ))
            p_adj = holm_adjust(p_raw)
            for rec, pa in zip(tmp, p_adj):
                rec["p_holm"] = pa
                c_rows.append(rec)

    df_contrasts = pd.DataFrame(c_rows)
    df_contrasts.to_csv(OUT / "contrasts_ribbon_minus_sheet.csv", index=False)

    # Paired FR vs FP at k39 by year 20
    paired = df.pivot(index=["target_ntg", "label", "tag"], columns="mode", values="hit39_y20")
    assert paired.shape == (120, 2) and not paired.isna().any().any()
    code_p = paired["fr"] * 2 + paired["fp"]
    ct_all = pd.crosstab(paired.index.get_level_values(0), code_p).reindex(columns=range(4), fill_value=0)
    ct_all = ct_all.rename(columns={0: "neither", 1: "fp_only", 2: "fr_only", 3: "both"})
    ct_all.to_csv(OUT / "paired_k39.csv")

    ct_arch = pd.crosstab([paired.index.get_level_values(0), paired.index.get_level_values(1)], code_p).reindex(columns=range(4), fill_value=0)
    ct_arch = ct_arch.rename(columns={0: "neither", 1: "fp_only", 2: "fr_only", 3: "both"})
    ct_arch.to_csv(OUT / "paired_k39_by_arch.csv")

    # 6. Robustness checks: full, review_pass (excl 13), buffer<0.05 (excl 10), leave-one-seed-out (8), excl 0.50
    rob_rows = []
    subsets = [
        ("full_240", df),
        ("excl_13_flagged", df[df["review_pass"]]),
        ("excl_10_buf_crossed", df[df["buf_crossed"] == 0]),
        ("excl_ntg_050", df[df["target_ntg"] < 0.49]),
    ] + [(f"drop_seed_{s}", df[df["seed"] != s]) for s in seeds]

    for sname, sub_all in subsets:
        for (mode, ntg), g in sub_all[sub_all["label"].isin(["Ribbon", "Sheet"])].groupby(["mode", "target_ntg"]):
            rr = g[g["label"] == "Ribbon"]
            rg = g[g["label"] == "Sheet"]
            rob_rows.append(dict(
                subset=sname, mode=mode, target_ntg=ntg,
                n_R=len(rr), n_S=len(rg),
                hit39_R=int(rr["hit39_y20"].sum()), hit39_S=int(rg["hit39_y20"].sum()),
                hit39_diff_prop=float(rr["hit39_y20"].mean() - rg["hit39_y20"].mean()),
                hit44_y120_R=int(rr["hit44_y120"].sum()), hit44_y120_S=int(rg["hit44_y120"].sum()),
                hit44_diff_prop=float(rr["hit44_y120"].mean() - rg["hit44_y120"].mean()),
                bhp30_diff_MPa=float(rr["bhp_max30_MPa"].median() - rg["bhp_max30_MPa"].median()),
                cum_kt_diff=float(rr["cum_kt_well"].median() - rg["cum_kt_well"].median()),
                climb20_diff_m=float(rr["climb_y20_m"].median() - rg["climb_y20_m"].median()),
            ))
    pd.DataFrame(rob_rows).to_csv(OUT / "robustness_checks.csv", index=False)

    # 7. Anchor verification (Section 6.5 & Section 5 of execution manual)
    def gval(mode, ntg, lab, col):
        return df_grp[(df_grp["mode"] == mode) & (df_grp["target_ntg"] == ntg) & (df_grp["label"] == lab)][col].iloc[0]

    anchors = {
        "n_models": int(len(df_static)),
        "n_runs": int(len(df)),
        "max_bhp_y20_last_active_vs_interp_diff_kPa": float(df["bhp_y20_interp_diff_kPa"].max()),
        "max_layer_closure_rel_err": float(df["layer_rel_err"].max()),
        "n_flagged_review_pass_false": int((~df["review_pass"]).sum()),
        "n_buf_crossed_sg0p05": int(df["buf_crossed"].sum()),
        "n_buf_k44_late": int(df["t_buf_k44_yr"].notna().sum()),
        "n_core_k44_total": int(df["t_core_k44_yr"].notna().sum()),
        "t40_all24_have_up44_path": int(df_static[df_static["target_ntg"] == 0.40]["up44_path"].sum()),
        "t12_fr_bhp_limited": int(df[(df["mode"] == "fr") & (df["target_ntg"] == 0.12)]["bhp_limited"].sum()),
        "t24_fr_bhp_limited": int(df[(df["mode"] == "fr") & (df["target_ntg"] == 0.24)]["bhp_limited"].sum()),
        "t40_fr_hit44_y20_sum": int(df[(df["mode"] == "fr") & (df["target_ntg"] == 0.40)]["hit44_y20"].sum()),
        "t40_fr_hit44_y120_sum": int(df[(df["mode"] == "fr") & (df["target_ntg"] == 0.40)]["hit44_y120"].sum()),
        "t40_fp_hit44_y120_sum": int(df[(df["mode"] == "fp") & (df["target_ntg"] == 0.40)]["hit44_y120"].sum()),
        "t31_fr_y20_f2_R_G": [round(float(gval("fr", 0.31, "Ribbon", "y20_f2_med")), 4),
                              round(float(gval("fr", 0.31, "Sheet", "y20_f2_med")), 4)],
        "t50_fr_sheet_y120_ac_med": round(float(gval("fr", 0.50, "Sheet", "y120_ac_med")), 6),
        "table2b_fr_k39": {str(n): [int(gval("fr", n, l, "hit39_y20_n")) for l in ARCH_ORDER] for n in NTG_ORDER},
        "table2b_fp_k39": {str(n): [int(gval("fp", n, l, "hit39_y20_n")) for l in ARCH_ORDER] for n in NTG_ORDER},
        "paired_k39_totals": ct_all.sum().to_dict(),
        "fig1_selected_t40": fig1_sel,
        "fig7_selected_t40": df_sel7[df_sel7["selected"] == 1][["label", "name", "upper5_pct", "climb_y20_m"]].to_dict("records"),
    }
    (OUT / "anchor_verification.json").write_text(json.dumps(anchors, indent=2), encoding="utf-8")
    print(f"[6/6] Analysis complete in {time.time()-t0:.1f}s")
    print(json.dumps(anchors, indent=2))


if __name__ == "__main__":
    main()
