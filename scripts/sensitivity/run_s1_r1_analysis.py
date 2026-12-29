# -*- coding: utf-8 -*-
"""Step 1 Sensitivity & Robustness Execution:
  - S1: Gas-saturation threshold sensitivity (Sg >= 0.02, 0.05, 0.10) across all 240 formal SR3 runs
        (scanning all 211 saved spatial timesteps 0..120 yr; unreached runs remain right-censored NaN).
  - R1: Near-well statistical radius sensitivity (r = 0 wellbore sand thickness, 30 m, 60 m, 90 m)
        recomputed directly from all 120 formal 2000 m NPZ models and cross-checked against static_120.csv.

Strictly read-only on production data and baseline analysis tables.
Writes all outputs to F:/paper2/manuscript_new/sensitivity/results/.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import time
import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROD = ROOT.parent / "connectivity_study/03_production_2000m_v1/prod_2000m_v1_20261223"
if not PROD.is_dir():
    PROD = Path(r"F:\paper2\connectivity_study\03_production_2000m_v1\prod_2000m_v1_20261223")

BASE_RES = ROOT / "analysis/results"
OUT_RES = ROOT / "sensitivity/results"
OUT_RES.mkdir(parents=True, exist_ok=True)

SHAPE = (162, 162, 50)
N_XY = 162 * 162
I0, I1 = 6, 156       # 150x150 fluvial core (0-based 6..155)
IC0, IC1 = 16, 146    # 100 m inward-cropped core (130x130, 0-based 16..145)
K0, K1 = 2, 47        # 45 core layers (0-based K=2..46 -> k_core=0..44)
K39_0B = 2 + 39       # K_0based = 41 (1-based GEM K=42, +10 m above completion)
K44_0B = 2 + 44       # K_0based = 46 (1-based GEM K=47, +15 m reservoir top beneath caprock)

THRESHOLDS = [0.02, 0.05, 0.10]
NTGS = [0.12, 0.24, 0.31, 0.40, 0.50]
ARCH_LABELS = ["Ribbon", "Standard", "Sheet"]
SEEDS = list(range(2101, 2109))

# Precompute buffer mask on a 162x162 XY slab (outside 150x150 core)
BUF_MASK_2D = np.ones((162, 162), dtype=bool)
BUF_MASK_2D[I0:I1, I0:I1] = False


def run_r1_radius_check() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recompute r=0, 30, 60, 90 m channel-sand statistics directly from the 120 formal NPZ models."""
    df_stat = pd.read_csv(BASE_RES / "static_120.csv").sort_values(["target_ntg", "label", "seed"]).reset_index(drop=True)
    df_man = pd.read_csv(BASE_RES / "models_relocated.csv").set_index("tag")

    ii, jj = np.meshgrid(np.arange(150), np.arange(150), indexing="ij")
    r2d = np.sqrt(((ii - 75.0) * 10.0) ** 2 + ((jj - 75.0) * 10.0) ** 2)
    m30 = r2d <= 30.0 + 1e-9
    m60 = r2d <= 60.0 + 1e-9
    m90 = r2d <= 90.0 + 1e-9

    rows = []
    for r in df_stat.itertuples(index=False):
        npz_p = Path(df_man.loc[r.tag, "final_path"])
        with np.load(npz_p) as dm:
            fac = dm["fac"]
        assert fac.shape == (150, 150, 45)
        perf_sand = np.isin(fac[:, :, 15:30], [1, 2, 3, 5])  # 15 m completion k_core=15..29

        w_sand_m = int(perf_sand[75, 75, :].sum())
        f30 = float(perf_sand[m30, :].mean())
        f60 = float(perf_sand[m60, :].mean())
        f90 = float(perf_sand[m90, :].mean())

        # Cross-verify exact equality with baseline static_120.csv
        assert w_sand_m == int(r.perf_sand_m), f"perf_sand_m mismatch on {r.tag}"
        assert abs(f30 - float(r.fnw_30)) < 1e-6, f"fnw_30 mismatch on {r.tag}"
        assert abs(f60 - float(r.fnw_60)) < 1e-6, f"fnw_60 mismatch on {r.tag}"
        assert abs(f90 - float(r.fnw_90)) < 1e-6, f"fnw_90 mismatch on {r.tag}"

        rows.append(dict(
            tag=r.tag,
            target_ntg=r.target_ntg,
            arch=r.arch,
            label=r.label,
            seed=r.seed,
            actual_ntg=r.actual_ntg,
            perf_sand_m=w_sand_m,
            fnw_30_pct=100.0 * f30,
            fnw_60_pct=100.0 * f60,
            fnw_90_pct=100.0 * f90,
            n_cells_r30=int(m30.sum() * 15),
            n_cells_r60=int(m60.sum() * 15),
            n_cells_r90=int(m90.sum() * 15),
        ))

    df_r1 = pd.DataFrame(rows)
    df_r1.to_csv(OUT_RES / "r1_radius_120_models.csv", index=False)

    grp_rows = []
    for ntg in NTGS:
        for lab in ARCH_LABELS:
            g = df_r1[(np.isclose(df_r1["target_ntg"], ntg)) & (df_r1["label"] == lab)]
            assert len(g) == 8
            grp_rows.append(dict(
                target_ntg=ntg,
                label=lab,
                n_zero_sand=int((g["perf_sand_m"] == 0).sum()),
                perf_sand_med_m=round(float(g["perf_sand_m"].median()), 2),
                perf_sand_iqr_m=round(float(g["perf_sand_m"].quantile(0.75) - g["perf_sand_m"].quantile(0.25)), 2),
                fnw_30_med_pct=round(float(g["fnw_30_pct"].median()), 2),
                fnw_30_iqr_pct=round(float(g["fnw_30_pct"].quantile(0.75) - g["fnw_30_pct"].quantile(0.25)), 2),
                fnw_60_med_pct=round(float(g["fnw_60_pct"].median()), 2),
                fnw_60_iqr_pct=round(float(g["fnw_60_pct"].quantile(0.75) - g["fnw_60_pct"].quantile(0.25)), 2),
                fnw_90_med_pct=round(float(g["fnw_90_pct"].median()), 2),
                fnw_90_iqr_pct=round(float(g["fnw_90_pct"].quantile(0.75) - g["fnw_90_pct"].quantile(0.25)), 2),
            ))
    df_r1_grp = pd.DataFrame(grp_rows)
    df_r1_grp.to_csv(OUT_RES / "r1_radius_15_groups.csv", index=False)
    return df_r1, df_r1_grp


def extract_one_s1(args: tuple[str, str, float, str, int, str]) -> list[dict]:
    run_name, mode, ntg, label, seed, sr3_str = args
    with h5py.File(sr3_str, "r") as hf:
        mt = hf["General/MasterTimeTable"]
        dmap = {int(i): float(d) for i, d in zip(mt["Index"][:], mt["Offset in days"][:])}
        sp = hf["SpatialProperties"]
        sp_keys = sorted([k for k in sp.keys() if k.isdigit()], key=int)
        sp_days = np.array([dmap[int(k)] for k in sp_keys], dtype=np.float64)
        assert len(sp_keys) == 211

        idx20 = int(np.argmin(np.abs(sp_days - 7305.0)))
        assert abs(sp_days[idx20] - 7305.0) < 1e-4
        idx120 = len(sp_keys) - 1
        assert abs(sp_days[idx120] - 43829.0) <= 1.5, f"Unexpected end day {sp_days[idx120]}"

        # Full 3D SG snapshots at t=0, y5, y10, y20, y40, y80, y120 for exact spatial & buffer checks
        sg0 = np.asarray(sp[sp_keys[0]]["SG"][:], dtype=np.float64).reshape(SHAPE, order="F")
        sg20_full = np.asarray(sp[sp_keys[idx20]]["SG"][:], dtype=np.float64).reshape(SHAPE, order="F")
        sg120_full = np.asarray(sp[sp_keys[idx120]]["SG"][:], dtype=np.float64).reshape(SHAPE, order="F")

        chk_idxs = sorted(set([
            int(np.argmin(np.abs(sp_days - y * 365.25))) for y in (5, 10, 20, 30, 50, 80, 100, 120)
        ]))
        buf_max_sg_chk = float(sg0[:, :, K0:K1][BUF_MASK_2D, :].max())
        buf_cells_max_by_thr = {thr: 0 for thr in THRESHOLDS}
        for ci in chk_idxs:
            sg_c = np.asarray(sp[sp_keys[ci]]["SG"][K0 * N_XY:K1 * N_XY], dtype=np.float64).reshape((162, 162, 45), order="F")
            buf_vals = sg_c[BUF_MASK_2D, :]
            buf_max_sg_chk = max(buf_max_sg_chk, float(buf_vals.max()))
            for thr in THRESHOLDS:
                buf_cells_max_by_thr[thr] = max(buf_cells_max_by_thr[thr], int((buf_vals >= thr).sum()))

        # Scan ALL 211 timesteps on K39_0B (k_core=39) and K44_0B (k_core=44) slabs for exact first arrival!
        sl39_0, sl39_1 = K39_0B * N_XY, (K39_0B + 1) * N_XY
        sl44_0, sl44_1 = K44_0B * N_XY, (K44_0B + 1) * N_XY

        first_k39_d = {thr: np.nan for thr in THRESHOLDS}
        first_k44_d = {thr: np.nan for thr in THRESHOLDS}
        first_k44_crop100_d = {thr: np.nan for thr in THRESHOLDS}
        first_k44_buf_d = {thr: np.nan for thr in THRESHOLDS}

        for ti, sk in enumerate(sp_keys):
            if ti == 0:
                continue
            d_now = float(sp_days[ti])
            ds = sp[sk]["SG"]
            s39 = np.asarray(ds[sl39_0:sl39_1], dtype=np.float64).reshape((162, 162), order="F")
            s44 = np.asarray(ds[sl44_0:sl44_1], dtype=np.float64).reshape((162, 162), order="F")

            c39_max = float(s39[I0:I1, I0:I1].max())
            c44_max = float(s44[I0:I1, I0:I1].max())
            c44_crop_max = float(s44[IC0:IC1, IC0:IC1].max())
            b44_max = float(s44[BUF_MASK_2D].max())

            for thr in THRESHOLDS:
                if np.isnan(first_k39_d[thr]) and c39_max >= thr:
                    first_k39_d[thr] = d_now
                if np.isnan(first_k44_d[thr]) and c44_max >= thr:
                    first_k44_d[thr] = d_now
                if np.isnan(first_k44_crop100_d[thr]) and c44_crop_max >= thr:
                    first_k44_crop100_d[thr] = d_now
                if np.isnan(first_k44_buf_d[thr]) and b44_max >= thr:
                    first_k44_buf_d[thr] = d_now

    sg20_c = sg20_full[I0:I1, I0:I1, K0:K1]
    sg120_c = sg120_full[I0:I1, I0:I1, K0:K1]
    out_rows = []
    for thr in THRESHOLDS:
        occ20 = np.where((sg20_c >= thr).any(axis=(0, 1)))[0]
        kmax20 = int(occ20.max()) if len(occ20) else -1
        elev20_m = float(max(0, kmax20 - 29)) if kmax20 >= 0 else 0.0

        occ120 = np.where((sg120_c >= thr).any(axis=(0, 1)))[0]
        kmax120 = int(occ120.max()) if len(occ120) else -1
        elev120_m = float(max(0, kmax120 - 29)) if kmax120 >= 0 else 0.0

        f2_20 = float((sg20_c.max(axis=2) >= thr).sum()) * 100.0 / 1e6
        f2_120 = float((sg120_c.max(axis=2) >= thr).sum()) * 100.0 / 1e6
        ac_20 = float((sg20_c[:, :, 44] >= thr).sum()) * 100.0 / 1e6
        ac_120 = float((sg120_c[:, :, 44] >= thr).sum()) * 100.0 / 1e6

        d39 = first_k39_d[thr]
        d44 = first_k44_d[thr]
        d44_c = first_k44_crop100_d[thr]
        d44_b = first_k44_buf_d[thr]

        out_rows.append(dict(
            name=run_name,
            mode=mode,
            target_ntg=ntg,
            label=label,
            seed=seed,
            threshold=thr,
            y20_kmax=kmax20,
            y20_elev_above_perf_m=elev20_m,
            y120_kmax=kmax120,
            y120_elev_above_perf_m=elev120_m,
            t_k39_yr=(d39 / 365.25) if not np.isnan(d39) else np.nan,
            reach_k39_y20=int((not np.isnan(d39)) and (d39 <= 7305.0 + 1e-4)),
            reach_k39_y120=int(not np.isnan(d39)),
            t_k44_yr=(d44 / 365.25) if not np.isnan(d44) else np.nan,
            reach_k44_y20=int((not np.isnan(d44)) and (d44 <= 7305.0 + 1e-4)),
            reach_k44_y120=int(not np.isnan(d44)),
            t_k44_crop100_yr=(d44_c / 365.25) if not np.isnan(d44_c) else np.nan,
            crop100_changes_k44=int(
                (np.isnan(d44) != np.isnan(d44_c)) or ((not np.isnan(d44)) and abs(d44 - d44_c) > 1e-4)
            ),
            t_k44_buf_yr=(d44_b / 365.25) if not np.isnan(d44_b) else np.nan,
            buf_cells_max_chk=buf_cells_max_by_thr[thr],
            buf_max_sg_chk=round(buf_max_sg_chk, 6),
            y20_f2_km2=f2_20,
            y120_f2_km2=f2_120,
            y20_ac_km2=ac_20,
            y120_ac_km2=ac_120,
        ))
    return out_rows


def main() -> None:
    t0 = time.time()
    print("1. Running R1 near-well radius verification across 120 formal NPZ models...")
    _, df_r1_grp = run_r1_radius_check()
    print(df_r1_grp[df_r1_grp["target_ntg"].isin([0.31, 0.40])].to_string(index=False))

    print("\n2. Running S1 threshold sensitivity (0.02, 0.05, 0.10) across 240 formal SR3 runs...")
    df_m = pd.read_csv(BASE_RES / "master_240.csv")
    s1_csv = OUT_RES / "s1_threshold_240_runs.csv"
    import sys
    if s1_csv.exists() and "--reextract" not in sys.argv:
        df_s1 = pd.read_csv(s1_csv)
        assert len(df_s1) == 720 and df_s1["name"].nunique() == 240
        print("   Loaded cached s1_threshold_240_runs.csv (720 rows across 240 runs; pass --reextract to rescan SR3).")
    else:
        tasks = [
            (r.name, r.mode, float(r.target_ntg), r.label, int(r.seed), str(PROD / "runs" / r.name / f"{r.name}.sr3"))
            for r in df_m.itertuples(index=False)
        ]
        all_rows = []
        with ProcessPoolExecutor(max_workers=16) as ex:
            for fut in as_completed([ex.submit(extract_one_s1, t) for t in tasks]):
                all_rows.extend(fut.result())
        df_s1 = pd.DataFrame(all_rows).sort_values(["threshold", "mode", "target_ntg", "label", "seed"]).reset_index(drop=True)
        df_s1.to_csv(s1_csv, index=False)

    # Cross-verify thr=0.05 against baseline master_240.csv across all 240 runs!
    s05 = df_s1[np.isclose(df_s1["threshold"], 0.05)].set_index("name").loc[df_m["name"]].reset_index()
    assert np.allclose(s05["y20_elev_above_perf_m"], df_m["climb_y20_m"], atol=1e-6)
    assert (s05["reach_k39_y20"].to_numpy() == df_m["hit39_y20"].to_numpy()).all()
    assert (s05["reach_k44_y20"].to_numpy() == df_m["hit44_y20"].to_numpy()).all()
    assert (s05["reach_k44_y120"].to_numpy() == df_m["hit44_y120"].to_numpy()).all()
    assert np.allclose(s05["y20_f2_km2"], df_m["y20_f2_km2"], atol=1e-6)
    assert np.allclose(s05["y120_ac_km2"], df_m["y120_ac_km2"], atol=1e-6)
    print("   Verified 100% exact match of S1 (Sg >= 0.05) against baseline master_240.csv!")

    # Summarize across 30 groups x 3 thresholds = 90 rows
    grp_rows = []
    for thr in THRESHOLDS:
        for mode in ("fr", "fp"):
            for ntg in NTGS:
                for lab in ARCH_LABELS:
                    g = df_s1[
                        np.isclose(df_s1["threshold"], thr)
                        & (df_s1["mode"] == mode)
                        & np.isclose(df_s1["target_ntg"], ntg)
                        & (df_s1["label"] == lab)
                    ]
                    assert len(g) == 8
                    grp_rows.append(dict(
                        threshold=thr,
                        mode=mode,
                        target_ntg=ntg,
                        label=lab,
                        y20_elev_med_m=round(float(g["y20_elev_above_perf_m"].median()), 2),
                        y20_elev_iqr_m=round(float(g["y20_elev_above_perf_m"].quantile(0.75) - g["y20_elev_above_perf_m"].quantile(0.25)), 2),
                        k39_y20_cnt=int(g["reach_k39_y20"].sum()),
                        k44_y20_cnt=int(g["reach_k44_y20"].sum()),
                        k44_y120_cnt=int(g["reach_k44_y120"].sum()),
                        y120_ac_med_km2=round(float(g["y120_ac_km2"].median()), 5),
                        y20_f2_med_km2=round(float(g["y20_f2_km2"].median()), 4),
                        n_buf_present=int((g["buf_cells_max_chk"] > 0).sum()),
                        n_crop100_changed=int(g["crop100_changes_k44"].sum()),
                    ))
    df_s1_grp = pd.DataFrame(grp_rows)
    df_s1_grp.to_csv(OUT_RES / "s1_threshold_90_groups.csv", index=False)

    # Ribbon minus Sheet contrast table across NTG 0.31, 0.40, 0.50 (and all 5 NTGs)
    con_rows = []
    for thr in THRESHOLDS:
        for mode in ("fr", "fp"):
            for ntg in NTGS:
                gr = df_s1_grp[
                    np.isclose(df_s1_grp["threshold"], thr)
                    & (df_s1_grp["mode"] == mode)
                    & np.isclose(df_s1_grp["target_ntg"], ntg)
                ].set_index("label")
                con_rows.append(dict(
                    threshold=thr,
                    mode=mode,
                    target_ntg=ntg,
                    elev20_R_S_St=f"{gr.loc['Ribbon','y20_elev_med_m']:.1f} / {gr.loc['Standard','y20_elev_med_m']:.1f} / {gr.loc['Sheet','y20_elev_med_m']:.1f}",
                    elev20_R_minus_S_m=round(float(gr.loc["Ribbon", "y20_elev_med_m"] - gr.loc["Sheet", "y20_elev_med_m"]), 2),
                    k39_y20_R_St_S=f"{int(gr.loc['Ribbon','k39_y20_cnt'])}/{int(gr.loc['Standard','k39_y20_cnt'])}/{int(gr.loc['Sheet','k39_y20_cnt'])}",
                    k44_y20_R_St_S=f"{int(gr.loc['Ribbon','k44_y20_cnt'])}/{int(gr.loc['Standard','k44_y20_cnt'])}/{int(gr.loc['Sheet','k44_y20_cnt'])}",
                    k44_y120_R_St_S=f"{int(gr.loc['Ribbon','k44_y120_cnt'])}/{int(gr.loc['Standard','k44_y120_cnt'])}/{int(gr.loc['Sheet','k44_y120_cnt'])}",
                    ac120_R_vs_S_km2=f"{gr.loc['Ribbon','y120_ac_med_km2']:.4f} vs {gr.loc['Sheet','y120_ac_med_km2']:.4f}",
                ))
    df_con = pd.DataFrame(con_rows)
    df_con.to_csv(OUT_RES / "s1_threshold_contrasts.csv", index=False)

    # Buffer & 100 m inward-crop audit summary per threshold
    buf_summary = []
    for thr in THRESHOLDS:
        sub = df_s1[np.isclose(df_s1["threshold"], thr)]
        buf_summary.append(dict(
            threshold=thr,
            n_runs_total=len(sub),
            n_runs_k44_y120=int(sub["reach_k44_y120"].sum()),
            n_runs_buf_present=int((sub["buf_cells_max_chk"] > 0).sum()),
            max_buf_cells=int(sub["buf_cells_max_chk"].max()),
            n_runs_buf_k44=int(sub["t_k44_buf_yr"].notna().sum()),
            n_runs_crop100_changes_k44_arrival=int(sub["crop100_changes_k44"].sum()),
        ))
    df_buf = pd.DataFrame(buf_summary)
    df_buf.to_csv(OUT_RES / "s1_buffer_and_crop100m_audit.csv", index=False)

    print(f"\nCompleted S1 & R1 in {time.time() - t0:.1f}s.")
    print("\n=== S1 Contrast Summary (NTG 0.31, 0.40, 0.50) ===")
    print(df_con[df_con["target_ntg"].isin([0.31, 0.40, 0.50])].to_string(index=False))
    print("\n=== S1 Buffer & 100m Crop Audit ===")
    print(df_buf.to_string(index=False))


if __name__ == "__main__":
    main()
