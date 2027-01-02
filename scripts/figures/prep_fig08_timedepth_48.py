# -*- coding: utf-8 -*-
"""Extract and verify 45-layer 0–120 yr free-phase CO2 inventory and 15-layer cumulative
gas-entry shares across all 48 fixed-rate (FR) runs at NTG 0.31 & 0.40 (feeding Fig. 8).
"""
from __future__ import annotations

import os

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
    PROD = Path(os.environ.get("FLUVIAL_CO2_PROD_ROOT", "./raw_simulations"))

OUT = ROOT / "draw_figures/figure_data"
OUT.mkdir(parents=True, exist_ok=True)

SHAPE = (162, 162, 50)
N_XY = 162 * 162
K0, K1 = 2, 47
I0, I1 = 6, 156

NTGS = [0.31, 0.40]
ARCHS = [("poor", "Ribbon"), ("standard", "Standard"), ("good", "Sheet")]
SEEDS = list(range(2101, 2109))


def extract_one_run(args: tuple[str, float, str, int, str]) -> dict:
    run_name, ntg, label, seed, sr3_str = args
    with h5py.File(sr3_str, "r") as hf:
        comps = [c[0].decode().strip() for c in hf["General/ComponentTable"][:]]
        assert comps[0].upper() == "CO2"
        units = {
            r["Dimensionality"].decode().strip(): r["Output Unit"].decode().strip()
            for r in hf["General/UnitsTable"][:]
        }
        assert units.get("Mass", "").lower() == "kg"

        mt = hf["General/MasterTimeTable"]
        dmap = {int(i): float(d) for i, d in zip(mt["Index"][:], mt["Offset in days"][:])}

        wv = [v.decode() for v in hf["TimeSeries/WELLS/Variables"][:]]
        wd = np.array([dmap[int(t)] for t in hf["TimeSeries/WELLS/Timesteps"][:]], dtype=np.float64)
        wdata = np.asarray(hf["TimeSeries/WELLS/Data"][:], dtype=np.float64)
        w_mass_kg = wdata[:, wv.index("GASCMASSC(1)"), 0]
        w_vol_sm3 = wdata[:, wv.index("GASVOLSC"), 0]
        w_vol_y20 = float(np.interp(7305.0, wd, w_vol_sm3))
        w_mass_y20_kg = float(np.interp(7305.0, wd, w_mass_kg))
        w_mass_y120_kg = float(w_mass_kg[-1])

        lg = hf["TimeSeries/LAYERS"]
        lv = [v.decode() for v in lg["Variables"][:]]
        lt = np.array([dmap[int(i)] for i in lg["Timesteps"][:]], dtype=np.float64)
        lvals = np.asarray(lg["Data"][:, lv.index("GASVOLSC"), :], dtype=np.float64)
        k_orig = np.array([int(k.decode().split(",")[-1][:-1]) for k in lg["Origins"][:]], dtype=int)
        assert sorted(k_orig.tolist()) == list(range(18, 33))
        l_vol_y20 = np.array([float(np.interp(7305.0, lt, lvals[:, j])) for j in range(15)], dtype=np.float64)
        ord_k = np.argsort(k_orig)
        k_sorted = k_orig[ord_k]
        l_sorted = l_vol_y20[ord_k]
        layer_share_pct = 100.0 * l_sorted / w_vol_y20
        layer_closure_err = abs(float(l_sorted.sum()) - w_vol_y20) / w_vol_y20

        sp = hf["SpatialProperties"]
        sp_keys = sorted([k for k in sp.keys() if k.isdigit()], key=int)
        sp_days = np.array([dmap[int(k)] for k in sp_keys], dtype=np.float64)

        idx_y20 = int(np.argmin(np.abs(sp_days - 7305.0)))
        chk_indices = sorted(set([
            0,
            int(np.argmin(np.abs(sp_days - 5 * 365.25))),
            int(np.argmin(np.abs(sp_days - 10 * 365.25))),
            idx_y20,
            int(np.argmin(np.abs(sp_days - 50 * 365.25))),
            len(sp_keys) - 1,
        ]))

        free0_full = np.asarray(sp[sp_keys[0]]["INVCO2SCRT"][:], dtype=np.float64).reshape(SHAPE, order="F")
        diss0_full = np.asarray(sp[sp_keys[0]]["INVCO2SOLB"][:], dtype=np.float64).reshape(SHAPE, order="F")
        max_other_free, max_other_diss = 0.0, 0.0
        chk_stats = {}
        for ci in chk_indices:
            g = sp[sp_keys[ci]]
            for fk in ("INVCO2GAS", "INVCO2LIQ", "INVCO2TRPD"):
                if fk in g:
                    max_other_free = max(max_other_free, float(np.abs(np.asarray(g[fk][:], dtype=np.float64)).sum()))
            for dk in ("INVCO2ION", "INVCO2MNR"):
                if dk in g:
                    max_other_diss = max(max_other_diss, float(np.abs(np.asarray(g[dk][:], dtype=np.float64)).sum()))
            f_arr = np.asarray(g["INVCO2SCRT"][:], dtype=np.float64).reshape(SHAPE, order="F") - free0_full
            d_arr = np.asarray(g["INVCO2SOLB"][:], dtype=np.float64).reshape(SHAPE, order="F") - diss0_full
            fc = float(f_arr[I0:I1, I0:I1, K0:K1].sum())
            dc = float(d_arr[I0:I1, I0:I1, K0:K1].sum())
            tot = float(f_arr.sum() + d_arr.sum())
            chk_stats[ci] = (fc, dc, tot - (fc + dc), tot)

        sl0, sl1 = K0 * N_XY, K1 * N_XY
        free0_core = free0_full[I0:I1, I0:I1, K0:K1]
        n_t = len(sp_keys)
        core_free_layer_kt = np.zeros((n_t, 45), dtype=np.float64)
        min_cell_dfree_kg = 0.0

        for ti, sk in enumerate(sp_keys):
            slab = np.asarray(sp[sk]["INVCO2SCRT"][sl0:sl1], dtype=np.float64).reshape((162, 162, 45), order="F")
            dfree_c = slab[I0:I1, I0:I1, :] - free0_core
            mc = float(dfree_c.min())
            if mc < min_cell_dfree_kg:
                min_cell_dfree_kg = mc
            core_free_layer_kt[ti, :] = dfree_c.sum(axis=(0, 1)) / 1e6

        fc20, dc20, nc20, tot20 = chk_stats[idx_y20]
        fc120, dc120, nc120, tot120 = chk_stats[len(sp_keys) - 1]
        err_y20_pct = (tot20 - w_mass_y20_kg) / w_mass_y20_kg * 100.0
        err_y120_pct = (tot120 - w_mass_y120_kg) / w_mass_y120_kg * 100.0

    return dict(
        run_name=run_name,
        ntg=ntg,
        label=label,
        seed=seed,
        sp_days=sp_days,
        core_free_layer_kt=core_free_layer_kt,
        layer_share_pct=layer_share_pct,
        k_sorted=k_sorted,
        audit=dict(
            run_name=run_name,
            target_ntg=ntg,
            label=label,
            seed=seed,
            n_sp_steps=n_t,
            well_y20_kt=w_mass_y20_kg / 1e6,
            well_y120_kt=w_mass_y120_kg / 1e6,
            core_free_y20_kt=fc20 / 1e6,
            core_diss_y20_kt=dc20 / 1e6,
            noncore_y20_kt=nc20 / 1e6,
            core_free_y120_kt=fc120 / 1e6,
            core_diss_y120_kt=dc120 / 1e6,
            noncore_y120_kt=nc120 / 1e6,
            closure_err_y20_pct=err_y20_pct,
            closure_err_y120_pct=err_y120_pct,
            layer_vol_closure_rel_err=layer_closure_err,
            max_other_free_kg=max_other_free,
            max_other_diss_kg=max_other_diss,
            min_cell_dfree_kg=min_cell_dfree_kg,
            upper5_share_pct=float(layer_share_pct[k_sorted >= 28].sum()),
        ),
    )


def main() -> None:
    t0 = time.time()
    tasks = []
    for ntg in NTGS:
        tc = int(round(ntg * 100))
        for arch_code, arch_lbl in ARCHS:
            for sd in SEEDS:
                rn = f"fr_{arch_code}_t{tc:02d}_s{sd}"
                sr3 = PROD / "runs" / rn / f"{rn}.sr3"
                assert sr3.exists(), f"Missing {sr3}"
                tasks.append((rn, ntg, arch_lbl, sd, str(sr3)))

    results = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for fut in as_completed([ex.submit(extract_one_run, t) for t in tasks]):
            results.append(fut.result())

    results.sort(key=lambda r: (r["ntg"], ARCHS.index((r["run_name"].split("_")[1], r["label"])), r["seed"]))

    ref_days = results[0]["sp_days"]
    for r in results[1:]:
        assert len(r["sp_days"]) == len(ref_days) and np.allclose(r["sp_days"], ref_days, atol=1e-5)

    df_audit = pd.DataFrame([r["audit"] for r in results])
    df_audit.to_csv(OUT / "fig08_48runs_inventory_audit.csv", index=False)

    store = {
        "sp_days": ref_days,
        "sp_years": ref_days / 365.25,
        "core_k": np.arange(45, dtype=int),
        "core_depth_center_m": 2000.0 - np.arange(45, dtype=float),
        "perf_gem_K": np.arange(18, 33, dtype=int),
        "perf_depth_center_m": 2000.0 - (np.arange(18, 33, dtype=float) - 3.0),
    }

    group_summary = []
    global_max_mean_kt = 0.0
    for ntg in NTGS:
        tc = int(round(ntg * 100))
        for arch_code, arch_lbl in ARCHS:
            grp = [r for r in results if np.isclose(r["ntg"], ntg) and r["label"] == arch_lbl]
            assert len(grp) == 8
            stack_td = np.stack([r["core_free_layer_kt"] for r in grp], axis=0)
            stack_sh = np.stack([r["layer_share_pct"] for r in grp], axis=0)

            mean_td = stack_td.mean(axis=0)
            med_td = np.median(stack_td, axis=0)
            mean_sh = stack_sh.mean(axis=0)
            sd_sh = stack_sh.std(axis=0, ddof=1)
            assert abs(float(mean_sh.sum()) - 100.0) < 1e-6

            key = f"t{tc:02d}_{arch_lbl}"
            store[f"{key}_mean_td_kt"] = mean_td.astype(np.float64)
            store[f"{key}_med_td_kt"] = med_td.astype(np.float64)
            store[f"{key}_all_td_kt"] = stack_td.astype(np.float32)
            store[f"{key}_mean_entry_pct"] = mean_sh.astype(np.float64)
            store[f"{key}_sd_entry_pct"] = sd_sh.astype(np.float64)
            store[f"{key}_all_entry_pct"] = stack_sh.astype(np.float64)

            global_max_mean_kt = max(global_max_mean_kt, float(mean_td.max()))
            idx20 = int(np.argmin(np.abs(ref_days - 7305.0)))
            group_summary.append(dict(
                ntg=ntg,
                label=arch_lbl,
                max_layer_mean_kt=round(float(mean_td.max()), 4),
                y20_core_free_mean_kt=round(float(mean_td[idx20].sum()), 3),
                y120_core_free_mean_kt=round(float(mean_td[-1].sum()), 3),
                y20_upper5m_res_kt=round(float(mean_td[idx20, 40:45].sum()), 3),
                y120_upper5m_res_kt=round(float(mean_td[-1, 40:45].sum()), 3),
                y120_top_k44_kt=round(float(mean_td[-1, 44]), 3),
                entry_upper5m_mean_pct=round(float(mean_sh[10:15].sum()), 2),
                entry_upper5m_med_pct=round(float(np.median(stack_sh[:, 10:15].sum(axis=1))), 2),
                max_bar_mean_pct=round(float(mean_sh.max()), 2),
            ))

    np.savez_compressed(OUT / "fig08_timedepth_48runs.npz", **store)
    pd.DataFrame(group_summary).to_csv(OUT / "fig08_6groups_summary.csv", index=False)

    summary_info = dict(
        elapsed_s=round(time.time() - t0, 2),
        n_runs=len(results),
        n_sp_steps=len(ref_days),
        well_injected_kt_range=[round(float(df_audit["well_y120_kt"].min()), 6),
                                round(float(df_audit["well_y120_kt"].max()), 6)],
        max_abs_closure_err_y20_pct=round(float(df_audit["closure_err_y20_pct"].abs().max()), 6),
        max_abs_closure_err_y120_pct=round(float(df_audit["closure_err_y120_pct"].abs().max()), 6),
        max_layer_vol_closure_rel_err=float(df_audit["layer_vol_closure_rel_err"].max()),
        max_other_free_kg=float(df_audit["max_other_free_kg"].max()),
        max_other_diss_kg=float(df_audit["max_other_diss_kg"].max()),
        min_cell_dfree_kg=round(float(df_audit["min_cell_dfree_kg"].min()), 6),
        max_noncore_y120_kt=round(float(df_audit["noncore_y120_kt"].abs().max()), 6),
        global_max_group_mean_layer_kt=round(global_max_mean_kt, 4),
    )
    (OUT / "fig08_audit_summary.json").write_text(json.dumps(summary_info, indent=2), encoding="utf-8")
    print(json.dumps(summary_info, indent=2))


if __name__ == "__main__":
    main()
