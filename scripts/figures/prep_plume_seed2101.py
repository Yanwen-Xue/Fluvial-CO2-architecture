# -*- coding: utf-8 -*-
"""Extract and audit all 15 static models and 30 FR/FP SR3 runs for pre-registered seed 2101
(feeding Fig. 5 fixed-rate and Fig. 7 fixed-pressure plume matrices).

Reads ONLY from:
    <FLUVIAL_CO2_PROD_ROOT>
    data/baseline/
Writes ONLY to:
    data/figure_data/
"""
from __future__ import annotations

import os

from pathlib import Path
import json
import math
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

SEED = 2101
NTGS = [0.12, 0.24, 0.31, 0.40, 0.50]
ARCHS = [("poor", "Ribbon"), ("standard", "Standard"), ("good", "Sheet")]


def main() -> None:
    df_aud = pd.read_csv(PROD / "tables/prod_240_verified_audit.csv")
    df_man = pd.read_csv(RES / "models_relocated.csv").set_index("tag")
    df_lay = pd.read_csv(RES / "layer_gas_y20_240.csv").set_index("name")

    k_cols = [f"K{k}_sm3" for k in range(32, 17, -1)]
    xy_cent = (np.arange(150) - 75.0) * 10.0

    audit_rows = []
    arrays = {}
    global_max_sg = 0.0
    global_max_r = 0.0

    for arch_code, arch_lbl in ARCHS:
        for ntg in NTGS:
            tc = int(round(ntg * 100))
            tag = f"{arch_code}_t{tc:02d}_s{SEED}"
            npz_path = Path(df_man.loc[tag, "final_path"])
            with np.load(npz_path) as dm:
                fac = dm["fac"]
            assert fac.shape == (150, 150, 45)
            sand_xz = np.isin(fac[:, 75, :], [1, 2, 3, 5]).astype(np.uint8)
            arrays[f"sand_xz_{tag}"] = sand_xz

            for mode in ("fr", "fp"):
                run_name = f"{mode}_{tag}"
                sr3_path = PROD / "runs" / run_name / f"{run_name}.sr3"
                assert sr3_path.exists(), f"Missing {sr3_path}"
                aud_r = df_aud[df_aud["name"] == run_name].iloc[0]

                with h5py.File(sr3_path, "r") as hf:
                    mt = hf["General/MasterTimeTable"]
                    dmap = {int(i): float(d) for i, d in zip(mt["Index"][:], mt["Offset in days"][:])}
                    sp = hf["SpatialProperties"]
                    ks = sorted([k for k in sp.keys() if k.isdigit()], key=int)
                    days = np.array([dmap[int(k)] for k in ks], dtype=np.float64)

                    i20 = int(np.argmin(np.abs(days - 7305.0)))
                    i120 = len(ks) - 1
                    sk20, k20, d20 = ks[i20], int(ks[i20]), float(days[i20])
                    sk120, k120, d120 = ks[i120], int(ks[i120]), float(days[i120])

                    sg20 = np.asarray(sp[sk20]["SG"][:], dtype=np.float64).reshape((162, 162, 50), order="F")[6:156, 6:156, 2:47]
                    sg120 = np.asarray(sp[sk120]["SG"][:], dtype=np.float64).reshape((162, 162, 50), order="F")[6:156, 6:156, 2:47]

                plan20 = sg20.max(axis=2)
                plan120 = sg120.max(axis=2)
                sec20 = sg20[:, 75, :]
                sec120 = sg120[:, 75, :]

                f2_20_calc = float((plan20 >= 0.05).sum()) * 100.0 / 1e6
                f2_120_calc = float((plan120 >= 0.05).sum()) * 100.0 / 1e6
                ac_120_calc = float((sg120[:, :, 44] >= 0.05).sum()) * 100.0 / 1e6
                assert abs(f2_20_calc - float(aud_r["y20_f2_km2"])) < 1e-6
                assert abs(f2_120_calc - float(aud_r["y120_f2_km2"])) < 1e-6
                assert abs(ac_120_calc - float(aud_r["y120_ac_km2"])) < 1e-6

                global_max_sg = max(global_max_sg, float(plan120.max()), float(sec120.max()))
                for p_arr in (plan20, plan120):
                    occ = np.where(p_arr >= 0.05)
                    if len(occ[0]):
                        rx = max(abs(xy_cent[occ[0].min()]), abs(xy_cent[occ[0].max()])) + 5.0
                        ry = max(abs(xy_cent[occ[1].min()]), abs(xy_cent[occ[1].max()])) + 5.0
                        global_max_r = max(global_max_r, float(rx), float(ry))

                arrays[f"plan20_{run_name}"] = plan20.astype(np.float32)
                arrays[f"plan120_{run_name}"] = plan120.astype(np.float32)
                arrays[f"sec20_{run_name}"] = sec20.astype(np.float32)
                arrays[f"sec120_{run_name}"] = sec120.astype(np.float32)

                lay_r = df_lay.loc[run_name]
                vols = np.array([float(lay_r[kc]) for kc in k_cols], dtype=np.float64)
                pcts = 100.0 * vols / float(lay_r["well_vol_y20_sm3"])
                assert abs(pcts.sum() - 100.0) < 1e-6
                if mode == "fr":
                    arrays[f"layer_pct_{run_name}"] = pcts.astype(np.float32)

                audit_rows.append(dict(
                    mode=mode, target_ntg=ntg, label=arch_lbl, tag=tag, run_name=run_name,
                    npz_file=npz_path.name, sr3_file=sr3_path.name,
                    idx_y20=k20, day_y20=d20, idx_y120=k120, day_y120=d120,
                    f2_y20_km2=f2_20_calc, f2_y120_km2=f2_120_calc, ac_y120_km2=ac_120_calc,
                    max_sg_y120=float(sg120.max()),
                ))

    shared_vmax = round(math.ceil(global_max_sg * 20.0) / 20.0, 2)
    np.savez_compressed(OUT / "v4_seed2101_fields.npz", **arrays)
    pd.DataFrame(audit_rows).to_csv(OUT / "seed2101_mapping_audit.csv", index=False)
    (OUT / "v4_scale_meta.json").write_text(json.dumps(dict(
        seed=SEED,
        global_max_sg=round(global_max_sg, 4),
        shared_sg_vmax=shared_vmax,
        global_max_plume_halfspan_m=global_max_r,
    ), indent=2), encoding="utf-8")
    print(f"Prepared seed-2101 plume fields (shared_sg_vmax={shared_vmax}).")


if __name__ == "__main__":
    main()
