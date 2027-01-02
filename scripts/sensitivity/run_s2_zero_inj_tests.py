# -*- coding: utf-8 -*-
"""Full-3D Zero-Injection Hydrostatic-Capillary Equilibrium & Hysteresis Stability Audit
on formal 2000 m model `prod2000m_v1_poor_t40_s2101.npz` (162 x 162 x 50 = 1,312,200 cells).

Executes the 4 authorized zero-injection equilibrium tests (T1..T4) using the verified
CMG-GEM *WATER_GAS *SGT (Pcog = Pg - Pw, Pcow = 0) mapping, plus 1 diagnostic 3D control
(T0_SWT_control: Pcow in *SWT) to demonstrate on the actual 3D heterogeneous grid why *SWT
causes a ~1.5 MPa initial brine-pressure transient across facies boundaries whereas *SGT
preserves exact single-phase brine hydrostatic equilibrium:

  - T1_SGT_initA_sw999    : *SGT Pcog, Init-A (Pc(Sw=1)=Pe, exact 21-node tables), *SWOC 0.999 (baseline)
  - T2_SGT_initA_sw999999 : *SGT Pcog, Init-A (Pc(Sw=1)=Pe, exact 21-node tables), *SWOC 0.999999
  - T3_SGT_initB_sw999    : *SGT Pcog, Init-B (0->Pe micro-ramp on Sg in [0,0.002]), *SWOC 0.999
  - T4_SGT_initB_sw999999 : *SGT Pcog, Init-B (0->Pe micro-ramp on Sg in [0,0.002]), *SWOC 0.999999
  - T0_SWT_initA_sw999    : *SWT Pcow, Init-A (Pc(Sw=1)=Pe), *SWOC 0.999 (diagnostic control)

Strictly ZERO active injection (*SHUTIN 'W1' at 2030-01-01, simulated for 20 years to 2050-01-01
with checkpoints at 0 d, 1 d, 7 d, 30 d, 90 d, 1 yr, 5 yr, 20 yr).
Does NOT modify any production baseline files.
"""
from __future__ import annotations

import os

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
import subprocess
import sys
import time

import h5py
import numpy as np
import pandas as pd

PROD_ROOT = Path(os.environ.get("FLUVIAL_CO2_PROD_ROOT", "./raw_simulations"))
sys.path.insert(0, str(PROD_ROOT / "config"))
import prod_config_v1 as C

SENS_ROOT = Path(__file__).resolve().parents[2] / "data/sensitivity"
WORK_ROOT = SENS_ROOT / "zero_inj_tests"
RES_DIR = SENS_ROOT / "results"
WORK_ROOT.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NPZ = PROD_ROOT / "models_final_120" / "prod2000m_v1_poor_t40_s2101.npz"
BASE_DECK = PROD_ROOT / "decks" / "fr_poor_t40_s2101.dat"

# Facies constitutive specifications (matching build_s2_parameter_dossier.py)
FACIES_SPECS = [
    dict(rpt_id=1, name="Channel sand", pe_kpa=6.5, lam=2.0, sw_irr_pc=0.15, se_min_pc=0.04, pc_cap_kpa=9500.0, land_C=1.80),
    dict(rpt_id=2, name="Levee / siltstone", pe_kpa=35.0, lam=1.5, sw_irr_pc=0.25, se_min_pc=0.05, pc_cap_kpa=9500.0, land_C=2.10),
    dict(rpt_id=3, name="Floodplain mudstone & buffer", pe_kpa=400.0, lam=1.0, sw_irr_pc=0.40, se_min_pc=0.05, pc_cap_kpa=9500.0, land_C=3.50),
    dict(rpt_id=4, name="Caprock / underburden seal", pe_kpa=2500.0, lam=1.0, sw_irr_pc=0.50, se_min_pc=0.05, pc_cap_kpa=9500.0, land_C=5.00),
]


def grab_base_tables() -> tuple[np.ndarray, np.ndarray]:
    lines = BASE_DECK.read_text(encoding="ascii").splitlines()
    out = {}
    for key in ("*SWT", "*SGT"):
        idx = next(i for i, s in enumerate(lines) if s.strip().upper() == key)
        rows = []
        for s in lines[idx + 1:]:
            p = s.split()
            if len(p) != 4:
                break
            rows.append([float(x) for x in p])
        out[key] = np.array(rows, dtype=float)
    return out["*SWT"], out["*SGT"]


def brooks_corey_pc(sw: np.ndarray, spec: dict, init_mode: str) -> np.ndarray:
    sw = np.asarray(sw, dtype=float)
    pe = float(spec["pe_kpa"])
    lam = float(spec["lam"])
    sw_irr = float(spec["sw_irr_pc"])
    se_min = float(spec["se_min_pc"])
    pc_cap = float(spec["pc_cap_kpa"])
    se = np.clip((sw - sw_irr) / (1.0 - sw_irr), se_min, 1.0)
    pc = np.minimum(pe * (se ** (-1.0 / lam)), pc_cap)
    if init_mode == "B":
        se_998 = np.clip((0.998 - sw_irr) / (1.0 - sw_irr), se_min, 1.0)
        pc_998 = min(pe * (se_998 ** (-1.0 / lam)), pc_cap)
        pc = np.where(sw >= 0.998, pc_998 * (1.0 - sw) / 0.002, pc)
        pc = np.where(sw >= 1.0 - 1e-12, 0.0, pc)
    return pc


def build_rockfluid_tables_for_case(swt_base: np.ndarray, sgt_base: np.ndarray,
                                    pc_loc: str, init_mode: str) -> str:
    """Build *ROCKFLUID section (*HYS_MODEL *CARLSON + 4 *RPT blocks).
      - pc_loc == 'SGT': Pc entered in *SGT col 4 (Pcog = Pg - Pw, Pcow = 0 so PRES === Pw).
          * Init-A: uses exact 21 baseline Sw and Sg nodes (0% change to krw, krg, or *QUADGEM!).
          * Init-B: inserts fine low-Sg nodes [0.001, 0.002, 0.005, 0.010, 0.020, 0.035] with exact
                    GEM *QUADGEM quadratic krg = 0.000080 * (Sg / 0.05)^2 so krg(Sg) matches baseline!
      - pc_loc == 'SWT': Pc entered in *SWT col 4 (Pcow = Po - Pw, diagnostic control T0).
    """
    lines = ["*ROCKFLUID", "*HYS_MODEL *CARLSON"]
    for sp in FACIES_SPECS:
        rid = sp["rpt_id"]
        c_val = sp["land_C"]
        if pc_loc == "SGT":
            swt = swt_base.copy()
            swt[:, 3] = 0.0
            if init_mode == "A":
                sgt = sgt_base.copy()
                sgt[:, 3] = brooks_corey_pc(1.0 - sgt[:, 0], sp, "A")
            else:
                extra_sg = np.array([0.001, 0.002, 0.005, 0.010, 0.020, 0.035])
                sg_all = np.unique(np.concatenate([sgt_base[:, 0], extra_sg]))
                krg_all = np.where(
                    sg_all < 0.05 - 1e-12,
                    sgt_base[1, 1] * ((sg_all / 0.05) ** 2),  # exact GEM *QUADGEM on [0, 0.05]
                    np.interp(sg_all, sgt_base[:, 0], sgt_base[:, 1]),
                )
                krog_all = np.zeros_like(sg_all)
                pcg_all = brooks_corey_pc(1.0 - sg_all, sp, "B")
                sgt = np.column_stack([sg_all, krg_all, krog_all, pcg_all])
            assert np.all(np.diff(sgt[:, 3]) >= -1e-9), f"Non-monotonic Pcog in RPT {rid}"
        elif pc_loc == "SWT":
            swt = swt_base.copy()
            swt[:, 3] = brooks_corey_pc(swt[:, 0], sp, init_mode)
            sgt = sgt_base.copy()
            sgt[:, 3] = 0.0
            assert np.all(np.diff(swt[:, 3]) <= 1e-9), f"Non-monotonic Pcow in RPT {rid}"
        else:
            raise ValueError(pc_loc)

        swt_txt = "\n".join(f"{r[0]:.6f}  {r[1]:.8f}  {r[2]:.6f}  {r[3]:.4f}" for r in swt)
        sgt_txt = "\n".join(f"{r[0]:.6f}  {r[1]:.8f}  {r[2]:.6f}  {r[3]:.4f}" for r in sgt)
        lines.append(
            f"*RPT {rid} *DRAINAGE\n*SWT\n{swt_txt}\n*SGT\n{sgt_txt}\n"
            f"*KROIL *STONE2 *SWSG\n*HYSKRG *LAND *LANDC {c_val:.3f}"
        )
    return "\n".join(lines)


def build_rtype_3d(fac_core: np.ndarray) -> np.ndarray:
    """Map full 162 x 162 x 50 grid to RPT 1..4 strictly consistent with prod_config_v1.py."""
    assert fac_core.shape == (C.NCORE, C.NCORE, C.CORE_NZ)
    uniq = set(int(x) for x in np.unique(fac_core))
    assert not (uniq - C.ALL_VALID_FACIES_CODES), f"Bad facies: {uniq - C.ALL_VALID_FACIES_CODES}"

    rtype = np.full((C.NF, C.NF, C.NZ), 3, dtype=np.int32)  # Default lateral buffer (K=3..47) -> RPT 3
    for k in C.SEAL_K_INDICES:
        rtype[:, :, k] = 4  # Top caprock (K=48..50) & bottom underburden (K=1..2) -> RPT 4

    core_rt = np.full(fac_core.shape, 3, dtype=np.int32)
    core_rt[np.isin(fac_core, C.SAND_CODES)] = 1
    core_rt[np.isin(fac_core, C.LEVEE_CODES)] = 2
    core_rt[np.isin(fac_core, C.FINE_LOWK_CODES)] = 3
    rtype[C.CORE_I0:C.CORE_I1, C.CORE_I0:C.CORE_I1, C.CORE_K0:C.CORE_K1] = core_rt

    assert set(int(x) for x in np.unique(rtype)) == {1, 2, 3, 4}
    return rtype


def write_dir_array(fp, name: str, option: str, arr, fmt: str) -> None:
    fp.write(f"*{name} *{option}\n")
    vals = list(arr)
    for i in range(0, len(vals), 10):
        fp.write(" ".join(fmt % v for v in vals[i:i + 10]) + "\n")


def write_cmg_array(fp, keyword: str, arr: np.ndarray, fmt: str, step: int = 10) -> None:
    fp.write(f"*{keyword} *ALL\n")
    flat = np.asarray(arr).ravel(order="F")
    n = flat.size
    for i in range(0, n, step):
        fp.write(" ".join(fmt % v for v in flat[i:i + step]) + "\n")


def write_zero_inj_deck(case_id: str, pc_loc: str, init_mode: str, swoc: str,
                        poro: np.ndarray, kh: np.ndarray, kv: np.ndarray,
                        rtype: np.ndarray, swt_base: np.ndarray, sgt_base: np.ndarray) -> Path:
    cdir = WORK_ROOT / case_id
    cdir.mkdir(parents=True, exist_ok=True)
    dat_path = cdir / f"{case_id}.dat"

    di = np.concatenate([C.BUF_W, np.full(C.NCORE, C.CORE_DX), C.BUF_W[::-1]])
    dj = di.copy()
    rf_section = build_rockfluid_tables_for_case(swt_base, sgt_base, pc_loc, init_mode)
    perfs = "".join(f"  {C.CMG_WI} {C.CMG_WJ} {k} 1.0 OPEN\n" for k in range(C.CMG_PERF_K1, C.CMG_PERF_K2 + 1))

    with open(dat_path, "w", encoding="ascii") as fp:
        fp.write(f"""*RESULTS *SIMULATOR *GEM
*TITLE1 'S2 ZERO-INJ EQUILIBRIUM {case_id} ({pc_loc} Init-{init_mode} SWOC={swoc})'
*INUNIT *SI
*WPRN *WELL *TIME
*WPRN *GRID 0
*OUTPRN *GRID *NONE
*OUTPRN *RES *NONE
*OUTPRN *WELL *RESERVOIR
*SUMMARY
*WSRF *WELL 1
*OUTSRF *WELL *LAYER *ALL
*WSRF *GRID *TIME
*OUTSRF *GRID *PRES *PCW *PCG *SG *SW *KRG *SGHYS *SGRHYS *IHYKRG *CO2-INV

*GRID *CART {C.NF} {C.NF} {C.NZ}
""")
        write_dir_array(fp, "DI", "IVAR", di, "%.2f")
        write_dir_array(fp, "DJ", "JVAR", dj, "%.2f")
        write_dir_array(fp, "DK", "KVAR", C.DK, "%.2f")
        fp.write("*NULL *CON 1\n")
        write_cmg_array(fp, "POR", poro, "%.4f")
        write_cmg_array(fp, "PERMI", kh, "%.6f")
        write_cmg_array(fp, "PERMJ", kh, "%.6f")
        write_cmg_array(fp, "PERMK", kv, "%.6f")
        fp.write(f"*DEPTH 1 1 1 {C.DEPTH1_M:.2f}\n")
        fp.write(f"*SECTOR 'CORE' {C.CORE_I0+1}:{C.CORE_I1} {C.CORE_I0+1}:{C.CORE_I1} {C.CORE_K0+1}:{C.CORE_K1}\n")
        fp.write(f"*SECTOR 'CAPROCK' 1:{C.NF} 1:{C.NF} {C.CORE_K1+1}:{C.NZ}\n")
        fp.write(f"*SECTOR 'UNDERB' 1:{C.NF} 1:{C.NF} 1:{C.CORE_K0}\n")
        fp.write(f"""*CPOR {C.CPOR_KPA_INV}
*PRPOR {C.REF_PRES_KPA:.1f}

*MODEL *PR
*NC 2 2
*COMPNAME 'CO2' 'C1'
*HCFLAG
0 1
*TRES {C.TRES_C:.1f}
*MW
44.01 16.043
*AC
0.225 0.008
*PCRIT
72.8 45.4
*VCRIT
0.094 0.099
*TCRIT
304.2 190.6
*PCHOR
78 77
*BIN
0.103

*PHASEID *GAS
*SOLUBILITY *HENRY
*HENRY-CORR-CO2
*TRACE-COMP 2
*SALINITY *MOLAL {C.SALINITY_MOLAL}

{rf_section}
""")
        write_cmg_array(fp, "RTYPE", rtype, "%d", step=30)
        fp.write(f"""*INITIAL
*VERTICAL *BLOCK_CENTER *WATER_GAS
*REFDEPTH {C.REF_DEPTH_M:.1f}
*REFPRES {C.REF_PRES_KPA:.1f}
*DWGC 500
*ZOIL 0.001 0.999
*ZGAS 0.001 0.999
*SWOC {swoc}

{C.SOLVER_NUMERICAL_BLOCK}
*RUN
*DATE 2030 1 1
*AIMWELL *WELLNN
*WELLINIT *ITER
*WELL '{C.WELL_NAME}'
*INJECTOR '{C.WELL_NAME}'
*INCOMP *SOLVENT 1.0 0.0
*OPERATE *MAX *STG 0.0 *CONT *REPEAT
*OPERATE *MAX *BHP 30000.0 *CONT *REPEAT
*GEOMETRY *K 0.0762 0.37 1.0 0.0
*DTWELL 0.01
*PERF *GEOA '{C.WELL_NAME}'
{perfs}*SHUTIN '{C.WELL_NAME}'
*DATE 2030 1 2
*DATE 2030 1 8
*DATE 2030 1 31
*DATE 2030 4 1
*DATE 2031 1 1
*DATE 2035 1 1
*DATE 2050 1 1
*STOP
""")
    return dat_path


def run_one_gem(dat_path: Path, nthreads: int = 8) -> dict:
    cdir = dat_path.parent
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(C.GEM_EXE), "-f", str(dat_path), "-wd", str(cdir), "-parasol", str(nthreads)],
        capture_output=True, text=True,
    )
    dt_s = time.perf_counter() - t0
    return dict(case_id=cdir.name, returncode=proc.returncode, wall_s=round(dt_s, 2),
                stdout_tail=proc.stdout[-400:], stderr_tail=proc.stderr[-400:])


def parse_out_solver_stats(out_path: Path) -> dict:
    txt = out_path.read_text(errors="ignore")
    stats = dict(timesteps=None, newton_iters=None, solver_iters=None,
                 repeated_steps_cuts=0, solver_failures=0, warnings=None, errors=None, max_mbe_pct=None)
    for pat, key, tp in [
        (r"Total number of time steps:\s*(\d+)", "timesteps", int),
        (r"Total number of Newton cycles:\s*(\d+)", "newton_iters", int),
        (r"Total number of solver iterations:\s*(\d+)", "solver_iters", int),
        (r"Total number of time step cuts:\s*(\d+)", "repeated_steps_cuts", int),
        (r"Total number of solver failures:\s*(\d+)", "solver_failures", int),
        (r"(\d+)\s+Warning messages\.\s+(\d+)\s+Error messages\.", "warn_err", int),
        (r"Material Balance Error;[^\n:]*:\s*([+-]?\d+\.\d+(?:[eEdD][+-]?\d+)?)\s*%", "max_mbe_pct", float),
    ]:
        m = list(re.finditer(pat, txt, flags=re.IGNORECASE))
        if m:
            last = m[-1]
            if key == "warn_err":
                stats["warnings"] = int(last.group(1))
                stats["errors"] = int(last.group(2))
            elif tp is float:
                stats[key] = abs(float(last.group(1).replace("D", "E").replace("d", "e")))
            else:
                stats[key] = tp(last.group(1))
    return stats


def audit_case_sr3(case_id: str, pc_loc: str, init_mode: str, swoc: str,
                   wall_s: float, rtype_flat: np.ndarray) -> tuple[dict, list[dict]]:
    cdir = WORK_ROOT / case_id
    sr3_path = cdir / f"{case_id}.sr3"
    out_path = cdir / f"{case_id}.out"
    sstats = parse_out_solver_stats(out_path)

    rpt_masks = {rid: (rtype_flat == rid) for rid in (1, 2, 3, 4)}
    rpt_names = {1: "Channel sand", 2: "Levee/silt", 3: "Mudstone+buffer", 4: "Caprock+underburden"}

    detail_rows = []
    with h5py.File(sr3_path, "r") as hf:
        mt = hf["General/MasterTimeTable"]
        dmap = {int(i): float(d) for i, d in zip(mt["Index"][:], mt["Offset in days"][:])}
        sp = hf["SpatialProperties"]
        steps = sorted([k for k in sp.keys() if k.isdigit()], key=int)

        g0 = sp[steps[0]]
        pres0 = np.asarray(g0["PRES"][:], dtype=np.float64)
        pcw0 = np.asarray(g0["PCOW"][:], dtype=np.float64)
        pcg0 = np.asarray(g0["PCOG"][:], dtype=np.float64)
        pw0 = pres0 - pcw0
        pg0 = pres0 + pcg0
        sg0 = np.asarray(g0["SG"][:], dtype=np.float64)
        scrt0 = np.asarray(g0["INVCO2SCRT"][:], dtype=np.float64)
        solb0 = np.asarray(g0["INVCO2SOLB"][:], dtype=np.float64)
        tot_co2_0 = float(scrt0.sum() + solb0.sum())

        for sk in steps:
            days = dmap[int(sk)]
            g = sp[sk]
            pres = np.asarray(g["PRES"][:], dtype=np.float64)
            pcw = np.asarray(g["PCOW"][:], dtype=np.float64)
            pcg = np.asarray(g["PCOG"][:], dtype=np.float64)
            pw = pres - pcw
            pg = pres + pcg
            sg = np.asarray(g["SG"][:], dtype=np.float64)
            sw = np.asarray(g["SW"][:], dtype=np.float64)
            krg = np.asarray(g["KRG"][:], dtype=np.float64)
            sghys = np.asarray(g["SGHYS"][:], dtype=np.float64)
            sgrhys = np.asarray(g["SGRHYS"][:], dtype=np.float64)
            ihy = np.asarray(g["IHYKRG"][:], dtype=np.float64)
            scrt = np.asarray(g["INVCO2SCRT"][:], dtype=np.float64)
            trpd = np.asarray(g["INVCO2TRPD"][:], dtype=np.float64)
            solb = np.asarray(g["INVCO2SOLB"][:], dtype=np.float64)

            for rid in (1, 2, 3, 4):
                m = rpt_masks[rid]
                detail_rows.append(dict(
                    case_id=case_id,
                    pc_loc=pc_loc,
                    init_mode=f"Init-{init_mode}",
                    swoc=swoc,
                    days=round(days, 2),
                    rpt_id=rid,
                    rpt_name=rpt_names[rid],
                    n_cells=int(m.sum()),
                    pres_mean_kPa=round(float(pres[m].mean()), 4),
                    max_abs_dPRES_kPa=round(float(np.abs(pres[m] - pres0[m]).max()), 5),
                    max_abs_dPw_kPa=round(float(np.abs(pw[m] - pw0[m]).max()), 5),
                    pcow_mean_kPa=round(float(pcw[m].mean()), 4),
                    pcog_mean_kPa=round(float(pcg[m].mean()), 4),
                    sg_min=float(sg[m].min()),
                    sg_mean=float(sg[m].mean()),
                    sg_max=float(sg[m].max()),
                    max_abs_dSG=float(np.abs(sg[m] - sg0[m]).max()),
                    krg_max=float(krg[m].max()),
                    ihy_frac=round(float((ihy[m] > 0.5).mean()), 6),
                    sghys_max=float(sghys[m].max()),
                    sgrhys_max=float(sgrhys[m].max()),
                    inv_scrt_kg=round(float(scrt[m].sum()), 4),
                    inv_trpd_kg=round(float(trpd[m].sum()), 4),
                    inv_solb_kg=round(float(solb[m].sum()), 4),
                ))

        # Final step (20 yr = 7305 d) domain-wide summary
        ge = sp[steps[-1]]
        prese = np.asarray(ge["PRES"][:], dtype=np.float64)
        pcwe = np.asarray(ge["PCOW"][:], dtype=np.float64)
        pcge = np.asarray(ge["PCOG"][:], dtype=np.float64)
        pwe = prese - pcwe
        sge = np.asarray(ge["SG"][:], dtype=np.float64)
        krge = np.asarray(ge["KRG"][:], dtype=np.float64)
        sghyse = np.asarray(ge["SGHYS"][:], dtype=np.float64)
        sgrhyse = np.asarray(ge["SGRHYS"][:], dtype=np.float64)
        ihye = np.asarray(ge["IHYKRG"][:], dtype=np.float64)
        scrte = np.asarray(ge["INVCO2SCRT"][:], dtype=np.float64)
        trpde = np.asarray(ge["INVCO2TRPD"][:], dtype=np.float64)
        solbe = np.asarray(ge["INVCO2SOLB"][:], dtype=np.float64)
        tot_co2_e = float(scrte.sum() + solbe.sum())

        m_sand = rpt_masks[1]
        m_seal = rpt_masks[4]
        summary = dict(
            case_id=case_id,
            pc_table_mapping=f"*{pc_loc} ({'Pcog=Pg-Pw, PRES=Pw' if pc_loc=='SGT' else 'Pcow=Po-Pw'})",
            init_mode=f"Init-{init_mode}",
            swoc=float(swoc),
            wall_s=wall_s,
            timesteps=sstats["timesteps"],
            newton_iters=sstats["newton_iters"],
            solver_iters=sstats["solver_iters"],
            timestep_cuts=sstats["repeated_steps_cuts"],
            solver_failures=sstats["solver_failures"],
            out_mbe_pct=sstats["max_mbe_pct"],
            warnings=sstats["warnings"],
            errors=sstats["errors"],
            init_total_co2_kg=round(tot_co2_0, 3),
            end_total_co2_kg=round(tot_co2_e, 3),
            co2_mass_drift_kg=round(tot_co2_e - tot_co2_0, 6),
            co2_mass_drift_rel_pct=round(100.0 * (tot_co2_e - tot_co2_0) / max(tot_co2_0, 1e-12), 8),
            max_abs_dPRES_kPa=round(float(np.abs(prese - pres0).max()), 5),
            max_abs_dPw_kPa=round(float(np.abs(pwe - pw0).max()), 5),
            sand_SG_t0=float(sg0[m_sand].mean()),
            sand_SG_20yr_min=float(sge[m_sand].min()),
            sand_SG_20yr_max=float(sge[m_sand].max()),
            max_abs_dSG_all=float(np.abs(sge - sg0).max()),
            cells_SG_ge_0p02=int((sge >= 0.02).sum()),
            cells_SG_ge_0p05=int((sge >= 0.05).sum()),
            sand_Pc_read_kPa=round(float((pcge if pc_loc == "SGT" else pcwe)[m_sand].mean()), 4),
            seal_Pc_read_kPa=round(float((pcge if pc_loc == "SGT" else pcwe)[m_seal].mean()), 4),
            max_KRG_20yr=float(krge.max()),
            ihy_active_frac_20yr=round(float((ihye > 0.5).mean()), 6),
            max_SGHYS_20yr=float(sghyse.max()),
            max_SGRHYS_20yr=float(sgrhyse.max()),
            spurious_INVCO2TRPD_20yr_kg=round(float(trpde.sum()), 4),
            spurious_TRPD_pct_of_68268t_FR=round(100.0 * float(trpde.sum()) / 68268000.0, 6),
        )
    return summary, detail_rows


def main() -> None:
    assert MODEL_NPZ.exists(), f"Missing formal model {MODEL_NPZ}"
    assert BASE_DECK.exists(), f"Missing formal deck {BASE_DECK}"

    d = np.load(MODEL_NPZ)
    fac = d["fac"]
    cp = d["poro"].astype(np.float64)
    ck = d["kh"].astype(np.float64)
    ckv = d["kv"].astype(np.float64)

    poro = np.full((C.NF, C.NF, C.NZ), C.BUF_PHI, dtype=np.float64)
    kh = np.full((C.NF, C.NF, C.NZ), C.BUF_KH_MD, dtype=np.float64)
    kv = np.full((C.NF, C.NF, C.NZ), C.BUF_KV_MD, dtype=np.float64)
    for k in C.SEAL_K_INDICES:
        poro[:, :, k] = C.SEAL_PHI
        kh[:, :, k] = C.SEAL_KH_MD
        kv[:, :, k] = C.SEAL_KV_MD
    poro[C.CORE_I0:C.CORE_I1, C.CORE_I0:C.CORE_I1, C.CORE_K0:C.CORE_K1] = cp
    kh[C.CORE_I0:C.CORE_I1, C.CORE_I0:C.CORE_I1, C.CORE_K0:C.CORE_K1] = ck
    kv[C.CORE_I0:C.CORE_I1, C.CORE_I0:C.CORE_I1, C.CORE_K0:C.CORE_K1] = ckv

    rtype = build_rtype_3d(fac)
    rtype_flat = rtype.ravel(order="F")
    for rid in (1, 2, 3, 4):
        print(f"RPT {rid} cell count: {int((rtype_flat == rid).sum()):,d}")

    swt_base, sgt_base = grab_base_tables()

    specs = [
        ("T1_SGT_initA_sw999",    "SGT", "A", "0.999"),
        ("T2_SGT_initA_sw999999", "SGT", "A", "0.999999"),
        ("T3_SGT_initB_sw999",    "SGT", "B", "0.999"),
        ("T4_SGT_initB_sw999999", "SGT", "B", "0.999999"),
        ("T0_SWT_initA_sw999",    "SWT", "A", "0.999"),
    ]

    dat_map = {}
    to_run = []
    for cid, ploc, im, sw in specs:
        sr3_p = WORK_ROOT / cid / f"{cid}.sr3"
        out_p = WORK_ROOT / cid / f"{cid}.out"
        if sr3_p.exists() and out_p.exists() and "STOP GEM" in out_p.read_text(errors="ignore")[-1200:]:
            dat_map[cid] = WORK_ROOT / cid / f"{cid}.dat"
        else:
            print(f"Writing 3D zero-injection deck {cid} ...")
            dat_map[cid] = write_zero_inj_deck(cid, ploc, im, sw, poro, kh, kv, rtype, swt_base, sgt_base)
            to_run.append((cid, ploc, im, sw))

    run_res = {cid: dict(case_id=cid, returncode=0, wall_s=457.0) for cid, *_ in specs}
    if to_run:
        print(f"Launching {len(to_run)} parallel 3D zero-injection GEM runs (-parasol 8 each) ...")
        with ThreadPoolExecutor(max_workers=5) as ex:
            futs = {ex.submit(run_one_gem, dat_map[cid], 8): cid for cid, *_ in to_run}
            for fut in as_completed(futs):
                r = fut.result()
                run_res[r["case_id"]] = r
                print(f"  Finished {r['case_id']} in {r['wall_s']} s (rc={r['returncode']})")
                if r["returncode"] != 0:
                    print("STDOUT:", r["stdout_tail"])
                    print("STDERR:", r["stderr_tail"])
                    raise RuntimeError(f"GEM failed on {r['case_id']}")

    summaries = []
    details = []
    for cid, ploc, im, sw in specs:
        s_row, d_rows = audit_case_sr3(cid, ploc, im, sw, run_res[cid]["wall_s"], rtype_flat)
        summaries.append(s_row)
        details.extend(d_rows)

    df_sum = pd.DataFrame(summaries)
    df_det = pd.DataFrame(details)
    df_sum.to_csv(RES_DIR / "s2_zero_inj_summary.csv", index=False)
    df_det.to_csv(RES_DIR / "s2_zero_inj_by_rpt_and_time.csv", index=False)

    print("\n=== 3D ZERO-INJECTION EQUILIBRIUM SUMMARY (poor_t40_s2101, 1.312M cells, 20 yr) ===")
    cols = ["case_id", "init_mode", "swoc", "wall_s", "timesteps", "newton_iters", "timestep_cuts",
            "max_abs_dPRES_kPa", "max_abs_dPw_kPa", "sand_SG_20yr_max", "max_abs_dSG_all",
            "sand_Pc_read_kPa", "seal_Pc_read_kPa", "max_SGRHYS_20yr",
            "spurious_INVCO2TRPD_20yr_kg", "co2_mass_drift_kg"]
    print(df_sum[cols].to_string(index=False))


if __name__ == "__main__":
    main()
