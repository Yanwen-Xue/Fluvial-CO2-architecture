# -*- coding: utf-8 -*-
"""S2 (Capillary Pressure + Carlson-Land Hysteresis) Formal Pilot (4 cases, seed 2101)
Deck Builder, Parallel Runner (4 x 8 cores = 32 cores), and 6-Point Verification Auditor.

Frozen T1 Configuration (approved 2026-12-25):
  - Capillary pressure mapping: *SGT col 4 (Pcog = Pg - Pw), *SWT col 4 (Pcow = 0) -> PRES === Pw.
  - Entry treatment: Init-A (Pcog(Sg=0) = Pe), preserving exact 21 baseline *SWT & *SGT nodes.
  - Initial condition: *SWOC 0.999 (100% identical to formal 240-run baseline).
  - Hysteresis: *HYS_MODEL *CARLSON + per-RPT *HYSKRG *LAND *LANDC (1.80, 2.10, 3.50, 5.00).
  - Entry pressures: RPT 1 (sand) 6.5 kPa, RPT 2 (levee) 35 kPa, RPT 3 (mudstone+buf) 400 kPa,
                     RPT 4 (caprock/underburden) 2500 kPa (capped at 9500 kPa < GEM 10,000 kPa limit).
  - All geology, petrophysics, well controls (FR 5000 sm3/d, 30 MPa BHP cap, *REPEAT),
    1 km closed buffer, and CPR-AMG *PRECC 1.0e-6 solver strictly identical to prod_2000m_v1_20261223.

Pilot cases (part of the formal 32-run S2 matrix, saved under sensitivity/s2_pc_hys/):
  1. s2_fr_poor_t31_s2101  (NTG 0.31, Ribbon, Seed 2101)
  2. s2_fr_good_t31_s2101  (NTG 0.31, Sheet,  Seed 2101)
  3. s2_fr_poor_t40_s2101  (NTG 0.40, Ribbon, Seed 2101)
  4. s2_fr_good_t40_s2101  (NTG 0.40, Sheet,  Seed 2101)

Does NOT launch the remaining 28 runs and does NOT modify any formal baseline files.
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
S2_ROOT = SENS_ROOT / "s2_pc_hys"
DECKS_DIR = S2_ROOT / "decks"
RUNS_DIR = S2_ROOT / "runs"
RES_DIR = SENS_ROOT / "results"
DECKS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

MASTER_240_CSV = Path(__file__).resolve().parents[2] / "data/baseline/master_240.csv"

FACIES_SPECS = [
    dict(rpt_id=1, name="Channel sand", pe_kpa=6.5, lam=2.0, sw_irr_pc=0.15, se_min_pc=0.04, pc_cap_kpa=9500.0, land_C=1.80),
    dict(rpt_id=2, name="Levee / siltstone", pe_kpa=35.0, lam=1.5, sw_irr_pc=0.25, se_min_pc=0.05, pc_cap_kpa=9500.0, land_C=2.10),
    dict(rpt_id=3, name="Floodplain mudstone & buffer", pe_kpa=400.0, lam=1.0, sw_irr_pc=0.40, se_min_pc=0.05, pc_cap_kpa=9500.0, land_C=3.50),
    dict(rpt_id=4, name="Caprock / underburden seal", pe_kpa=2500.0, lam=1.0, sw_irr_pc=0.50, se_min_pc=0.05, pc_cap_kpa=9500.0, land_C=5.00),
]

PILOT_CASES = [
    ("poor", "Ribbon", 31, 2101),
    ("good", "Sheet",  31, 2101),
    ("poor", "Ribbon", 40, 2101),
    ("good", "Sheet",  40, 2101),
]


def grab_base_tables() -> tuple[np.ndarray, np.ndarray]:
    ref_deck = PROD_ROOT / "decks" / "fr_poor_t40_s2101.dat"
    lines = ref_deck.read_text(encoding="ascii").splitlines()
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
    assert len(out["*SWT"]) == 21 and len(out["*SGT"]) == 21
    return out["*SWT"], out["*SGT"]


def brooks_corey_pc(sw: np.ndarray, spec: dict) -> np.ndarray:
    sw = np.asarray(sw, dtype=float)
    pe = float(spec["pe_kpa"])
    lam = float(spec["lam"])
    sw_irr = float(spec["sw_irr_pc"])
    se_min = float(spec["se_min_pc"])
    pc_cap = float(spec["pc_cap_kpa"])
    se = np.clip((sw - sw_irr) / (1.0 - sw_irr), se_min, 1.0)
    return np.minimum(pe * (se ** (-1.0 / lam)), pc_cap)


def build_t1_rockfluid_section(swt_base: np.ndarray, sgt_base: np.ndarray) -> str:
    """Frozen T1 *ROCKFLUID block: *HYS_MODEL *CARLSON + 4 *RPTs with *SGT Pcog (Init-A, 21 nodes)."""
    lines = ["*ROCKFLUID", "*HYS_MODEL *CARLSON"]
    for sp in FACIES_SPECS:
        rid = sp["rpt_id"]
        c_val = sp["land_C"]
        swt = swt_base.copy()
        swt[:, 3] = 0.0
        sgt = sgt_base.copy()
        sgt[:, 3] = brooks_corey_pc(1.0 - sgt[:, 0], sp)
        assert np.all(np.diff(sgt[:, 3]) >= -1e-9), f"Non-monotonic Pcog in RPT {rid}"
        assert float(sgt[:, 3].max()) < 10000.0, f"Pcog >= 10,000 kPa in RPT {rid}"

        swt_txt = "\n".join(f"{r[0]:.6f}  {r[1]:.6f}  {r[2]:.6f}  {r[3]:.4f}" for r in swt)
        sgt_txt = "\n".join(f"{r[0]:.6f}  {r[1]:.6f}  {r[2]:.6f}  {r[3]:.4f}" for r in sgt)
        lines.append(
            f"*RPT {rid} *DRAINAGE\n*SWT\n{swt_txt}\n*SGT\n{sgt_txt}\n"
            f"*KROIL *STONE2 *SWSG\n*HYSKRG *LAND *LANDC {c_val:.3f}"
        )
    return "\n".join(lines)


def build_rtype_3d(fac_core: np.ndarray) -> np.ndarray:
    assert fac_core.shape == (C.NCORE, C.NCORE, C.CORE_NZ)
    uniq = set(int(x) for x in np.unique(fac_core))
    assert not (uniq - C.ALL_VALID_FACIES_CODES), f"Bad facies: {uniq - C.ALL_VALID_FACIES_CODES}"

    rtype = np.full((C.NF, C.NF, C.NZ), 3, dtype=np.int32)
    for k in C.SEAL_K_INDICES:
        rtype[:, :, k] = 4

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


def quarter_dates(y0: int, y1: int) -> list[str]:
    out, y, m = [], y0, 4
    while (y, m) <= (y1, 1):
        out.append(f"*DATE {y} {m} 1")
        m += 3
        if m > 12:
            m -= 12
            y += 1
    return out


def build_s2_fr_deck(arch: str, tc: int, seed: int, swt_base: np.ndarray, sgt_base: np.ndarray) -> tuple[str, Path, np.ndarray]:
    tag = f"{arch}_t{tc:02d}_s{seed}"
    case_id = f"s2_fr_{tag}"
    npz_path = PROD_ROOT / "models_final_120" / f"prod2000m_v1_{tag}.npz"
    assert npz_path.exists(), f"Missing formal model: {npz_path}"

    d = np.load(npz_path)
    fac = d["fac"]
    cp = d["poro"].astype(np.float64)
    ck = d["kh"].astype(np.float64)
    ckv = d["kv"].astype(np.float64)
    assert np.allclose(ckv, ck * C.KV_KH_RATIO, rtol=1e-5)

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
    di = np.concatenate([C.BUF_W, np.full(C.NCORE, C.CORE_DX), C.BUF_W[::-1]])
    dj = di.copy()
    rf_section = build_t1_rockfluid_section(swt_base, sgt_base)
    perfs = "".join(f"  {C.CMG_WI} {C.CMG_WJ} {k} 1.0 OPEN\n" for k in range(C.CMG_PERF_K1, C.CMG_PERF_K2 + 1))

    dates = quarter_dates(C.INJ_START_YEAR, C.INJ_END_YEAR)
    dates += [f"*SHUTIN '{C.WELL_NAME}'"]
    dates += quarter_dates(C.INJ_END_YEAR, C.INJ_END_YEAR + 10)
    dates += [f"*DATE {y} 1 1" for y in range(C.INJ_END_YEAR + 11, C.SIM_END_YEAR + 1)]

    dat_path = DECKS_DIR / f"{case_id}.dat"
    if not dat_path.exists():
        with open(dat_path, "w", encoding="ascii") as fp:
            fp.write(f"""*RESULTS *SIMULATOR *GEM
*TITLE1 'S2_PC_HYS FR {tag} T1'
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
*OUTSRF *GRID *PRES *PCG *SG *SW *KRG *SGHYS *SGRHYS *IHYKRG *CO2-INV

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
*SWOC 0.999

{C.SOLVER_NUMERICAL_BLOCK}
*RUN
*DATE {C.INJ_START_YEAR} 1 1
*AIMWELL *WELLNN
*WELLINIT *ITER
*WELL '{C.WELL_NAME}'
*INJECTOR '{C.WELL_NAME}'
*INCOMP *SOLVENT 1.0 0.0
*OPERATE *MAX *STG {C.FR_MAX_STG_SM3D:.1f} *CONT *REPEAT
*OPERATE *MAX *BHP {C.FR_MAX_BHP_KPA:.1f} *CONT *REPEAT
*GEOMETRY *K 0.0762 0.37 1.0 0.0
*DTWELL 0.01
*PERF *GEOA '{C.WELL_NAME}'
{perfs}{chr(10).join(dates)}
*STOP
""")
        txt = dat_path.read_text(encoding="ascii")
        assert "0.000100" in txt and "0.000010" in txt
        assert "*HYS_MODEL *CARLSON" in txt and "*HYSKRG *LAND *LANDC 5.000" in txt
        assert "*COMBINATIVE *ON" in txt and "*PRECC 1.0e-6" in txt and "*NORTH 100" in txt
        assert "*OPERATE *MAX *STG 5000.0 *CONT *REPEAT" in txt
    return case_id, dat_path, rtype


def run_one_gem(case_id: str, dat_path: Path, nthreads: int = 8) -> dict:
    rdir = RUNS_DIR / case_id
    rdir.mkdir(parents=True, exist_ok=True)
    out_p = rdir / f"{case_id}.out"
    sr3_p = rdir / f"{case_id}.sr3"
    if sr3_p.exists() and out_p.exists() and "STOP GEM" in out_p.read_text(errors="ignore")[-1500:]:
        return dict(case_id=case_id, returncode=0, wall_s=0.0, skipped=True)

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(C.GEM_EXE), "-f", str(dat_path), "-wd", str(rdir), "-parasol", str(nthreads)],
        capture_output=True, text=True,
    )
    dt_s = time.perf_counter() - t0
    return dict(case_id=case_id, returncode=proc.returncode, wall_s=round(dt_s, 1), skipped=False,
                stdout_tail=proc.stdout[-500:], stderr_tail=proc.stderr[-500:])


def parse_out_stats(out_path: Path) -> dict:
    txt = out_path.read_text(errors="ignore")
    stats = dict(timesteps=None, newton_iters=None, solver_iters=None,
                 timestep_cuts=0, solver_failures=0, warnings=None, errors=None,
                 out_mbe_pct=None, elapsed_s=None)
    for pat, key, tp in [
        (r"Total number of time steps:\s*(\d+)", "timesteps", int),
        (r"Total number of Newton cycles:\s*(\d+)", "newton_iters", int),
        (r"Total number of solver iterations:\s*(\d+)", "solver_iters", int),
        (r"Total number of time step cuts:\s*(\d+)", "timestep_cuts", int),
        (r"Total number of solver failures:\s*(\d+)", "solver_failures", int),
        (r"(\d+)\s+Warning messages\.\s+(\d+)\s+Error messages\.", "warn_err", int),
        (r"Material Balance Error;[^\n:]*:\s*([+-]?\d+\.\d+(?:[eEdD][+-]?\d+)?)\s*%", "out_mbe_pct", float),
        (r"Elapsed second\(s\):\s*([0-9.]+)", "elapsed_s", float),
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


def audit_one_pilot(arch: str, arch_lbl: str, tc: int, seed: int, rtype_3d: np.ndarray,
                    df_master: pd.DataFrame) -> tuple[dict, list[dict]]:
    tag = f"{arch}_t{tc:02d}_s{seed}"
    case_id = f"s2_fr_{tag}"
    rdir = RUNS_DIR / case_id
    sr3_p = rdir / f"{case_id}.sr3"
    out_p = rdir / f"{case_id}.out"
    st = parse_out_stats(out_p)

    # Spatial masks (Fortran order matching SR3 1D arrays)
    shape = (C.NF, C.NF, C.NZ)
    core_mask_3d = np.zeros(shape, dtype=bool)
    core_mask_3d[C.CORE_I0:C.CORE_I1, C.CORE_I0:C.CORE_I1, C.CORE_K0:C.CORE_K1] = True
    buf_mask_3d = np.zeros(shape, dtype=bool)
    buf_mask_3d[:, :, C.CORE_K0:C.CORE_K1] = True
    buf_mask_3d &= ~core_mask_3d
    cap_mask_3d = np.zeros(shape, dtype=bool)
    cap_mask_3d[:, :, C.CORE_K1:C.NZ] = True
    und_mask_3d = np.zeros(shape, dtype=bool)
    und_mask_3d[:, :, 0:C.CORE_K0] = True

    rtype_flat = rtype_3d.ravel(order="F")
    buf_flat = buf_mask_3d.ravel(order="F")
    cap_flat = cap_mask_3d.ravel(order="F")

    # Match baseline row in master_240.csv
    bm = df_master[(df_master["mode"] == "fr") & (df_master["arch"] == arch) &
                   (np.isclose(df_master["target_ntg"], tc / 100.0)) & (df_master["seed"] == seed)]
    assert len(bm) == 1, f"Expected 1 baseline row for {tag}, got {len(bm)}"
    brow = bm.iloc[0]

    rpt_rows = []
    with h5py.File(sr3_p, "r") as hf:
        mt = hf["General/MasterTimeTable"]
        dmap = {int(i): float(d) for i, d in zip(mt["Index"][:], mt["Offset in days"][:])}

        # Well time series
        wvars = [v.decode() for v in hf["TimeSeries/WELLS/Variables"][:]]
        wdata = hf["TimeSeries/WELLS/Data"][:, :, 0]
        w_tidx = hf["TimeSeries/WELLS/Timesteps"][:]
        wdays = np.array([dmap[int(i)] for i in w_tidx], dtype=float)
        bhp_kpa = wdata[:, wvars.index("BHP")]
        gascmass_kg = wdata[:, wvars.index("GASCMASSC(1)")]

        peak_bhp_mpa = float(bhp_kpa.max()) / 1000.0
        hit_bhp_cap = bool(bhp_kpa.max() >= 29990.0)
        idx_w20 = int(np.argmin(np.abs(wdays - 7305.0)))
        idx_w120 = int(np.argmin(np.abs(wdays - 43829.0)))
        inj_y20_kg = float(gascmass_kg[idx_w20])
        inj_y120_kg = float(gascmass_kg[idx_w120])

        sp = hf["SpatialProperties"]
        steps = sorted([k for k in sp.keys() if k.isdigit()], key=int)
        sp_days = np.array([dmap[int(k)] for k in steps], dtype=float)
        idx_s0 = 0
        idx_s20 = int(np.argmin(np.abs(sp_days - 7305.0)))
        idx_s120 = int(np.argmin(np.abs(sp_days - 43829.0)))
        assert abs(sp_days[idx_s20] - 7305.0) <= 1.5
        assert abs(sp_days[idx_s120] - 43829.0) <= 1.5

        g0 = sp[steps[idx_s0]]
        scrt0 = np.asarray(g0["INVCO2SCRT"][:], dtype=np.float64)
        trpd0 = np.asarray(g0["INVCO2TRPD"][:], dtype=np.float64)
        solb0 = np.asarray(g0["INVCO2SOLB"][:], dtype=np.float64)

        # Scan all 211 timesteps for first arrival at k39 & k44 (Sg >= 0.05) and max buffer SG
        t_hit39 = np.nan
        t_hit44 = np.nan
        max_buf_sg_all = 0.0
        max_buf_cells_05 = 0
        min_cap_sw_all = 1.0
        max_cap_sg_all = 0.0

        for si, sk in enumerate(steps):
            yr = sp_days[si] / 365.25
            g = sp[sk]
            sg_1d = np.asarray(g["SG"][:], dtype=np.float64)
            sg_3d = sg_1d.reshape(shape, order="F")
            core_sg = sg_3d[C.CORE_I0:C.CORE_I1, C.CORE_I0:C.CORE_I1, C.CORE_K0:C.CORE_K1]
            if np.isnan(t_hit39) and (core_sg[:, :, 39] >= 0.05).any():
                t_hit39 = yr
            if np.isnan(t_hit44) and (core_sg[:, :, 44] >= 0.05).any():
                t_hit44 = yr

            b_sg = sg_1d[buf_flat]
            if b_sg.max() > max_buf_sg_all:
                max_buf_sg_all = float(b_sg.max())
            bc05 = int((b_sg >= 0.05).sum())
            if bc05 > max_buf_cells_05:
                max_buf_cells_05 = bc05

            c_sg = sg_1d[cap_flat]
            if c_sg.max() > max_cap_sg_all:
                max_cap_sg_all = float(c_sg.max())
            c_sw = 1.0 - c_sg
            if c_sw.min() < min_cap_sw_all:
                min_cap_sw_all = float(c_sw.min())

        # Detailed 20 yr & 120 yr audits
        snap = {}
        for lbl, sidx, inj_kg in [("y20", idx_s20, inj_y20_kg), ("y120", idx_s120, inj_y120_kg)]:
            g = sp[steps[sidx]]
            sg_1d = np.asarray(g["SG"][:], dtype=np.float64)
            sw_1d = np.asarray(g["SW"][:], dtype=np.float64)
            pcg_1d = np.asarray(g["PCOG"][:], dtype=np.float64)
            sgh_1d = np.asarray(g["SGHYS"][:], dtype=np.float64)
            sgr_1d = np.asarray(g["SGRHYS"][:], dtype=np.float64)
            ihy_1d = np.asarray(g["IHYKRG"][:], dtype=np.float64)
            scrt = np.asarray(g["INVCO2SCRT"][:], dtype=np.float64)
            trpd = np.asarray(g["INVCO2TRPD"][:], dtype=np.float64)
            solb = np.asarray(g["INVCO2SOLB"][:], dtype=np.float64)

            # Verify no double-counting: cellwise trpd <= scrt + 1e-6
            max_trpd_minus_scrt = float((trpd - scrt).max())

            dfree = float((scrt - scrt0).sum())
            dtrpd = float((trpd - trpd0).sum())
            ddiss = float((solb - solb0).sum())
            clos_err_kg = (dfree + ddiss) - inj_kg
            clos_err_pct = 100.0 * clos_err_kg / max(inj_kg, 1e-9)

            sg_3d = sg_1d.reshape(shape, order="F")
            core_sg = sg_3d[C.CORE_I0:C.CORE_I1, C.CORE_I0:C.CORE_I1, C.CORE_K0:C.CORE_K1]
            # Plume height above perf top (core k=29 -> climb = max_k - 29, capped >= 0)
            k_any = np.where((core_sg >= 0.05).any(axis=(0, 1)))[0]
            climb_m = float(max(0, int(k_any.max()) - 29)) if k_any.size else 0.0
            ac_km2 = float((core_sg[:, :, 44] >= 0.05).sum()) * 100.0 / 1e6
            aproj_km2 = float((core_sg >= 0.05).any(axis=2).sum()) * 100.0 / 1e6

            cap_scrt_kg = float((scrt[cap_flat] - scrt0[cap_flat]).sum())
            buf_scrt_kg = float((scrt[buf_flat] - scrt0[buf_flat]).sum())

            snap[lbl] = dict(
                inj_kt=inj_kg / 1e6,
                dfree_kt=dfree / 1e6,
                dtrpd_kt=dtrpd / 1e6,
                ddiss_kt=ddiss / 1e6,
                trpd_frac_of_free_pct=100.0 * dtrpd / max(dfree, 1e-9),
                clos_err_kg=clos_err_kg,
                clos_err_pct=clos_err_pct,
                max_trpd_minus_scrt_kg=max_trpd_minus_scrt,
                climb_m=climb_m,
                ac_km2=ac_km2,
                aproj_km2=aproj_km2,
                cap_scrt_kg=cap_scrt_kg,
                buf_scrt_kg=buf_scrt_kg,
                cap_min_sw=float(sw_1d[cap_flat].min()),
                cap_max_pcog=float(pcg_1d[cap_flat].max()),
            )

            for rid, rname in [(1, "Channel sand"), (2, "Levee/silt"), (3, "Mudstone+buffer"), (4, "Caprock+underburden")]:
                m = (rtype_flat == rid)
                sg_r = sg_1d[m]
                sw_r = sw_1d[m]
                pcg_r = pcg_1d[m]
                ihy_r = (ihy_1d[m] > 0.5) & (sgr_1d[m] > 0.002)
                rpt_rows.append(dict(
                    case_id=case_id, time_lbl=lbl, rpt_id=rid, rpt_name=rname,
                    n_cells=int(m.sum()),
                    cells_sg_ge_05=int((sg_r >= 0.05).sum()),
                    sg_max=round(float(sg_r.max()), 5),
                    sw_min=round(float(sw_r.min()), 5),
                    pcog_min_kPa=round(float(pcg_r.min()), 2),
                    pcog_max_kPa=round(float(pcg_r.max()), 2),
                    cells_active_hys=int(ihy_r.sum()),
                    sghys_max=round(float(sgh_1d[m].max()), 5),
                    sgrhys_max=round(float(sgr_1d[m].max()), 5),
                    dfree_kt=round(float((scrt[m] - scrt0[m]).sum()) / 1e6, 4),
                    dtrpd_kt=round(float((trpd[m] - trpd0[m]).sum()) / 1e6, 4),
                ))

    row = dict(
        case_id=case_id,
        ntg=tc / 100.0,
        arch=arch_lbl,
        seed=seed,
        elapsed_s=st["elapsed_s"],
        timesteps=st["timesteps"],
        newton_iters=st["newton_iters"],
        timestep_cuts=st["timestep_cuts"],
        solver_failures=st["solver_failures"],
        out_mbe_pct=st["out_mbe_pct"],
        warnings=st["warnings"],
        errors=st["errors"],
        # 2. Well control & BHP
        peak_bhp_MPa=round(peak_bhp_mpa, 3),
        base_peak_bhp_MPa=round(float(brow["bhp_max_inj_kPa"]) / 1000.0, 3),
        hit_bhp_30MPa_cap=hit_bhp_cap,
        inj_y20_kt=round(snap["y20"]["inj_kt"], 4),
        # 1 & 4. Mass closure & trapping (no double-counting)
        y20_dfree_kt=round(snap["y20"]["dfree_kt"], 4),
        y20_dtrpd_kt=round(snap["y20"]["dtrpd_kt"], 4),
        y20_ddiss_kt=round(snap["y20"]["ddiss_kt"], 4),
        y20_clos_err_pct=round(snap["y20"]["clos_err_pct"], 6),
        y120_dfree_kt=round(snap["y120"]["dfree_kt"], 4),
        y120_dtrpd_kt=round(snap["y120"]["dtrpd_kt"], 4),
        y120_trpd_pct_of_free=round(snap["y120"]["trpd_frac_of_free_pct"], 2),
        y120_ddiss_kt=round(snap["y120"]["ddiss_kt"], 4),
        y120_clos_err_pct=round(snap["y120"]["clos_err_pct"], 6),
        max_trpd_minus_scrt_kg=round(max(snap["y20"]["max_trpd_minus_scrt_kg"], snap["y120"]["max_trpd_minus_scrt_kg"]), 6),
        # 5. Caprock & buffer integrity
        cap_min_sw_all=round(min_cap_sw_all, 6),
        cap_max_sg_all=round(max_cap_sg_all, 6),
        cap_y120_scrt_kg=round(snap["y120"]["cap_scrt_kg"], 3),
        buf_max_sg_all=round(max_buf_sg_all, 6),
        buf_max_cells_sg05=max_buf_cells_05,
        buf_y120_scrt_kg=round(snap["y120"]["buf_scrt_kg"], 3),
        # 6. Plume comparison vs formal baseline
        s2_climb_y20_m=snap["y20"]["climb_m"],
        base_climb_y20_m=float(brow["climb_y20_m"]),
        s2_t_hit39_yr=round(t_hit39, 2) if np.isfinite(t_hit39) else np.nan,
        base_t_hit39_yr=round(float(brow["t_core_k39_yr"]), 2) if pd.notna(brow["t_core_k39_yr"]) else np.nan,
        s2_t_hit44_yr=round(t_hit44, 2) if np.isfinite(t_hit44) else np.nan,
        base_t_hit44_yr=round(float(brow["t_core_k44_yr"]), 2) if pd.notna(brow["t_core_k44_yr"]) else np.nan,
        s2_ac_y120_km2=round(snap["y120"]["ac_km2"], 5),
        base_ac_y120_km2=round(float(brow["y120_ac_km2"]), 5),
        s2_aproj_y120_km2=round(snap["y120"]["aproj_km2"], 5),
        base_aproj_y120_km2=round(float(brow["y120_f2_km2"]), 5),
    )
    return row, rpt_rows


def main() -> None:
    swt_base, sgt_base = grab_base_tables()
    df_master = pd.read_csv(MASTER_240_CSV)

    deck_info = []
    for arch, arch_lbl, tc, seed in PILOT_CASES:
        cid, dp, rtype = build_s2_fr_deck(arch, tc, seed, swt_base, sgt_base)
        deck_info.append((arch, arch_lbl, tc, seed, cid, dp, rtype))
        print(f"Prepared frozen T1 deck: {dp.name}")

    print("Launching 4 parallel S2 pilot GEM simulations (4 x 8 cores = 32 cores) ...")
    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(run_one_gem, cid, dp, 8): cid for _, _, _, _, cid, dp, _ in deck_info}
        for fut in as_completed(futs):
            r = fut.result()
            tag_sk = " (cached)" if r["skipped"] else ""
            print(f"  Completed {r['case_id']}{tag_sk} in {r['wall_s']} s (rc={r['returncode']})")
            if r["returncode"] != 0:
                print("STDOUT:", r["stdout_tail"])
                print("STDERR:", r["stderr_tail"])
                raise RuntimeError(f"GEM failed on {r['case_id']}")
    print(f"All 4 pilot runs completed in {time.perf_counter() - t_all:.1f} s.")

    audit_rows = []
    rpt_all = []
    for arch, arch_lbl, tc, seed, cid, dp, rtype in deck_info:
        row, rrows = audit_one_pilot(arch, arch_lbl, tc, seed, rtype, df_master)
        audit_rows.append(row)
        rpt_all.extend(rrows)

    df_audit = pd.DataFrame(audit_rows)
    df_rpt = pd.DataFrame(rpt_all)
    df_audit.to_csv(RES_DIR / "s2_pilot4_audit.csv", index=False)
    df_rpt.to_csv(RES_DIR / "s2_pilot4_by_rpt.csv", index=False)

    print("\n=== S2 PILOT 4 NUMERICAL VERIFICATION ===")
    c1 = ["case_id", "elapsed_s", "timesteps", "newton_iters", "timestep_cuts", "solver_failures",
          "out_mbe_pct", "peak_bhp_MPa", "base_peak_bhp_MPa", "inj_y20_kt",
          "y20_clos_err_pct", "y120_clos_err_pct", "y120_dtrpd_kt", "y120_trpd_pct_of_free"]
    print(df_audit[c1].to_string(index=False))

    print("\n=== S2 PILOT 4 PHYSICAL & BASELINE COMPARISON ===")
    c2 = ["case_id", "cap_min_sw_all", "buf_max_sg_all", "buf_max_cells_sg05",
          "s2_climb_y20_m", "base_climb_y20_m", "s2_t_hit39_yr", "base_t_hit39_yr",
          "s2_t_hit44_yr", "base_t_hit44_yr", "s2_ac_y120_km2", "base_ac_y120_km2"]
    print(df_audit[c2].to_string(index=False))


if __name__ == "__main__":
    main()
