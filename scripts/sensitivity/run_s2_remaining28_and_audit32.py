# -*- coding: utf-8 -*-
"""Formal S2 (Capillary Pressure + Carlson-Land Hysteresis) Full 32-Run Executor & Paired Auditor.

- Keeps the 4 completed `s2101` pilot runs untouched (skips completed Normal Termination runs).
- Builds the remaining 28 frozen-T1 decks (`s2102..s2108`, NTG 0.31 & 0.40, Ribbon & Sheet, FR)
  with 100% identical physics, petrophysics, well controls, 1 km closed buffer, and CPR-AMG solver.
- Executes all 28 remaining runs simultaneously in 1 wave using 28 disjoint pinned 8-core slots
  (28 x 8 = 224 physical cores across Processor Groups >= 1; Group 0 stays 100% free).
- Automatically executes the complete 32-run paired Baseline vs S2 analysis and QC audit upon
  completion:
    1. First-30-day peak BHP (bhp_max30_MPa) + full-injection peak BHP (bhp_max_inj_MPa).
    2. 20 yr & 120 yr residual trapped CO2 mass (kt) and share of non-dissolved CO2 (%).
    3. Seed-by-seed paired comparison (s2101..s2108) across all 32 realizations + 4-group medians.
    4. Full QC: outer buffer Sg, caprock min Sw, 20 yr & 120 yr mass closure, BHP-limit switching,
       MBE%, timestep cuts, and solver failures.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as ct
from ctypes import wintypes as wt
import datetime
import msvcrt
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time

import h5py
import numpy as np
import pandas as pd
import win32event as we
import win32process as wp

for _v in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "8"
os.environ["OMP_DYNAMIC"] = "FALSE"

PROD_ROOT = Path(r"F:\paper2\connectivity_study\03_production_2000m_v1\prod_2000m_v1_20261223")
sys.path.insert(0, str(PROD_ROOT / "config"))
import prod_config_v1 as C

SENS_ROOT = Path(r"F:\paper2\manuscript_new\sensitivity")
S2_ROOT = SENS_ROOT / "s2_pc_hys"
DECKS_DIR = S2_ROOT / "decks"
RUNS_DIR = S2_ROOT / "runs"
RES_DIR = SENS_ROOT / "results"
DECKS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

MASTER_240_CSV = Path(r"F:\paper2\manuscript_new\analysis\results\master_240.csv")

MAX_WORKERS = 28
CORES_PER_JOB = 8  # 28 x 8 = 224 pinned physical cores on Groups >= 1 (Group 0 free)

FACIES_SPECS = [
    dict(rpt_id=1, name="Channel sand", pe_kpa=6.5, lam=2.0, sw_irr_pc=0.15, se_min_pc=0.04, pc_cap_kpa=9500.0, land_C=1.80),
    dict(rpt_id=2, name="Levee / siltstone", pe_kpa=35.0, lam=1.5, sw_irr_pc=0.25, se_min_pc=0.05, pc_cap_kpa=9500.0, land_C=2.10),
    dict(rpt_id=3, name="Floodplain mudstone & buffer", pe_kpa=400.0, lam=1.0, sw_irr_pc=0.40, se_min_pc=0.05, pc_cap_kpa=9500.0, land_C=3.50),
    dict(rpt_id=4, name="Caprock / underburden seal", pe_kpa=2500.0, lam=1.0, sw_irr_pc=0.50, se_min_pc=0.05, pc_cap_kpa=9500.0, land_C=5.00),
]

ALL_32_CASES = [
    (arch, arch_lbl, tc, seed)
    for tc in (31, 40)
    for (arch, arch_lbl) in (("poor", "Ribbon"), ("good", "Sheet"))
    for seed in range(2101, 2109)
]

K = ct.WinDLL("kernel32", use_last_error=True)


class GROUP_AFFINITY(ct.Structure):
    _fields_ = [("Mask", ct.c_size_t), ("Group", ct.c_ushort), ("Reserved", ct.c_ushort * 3)]


K.GetThreadGroupAffinity.argtypes = [wt.HANDLE, ct.POINTER(GROUP_AFFINITY)]
K.SetThreadGroupAffinity.argtypes = [wt.HANDLE, ct.POINTER(GROUP_AFFINITY), ct.POINTER(GROUP_AFFINITY)]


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
    lines = ["*ROCKFLUID", "*HYS_MODEL *CARLSON"]
    for sp in FACIES_SPECS:
        rid = sp["rpt_id"]
        c_val = sp["land_C"]
        swt = swt_base.copy()
        swt[:, 3] = 0.0
        sgt = sgt_base.copy()
        sgt[:, 3] = brooks_corey_pc(1.0 - sgt[:, 0], sp)
        assert np.all(np.diff(sgt[:, 3]) >= -1e-9) and float(sgt[:, 3].max()) < 10000.0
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
    assert not (uniq - C.ALL_VALID_FACIES_CODES)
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


def build_one_deck_worker(args: tuple[str, int, int, str]) -> tuple[str, str]:
    arch, tc, seed, rf_section = args
    tag = f"{arch}_t{tc:02d}_s{seed}"
    case_id = f"s2_fr_{tag}"
    dat_path = DECKS_DIR / f"{case_id}.dat"
    if dat_path.exists():
        return case_id, "EXISTS"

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
    perfs = "".join(f"  {C.CMG_WI} {C.CMG_WJ} {k} 1.0 OPEN\n" for k in range(C.CMG_PERF_K1, C.CMG_PERF_K2 + 1))

    dates = quarter_dates(C.INJ_START_YEAR, C.INJ_END_YEAR)
    dates += [f"*SHUTIN '{C.WELL_NAME}'"]
    dates += quarter_dates(C.INJ_END_YEAR, C.INJ_END_YEAR + 10)
    dates += [f"*DATE {y} 1 1" for y in range(C.INJ_END_YEAR + 11, C.SIM_END_YEAR + 1)]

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
    return case_id, "BUILT"


def get_disjoint_slots(n_slots: int = MAX_WORKERS, cores_per_job: int = CORES_PER_JOB) -> list[tuple[int, int]]:
    size = wt.DWORD()
    K.GetLogicalProcessorInformationEx(0, None, ct.byref(size))
    buf = ct.create_string_buffer(size.value)
    assert K.GetLogicalProcessorInformationEx(0, buf, ct.byref(size))
    groups = {}
    off = 0
    while off < size.value:
        _, step = struct.unpack_from("II", buf, off)
        mask, grp = struct.unpack_from("QH", buf, off + 32)
        groups.setdefault(grp, []).append(mask & -mask)
        off += step
    slots = []
    for grp in sorted(g for g in groups if g >= 1):
        cores = sorted(set(groups[grp]))
        for i in range(len(cores) // cores_per_job):
            m = sum(cores[i * cores_per_job:(i + 1) * cores_per_job])
            assert m.bit_count() == cores_per_job
            slots.append((grp, m))
            if len(slots) == n_slots:
                return slots
    raise RuntimeError(f"Found only {len(slots)} disjoint slots in Groups >= 1")


def is_done(case_id: str) -> bool:
    cdir = RUNS_DIR / case_id
    out_f = cdir / f"{case_id}.out"
    sr3_f = cdir / f"{case_id}.sr3"
    if not (out_f.exists() and sr3_f.exists()):
        return False
    txt = out_f.read_text(encoding="latin-1", errors="ignore")[-2000:]
    return ("Normal Termination" in txt) or ("NORMAL TERMINATION" in txt) or ("End of simulation" in txt)


def spawn_pinned(case_id: str, slot: tuple[int, int]) -> dict:
    grp, mask = slot
    cdir = RUNS_DIR / case_id
    if cdir.exists():
        raise FileExistsError(f"Refusing to overwrite incomplete run directory: {cdir}")
    cdir.mkdir(parents=True, exist_ok=False)
    dat = cdir / f"{case_id}.dat"
    shutil.copyfile(DECKS_DIR / f"{case_id}.dat", dat)
    args = [str(C.GEM_EXE), "-f", dat.name, "-wd", str(cdir), "-parasol", str(CORES_PER_JOB), "-doms"]
    si = wp.STARTUPINFO()
    si.dwFlags = 0x100
    with open(os.devnull, "rb") as fin, (cdir / "console.txt").open("wb") as fout:
        for f in (fin, fout):
            os.set_handle_inheritable(msvcrt.get_osfhandle(f.fileno()), True)
        si.hStdInput = msvcrt.get_osfhandle(fin.fileno())
        si.hStdOutput = si.hStdError = msvcrt.get_osfhandle(fout.fileno())
        hp, ht, pid, _ = wp.CreateProcess(
            str(C.GEM_EXE), subprocess.list2cmdline(args), None, None, True,
            0x08000000 | 0x4, None, str(cdir), si
        )
    try:
        ga = GROUP_AFFINITY(Mask=mask, Group=grp)
        prev = GROUP_AFFINITY()
        assert K.SetThreadGroupAffinity(int(ht), ct.byref(ga), ct.byref(prev))
        if prev.Group == grp:
            wp.SetProcessAffinityMask(hp, mask)
        chk = GROUP_AFFINITY()
        assert K.GetThreadGroupAffinity(int(ht), ct.byref(chk))
        assert chk.Group == grp and chk.Mask == mask
        wp.ResumeThread(ht)
    except BaseException:
        wp.TerminateProcess(hp, 1)
        raise
    finally:
        ht.Close()
    print(f"  [{datetime.datetime.now().strftime('%H:%M:%S')}] START {case_id:<24s} pid={pid} grp={grp} mask={mask:#x}", flush=True)
    return dict(name=case_id, hp=hp, pid=pid, cdir=cdir, slot=slot, t0=time.time())


def parse_out_stats(out_path: Path) -> dict:
    txt = out_path.read_text(errors="ignore")
    stats = dict(timesteps=None, newton_iters=None, solver_iters=None,
                 timestep_cuts=0, solver_failures=0, warnings=None, errors=None,
                 out_mbe_pct=None, elapsed_s=None, bhp_switch_events=0)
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
    stats["bhp_switch_events"] = len(re.findall(r"switched to BHP|BHP constraint", txt, flags=re.IGNORECASE))
    return stats


def audit_one_case(arch: str, arch_lbl: str, tc: int, seed: int, df_master: pd.DataFrame) -> tuple[dict, list[dict]]:
    tag = f"{arch}_t{tc:02d}_s{seed}"
    case_id = f"s2_fr_{tag}"
    rdir = RUNS_DIR / case_id
    sr3_p = rdir / f"{case_id}.sr3"
    out_p = rdir / f"{case_id}.out"
    st = parse_out_stats(out_p)

    npz_p = PROD_ROOT / "models_final_120" / f"prod2000m_v1_{tag}.npz"
    rtype_3d = build_rtype_3d(np.load(npz_p)["fac"])

    shape = (C.NF, C.NF, C.NZ)
    core_mask_3d = np.zeros(shape, dtype=bool)
    core_mask_3d[C.CORE_I0:C.CORE_I1, C.CORE_I0:C.CORE_I1, C.CORE_K0:C.CORE_K1] = True
    buf_mask_3d = np.zeros(shape, dtype=bool)
    buf_mask_3d[:, :, C.CORE_K0:C.CORE_K1] = True
    buf_mask_3d &= ~core_mask_3d
    cap_mask_3d = np.zeros(shape, dtype=bool)
    cap_mask_3d[:, :, C.CORE_K1:C.NZ] = True

    rtype_flat = rtype_3d.ravel(order="F")
    buf_flat = buf_mask_3d.ravel(order="F")
    cap_flat = cap_mask_3d.ravel(order="F")

    bm = df_master[(df_master["mode"] == "fr") & (df_master["arch"] == arch) &
                   (np.isclose(df_master["target_ntg"], tc / 100.0)) & (df_master["seed"] == seed)]
    assert len(bm) == 1
    brow = bm.iloc[0]

    rpt_rows = []
    with h5py.File(sr3_p, "r") as hf:
        mt = hf["General/MasterTimeTable"]
        dmap = {int(i): float(d) for i, d in zip(mt["Index"][:], mt["Offset in days"][:])}

        wvars = [v.decode() for v in hf["TimeSeries/WELLS/Variables"][:]]
        wdata = hf["TimeSeries/WELLS/Data"][:, :, 0]
        w_tidx = hf["TimeSeries/WELLS/Timesteps"][:]
        wdays = np.array([dmap[int(i)] for i in w_tidx], dtype=float)
        bhp_kpa = wdata[:, wvars.index("BHP")]
        gascmass_kg = wdata[:, wvars.index("GASCMASSC(1)")]

        # First-30-day peak BHP (aligned with manuscript bhp_max30_MPa) & full-injection peak BHP
        m30 = (wdays > 0.0) & (wdays <= 30.0 + 1e-6)
        minj = (wdays > 0.0) & (wdays <= 7305.0 + 1e-6)
        bhp_max30_mpa = float(bhp_kpa[m30].max()) / 1000.0 if m30.any() else np.nan
        bhp_max_inj_mpa = float(bhp_kpa[minj].max()) / 1000.0
        hit_bhp_cap = bool(bhp_kpa[minj].max() >= 29990.0)
        # Estimate cumulative days at BHP cap (>= 29990 kPa)
        dt_w = np.diff(wdays, prepend=0.0)
        cum_bhp_ctrl_days = float(dt_w[minj & (bhp_kpa >= 29990.0)].sum())

        idx_w20 = int(np.argmin(np.abs(wdays - 7305.0)))
        idx_w120 = int(np.argmin(np.abs(wdays - 43829.0)))
        inj_y20_kg = float(gascmass_kg[idx_w20])
        inj_y120_kg = float(gascmass_kg[idx_w120])

        sp = hf["SpatialProperties"]
        steps = sorted([k for k in sp.keys() if k.isdigit()], key=int)
        sp_days = np.array([dmap[int(k)] for k in steps], dtype=float)
        idx_s20 = int(np.argmin(np.abs(sp_days - 7305.0)))
        idx_s120 = int(np.argmin(np.abs(sp_days - 43829.0)))
        assert abs(sp_days[idx_s20] - 7305.0) <= 1.5 and abs(sp_days[idx_s120] - 43829.0) <= 1.5

        g0 = sp[steps[0]]
        scrt0 = np.asarray(g0["INVCO2SCRT"][:], dtype=np.float64)
        trpd0 = np.asarray(g0["INVCO2TRPD"][:], dtype=np.float64)
        solb0 = np.asarray(g0["INVCO2SOLB"][:], dtype=np.float64)

        t_hit39 = np.nan
        t_hit44 = np.nan
        max_buf_sg_all = 0.0
        max_buf_cells_05 = 0
        min_cap_sw_all = 1.0
        max_cap_sg_all = 0.0

        for si, sk in enumerate(steps):
            yr = sp_days[si] / 365.25
            sg_1d = np.asarray(sp[sk]["SG"][:], dtype=np.float64)
            sg_3d = sg_1d.reshape(shape, order="F")
            core_sg = sg_3d[C.CORE_I0:C.CORE_I1, C.CORE_I0:C.CORE_I1, C.CORE_K0:C.CORE_K1]
            if np.isnan(t_hit39) and (core_sg[:, :, 39] >= 0.05).any():
                t_hit39 = yr
            if np.isnan(t_hit44) and (core_sg[:, :, 44] >= 0.05).any():
                t_hit44 = yr

            b_sg = sg_1d[buf_flat]
            bm_v = float(b_sg.max())
            if bm_v > max_buf_sg_all:
                max_buf_sg_all = bm_v
            bc05 = int((b_sg >= 0.05).sum())
            if bc05 > max_buf_cells_05:
                max_buf_cells_05 = bc05

            c_sg = sg_1d[cap_flat]
            cm_v = float(c_sg.max())
            if cm_v > max_cap_sg_all:
                max_cap_sg_all = cm_v
            c_sw_min = 1.0 - cm_v
            if c_sw_min < min_cap_sw_all:
                min_cap_sw_all = c_sw_min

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

            dfree = float((scrt - scrt0).sum())
            dtrpd = float((trpd - trpd0).sum())
            ddiss = float((solb - solb0).sum())
            clos_err_kg = (dfree + ddiss) - inj_kg
            clos_err_pct = 100.0 * clos_err_kg / max(inj_kg, 1e-9)

            sg_3d = sg_1d.reshape(shape, order="F")
            core_sg = sg_3d[C.CORE_I0:C.CORE_I1, C.CORE_I0:C.CORE_I1, C.CORE_K0:C.CORE_K1]
            k_any = np.where((core_sg >= 0.05).any(axis=(0, 1)))[0]
            climb_m = float(max(0, int(k_any.max()) - 29)) if k_any.size else 0.0
            ac_km2 = float((core_sg[:, :, 44] >= 0.05).sum()) * 100.0 / 1e6
            aproj_km2 = float((core_sg >= 0.05).any(axis=2).sum()) * 100.0 / 1e6

            snap[lbl] = dict(
                inj_kt=inj_kg / 1e6,
                dfree_kt=dfree / 1e6,
                dtrpd_kt=dtrpd / 1e6,
                ddiss_kt=ddiss / 1e6,
                trpd_pct_of_free=100.0 * dtrpd / max(dfree, 1e-9),
                clos_err_kg=clos_err_kg,
                clos_err_pct=clos_err_pct,
                max_trpd_minus_scrt_kg=float((trpd - scrt).max()),
                climb_m=climb_m,
                ac_km2=ac_km2,
                aproj_km2=aproj_km2,
            )

            for rid, rname in [(1, "Channel sand"), (2, "Levee/silt"), (3, "Mudstone+buffer"), (4, "Caprock+underburden")]:
                m = (rtype_flat == rid)
                sg_r = sg_1d[m]
                ihy_r = (ihy_1d[m] > 0.5) & (sgr_1d[m] > 0.002)
                rpt_rows.append(dict(
                    case_id=case_id, ntg=tc / 100.0, arch=arch_lbl, seed=seed,
                    time_lbl=lbl, rpt_id=rid, rpt_name=rname,
                    cells_sg_ge_05=int((sg_r >= 0.05).sum()),
                    sg_max=round(float(sg_r.max()), 5),
                    sw_min=round(float(sw_1d[m].min()), 5),
                    pcog_max_kPa=round(float(pcg_1d[m].max()), 2),
                    cells_active_hys=int(ihy_r.sum()),
                    sgrhys_max=round(float(sgr_1d[m].max()), 5),
                    dfree_kt=round(float((scrt[m] - scrt0[m]).sum()) / 1e6, 4),
                    dtrpd_kt=round(float((trpd[m] - trpd0[m]).sum()) / 1e6, 4),
                ))

    base_bhp30 = float(brow["bhp_max30_kPa"]) / 1000.0
    base_bhp_inj = float(brow["bhp_max_inj_kPa"]) / 1000.0
    base_climb20 = float(brow["climb_y20_m"])
    base_climb120 = float(brow["climb_y120_m"])
    base_t39 = float(brow["t_core_k39_yr"]) if pd.notna(brow["t_core_k39_yr"]) else np.nan
    base_t44 = float(brow["t_core_k44_yr"]) if pd.notna(brow["t_core_k44_yr"]) else np.nan
    base_ac120 = float(brow["y120_ac_km2"])
    base_aproj120 = float(brow["y120_f2_km2"])

    row = dict(
        case_id=case_id, ntg=tc / 100.0, arch=arch_lbl, seed=seed,
        perf_sand_m=float(brow["perf_sand_m"]),
        fnw_60=round(float(brow["fnw_60"]), 4),
        elapsed_h=round((st["elapsed_s"] or 0.0) / 3600.0, 2),
        timesteps=st["timesteps"], newton_iters=st["newton_iters"],
        timestep_cuts=st["timestep_cuts"], solver_failures=st["solver_failures"],
        out_mbe_pct=st["out_mbe_pct"], warnings=st["warnings"], errors=st["errors"],
        # 1. Early 30-day peak BHP & full-injection peak BHP
        s2_bhp_max30_MPa=round(bhp_max30_mpa, 5),
        base_bhp_max30_MPa=round(base_bhp30, 5),
        delta_bhp_max30_kPa=round((bhp_max30_mpa - base_bhp30) * 1000.0, 3),
        s2_bhp_max_inj_MPa=round(bhp_max_inj_mpa, 4),
        base_bhp_max_inj_MPa=round(base_bhp_inj, 4),
        hit_bhp_30MPa_cap=hit_bhp_cap,
        cum_bhp_ctrl_days=round(cum_bhp_ctrl_days, 2),
        bhp_switch_events=st["bhp_switch_events"],
        inj_y20_kt=round(snap["y20"]["inj_kt"], 4),
        # 2. Residual trapping & non-dissolved mass at 20 yr and 120 yr
        y20_dfree_kt=round(snap["y20"]["dfree_kt"], 4),
        y20_dtrpd_kt=round(snap["y20"]["dtrpd_kt"], 4),
        y20_trpd_pct_of_free=round(snap["y20"]["trpd_pct_of_free"], 3),
        y20_ddiss_kt=round(snap["y20"]["ddiss_kt"], 4),
        y20_clos_err_kg=round(snap["y20"]["clos_err_kg"], 3),
        y20_clos_err_pct=round(snap["y20"]["clos_err_pct"], 6),
        y120_dfree_kt=round(snap["y120"]["dfree_kt"], 4),
        y120_dtrpd_kt=round(snap["y120"]["dtrpd_kt"], 4),
        y120_trpd_pct_of_free=round(snap["y120"]["trpd_pct_of_free"], 2),
        y120_ddiss_kt=round(snap["y120"]["ddiss_kt"], 4),
        y120_clos_err_kg=round(snap["y120"]["clos_err_kg"], 3),
        y120_clos_err_pct=round(snap["y120"]["clos_err_pct"], 6),
        max_trpd_minus_scrt_kg=round(max(snap["y20"]["max_trpd_minus_scrt_kg"], snap["y120"]["max_trpd_minus_scrt_kg"]), 6),
        # 4. Caprock & buffer QC
        cap_min_sw_all=round(min_cap_sw_all, 6),
        cap_max_sg_all=round(max_cap_sg_all, 6),
        buf_max_sg_all=round(max_buf_sg_all, 6),
        buf_max_cells_sg05=max_buf_cells_05,
        # 3. Paired plume metrics (S2 vs Baseline)
        s2_climb_y20_m=snap["y20"]["climb_m"],
        base_climb_y20_m=base_climb20,
        delta_climb_y20_m=snap["y20"]["climb_m"] - base_climb20,
        s2_climb_y120_m=snap["y120"]["climb_m"],
        base_climb_y120_m=base_climb120,
        s2_hit39_y20=int(np.isfinite(t_hit39) and t_hit39 <= 20.05),
        base_hit39_y20=int(brow["hit39_y20"]),
        s2_hit44_y20=int(np.isfinite(t_hit44) and t_hit44 <= 20.05),
        base_hit44_y20=int(brow["hit44_y20"]),
        s2_hit44_y120=int(np.isfinite(t_hit44)),
        base_hit44_y120=int(brow["hit44_y120"]),
        s2_t_k39_yr=round(t_hit39, 2) if np.isfinite(t_hit39) else np.nan,
        base_t_k39_yr=round(base_t39, 2) if np.isfinite(base_t39) else np.nan,
        s2_t_k44_yr=round(t_hit44, 2) if np.isfinite(t_hit44) else np.nan,
        base_t_k44_yr=round(base_t44, 2) if np.isfinite(base_t44) else np.nan,
        s2_ac_y120_km2=round(snap["y120"]["ac_km2"], 5),
        base_ac_y120_km2=round(base_ac120, 5),
        delta_ac_y120_km2=round(snap["y120"]["ac_km2"] - base_ac120, 5),
        s2_aproj_y120_km2=round(snap["y120"]["aproj_km2"], 5),
        base_aproj_y120_km2=round(base_aproj120, 5),
        delta_aproj_y120_km2=round(snap["y120"]["aproj_km2"] - base_aproj120, 5),
    )
    return row, rpt_rows


def main() -> None:
    swt_base, sgt_base = grab_base_tables()
    rf_section = build_t1_rockfluid_section(swt_base, sgt_base)

    # 1. Build all missing decks (28 remaining; 4 pilot decks preserved untouched)
    print("=== STEP 1: BUILDING MISSING S2 FROZEN-T1 DECKS (TARGET 32 TOTAL) ===", flush=True)
    tasks = [(arch, tc, seed, rf_section) for arch, _, tc, seed in ALL_32_CASES]
    built, exist = 0, 0
    with ProcessPoolExecutor(max_workers=16) as ex:
        for cid, st in ex.map(build_one_deck_worker, tasks):
            if st == "BUILT":
                built += 1
            else:
                exist += 1
    print(f"  [OK] 32 S2 decks ready: built={built}, existing={exist}", flush=True)

    # 2. Launch remaining 28 runs in parallel using 28 disjoint pinned 8-core slots (Groups >= 1)
    queue = [f"s2_fr_{arch}_t{tc:02d}_s{seed}" for arch, _, tc, seed in ALL_32_CASES]
    free_slots = get_disjoint_slots(MAX_WORKERS, CORES_PER_JOB)
    print(f"\n=== STEP 2: RUNNING REMAINING S2 SIMULATIONS ({MAX_WORKERS}x{CORES_PER_JOB} = {MAX_WORKERS*CORES_PER_JOB} PINNED CORES, GROUP 0 FREE) ===", flush=True)

    active = []
    n_done = 0
    failed_runs = []
    t_all = time.time()

    while queue or active:
        while queue and free_slots:
            cid = queue.pop(0)
            if is_done(cid):
                n_done += 1
                print(f"  [{n_done:2d}/32] SKIP_DONE {cid}", flush=True)
                continue
            active.append(spawn_pinned(cid, free_slots.pop(0)))

        if not active:
            break

        handles = [a["hp"] for a in active]
        res = we.WaitForMultipleObjects(handles, False, 5000)
        if res == we.WAIT_TIMEOUT:
            continue
        idx = res - we.WAIT_OBJECT_0
        job = active.pop(idx)
        rc = wp.GetExitCodeProcess(job["hp"])
        job["hp"].Close()
        free_slots.append(job["slot"])
        n_done += 1
        dur_h = (time.time() - job["t0"]) / 3600.0
        ok = (rc == 0) and is_done(job["name"])
        print(f"  [{n_done:2d}/32] {'DONE' if ok else 'FAIL'} {job['name']:<24s} rc={rc} dur={dur_h:.2f}h", flush=True)
        if not ok:
            failed_runs.append((job["name"], rc))

    print(f"\nAll queued S2 runs finished in {(time.time() - t_all)/3600.0:.2f} h (failed={len(failed_runs)}).", flush=True)
    if failed_runs:
        raise RuntimeError(f"Some S2 runs failed: {failed_runs}")

    # 3. Complete 32-run paired Baseline vs S2 audit
    print("\n=== STEP 3: EXECUTING 32-RUN PAIRED BASELINE VS S2 AUDIT ===", flush=True)
    df_master = pd.read_csv(MASTER_240_CSV)
    rows_32 = []
    rpt_all = []
    for arch, arch_lbl, tc, seed in ALL_32_CASES:
        r, rr = audit_one_case(arch, arch_lbl, tc, seed, df_master)
        rows_32.append(r)
        rpt_all.extend(rr)

    df32 = pd.DataFrame(rows_32)
    df_rpt = pd.DataFrame(rpt_all)
    df32.to_csv(RES_DIR / "s2_32_paired_vs_baseline.csv", index=False)
    df_rpt.to_csv(RES_DIR / "s2_32_by_rpt.csv", index=False)

    # 4-group summary table
    grp_rows = []
    for (ntg, arch), g in df32.groupby(["ntg", "arch"], sort=True):
        grp_rows.append(dict(
            ntg=ntg, arch=arch, n=len(g),
            inj_y20_kt_min=round(g["inj_y20_kt"].min(), 4),
            inj_y20_kt_max=round(g["inj_y20_kt"].max(), 4),
            max_mbe_pct=g["out_mbe_pct"].max(),
            max_abs_clos_err_pct=g["y120_clos_err_pct"].abs().max(),
            total_solver_failures=int(g["solver_failures"].sum()),
            buf_crossed_n=int((g["buf_max_cells_sg05"] > 0).sum()),
            cap_min_sw_min=g["cap_min_sw_all"].min(),
            base_bhp30_med_MPa=round(g["base_bhp_max30_MPa"].median(), 4),
            s2_bhp30_med_MPa=round(g["s2_bhp_max30_MPa"].median(), 4),
            max_abs_delta_bhp30_kPa=round(g["delta_bhp_max30_kPa"].abs().max(), 3),
            base_climb20_med_m=round(g["base_climb_y20_m"].median(), 2),
            s2_climb20_med_m=round(g["s2_climb_y20_m"].median(), 2),
            base_hit39_y20_n=int(g["base_hit39_y20"].sum()),
            s2_hit39_y20_n=int(g["s2_hit39_y20"].sum()),
            base_hit44_y20_n=int(g["base_hit44_y20"].sum()),
            s2_hit44_y20_n=int(g["s2_hit44_y20"].sum()),
            base_hit44_y120_n=int(g["base_hit44_y120"].sum()),
            s2_hit44_y120_n=int(g["s2_hit44_y120"].sum()),
            base_ac120_med_km2=round(g["base_ac_y120_km2"].median(), 5),
            s2_ac120_med_km2=round(g["s2_ac_y120_km2"].median(), 5),
            base_aproj120_med_km2=round(g["base_aproj_y120_km2"].median(), 5),
            s2_aproj120_med_km2=round(g["s2_aproj_y120_km2"].median(), 5),
            y20_trpd_med_kt=round(g["y20_dtrpd_kt"].median(), 4),
            y120_trpd_med_kt=round(g["y120_dtrpd_kt"].median(), 3),
            y120_trpd_pct_med=round(g["y120_trpd_pct_of_free"].median(), 2),
        ))
    df_grp = pd.DataFrame(grp_rows)
    df_grp.to_csv(RES_DIR / "s2_4groups_summary.csv", index=False)

    print("\n=== S2 FULL 32-RUN 4-GROUP SUMMARY (n=8 per group) ===")
    print(df_grp.to_string(index=False))


if __name__ == "__main__":
    main()
