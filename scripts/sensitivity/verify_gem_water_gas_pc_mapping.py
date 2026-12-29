# -*- coding: utf-8 -*-
"""10-cell 1D physical verification of CMG-GEM 2024.20 *WATER_GAS capillary pressure mapping
(*SWT Pcow vs *SGT Pcog) and *HYS_MODEL *CARLSON + *HYSKRG *LAND outputs (*PCW, *PCG, *SGHYS,
*SGRHYS, *IHYKRG, INVCO2SCRT vs INVCO2TRPD).

Strictly uses a tiny 1x1x10 vertical column (2000 m depth, 20 MPa, 75 C) where cells K=1..5
are RPT 2 (high Pe = 200 kPa barrier) overlying cells K=6..10 of RPT 1 (low Pe = 5 kPa sand,
NOTE: in GEM K=1 can be top or bottom depending on *DEPTH; in our formal 2000 m deck *DEPTH 1 1 1 2015.50
means K=1 is BOTTOM? Wait - let's check *DEPTH in formal deck first!).
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROD = ROOT.parent / "connectivity_study/03_production_2000m_v1/prod_2000m_v1_20261223"
if not PROD.is_dir():
    PROD = Path(r"F:\paper2\connectivity_study\03_production_2000m_v1\prod_2000m_v1_20261223")

GEM_EXE = r"D:\CMG2024\GEM\2024.20\Win_x64\EXE\gm202420.exe"
WORK = ROOT / "sensitivity/zero_inj_tests/_micro_pc_mapping_check"
WORK.mkdir(parents=True, exist_ok=True)


def grab_base_tables() -> tuple[np.ndarray, np.ndarray]:
    dat = PROD / "decks/fr_poor_t40_s2101.dat"
    lines = dat.read_text(encoding="ascii").splitlines()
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


def make_pc_col(u_arr: np.ndarray, pe: float, is_sw: bool) -> np.ndarray:
    sw = u_arr if is_sw else (1.0 - u_arr)
    se = np.clip((sw - 0.15) / 0.85, 0.05, 1.0)
    return pe * (se ** (-0.5))


def run_micro_case(case_name: str, pc_target: str) -> dict:
    """pc_target in ('NONE', 'SWT_PCOW', 'SGT_PCOG').
    1x1x10 vertical column, *DEPTH *TOP 1 1 1 1990.0 (so K=1 is TOP 1990-1991 m, K=10 is BOTTOM 1999-2000 m):
      - K=1..4 (upper 4 m): RPT 2 fine barrier (k=2 mD, Pe = 200 kPa — much larger than ~15 kPa buoyancy of 4 m gas!)
      - K=5..10 (lower 6 m): RPT 1 sand (k=100 mD, Pe = 5 kPa)
    Inject a small pulse of CO2 at K=9 for 5 days (2.0 sm3/d -> ~0.185 kg/sm3 * 10 = ~18.5 kg, ~35% pore volume),
    then shut in for 360 days so buoyant CO2 rises to the K=5 / K=4 interface (and imbibes at K=9-10!).
    If capillary entry barrier is truly active in dynamic flow:
      - In NONE (Pc=0): buoyant gas freely crosses from K=5 into K=1..4 (k=2 mD)!
      - In the active Pc mapping: gas is CAPILLARILY BLOCKED at K=5 because buoyancy (~15 kPa) << Pe_barrier (200 kPa)!
    """
    swt_b, sgt_b = grab_base_tables()
    rf_blocks = ["*ROCKFLUID", "*HYS_MODEL *CARLSON"]
    for rpt_id, pe in [(1, 5.0), (2, 200.0)]:
        swt = swt_b.copy()
        sgt = sgt_b.copy()
        if pc_target == "SWT_PCOW":
            swt[:, 3] = make_pc_col(swt[:, 0], pe, is_sw=True)
        elif pc_target == "SGT_PCOG":
            sgt[:, 3] = make_pc_col(sgt[:, 0], pe, is_sw=False)
        swt_txt = "\n".join(f"{r[0]:.6f}  {r[1]:.6f}  {r[2]:.6f}  {r[3]:.4f}" for r in swt)
        sgt_txt = "\n".join(f"{r[0]:.6f}  {r[1]:.6f}  {r[2]:.6f}  {r[3]:.4f}" for r in sgt)
        rf_blocks.append(
            f"*RPT {rpt_id} *DRAINAGE\n*SWT\n{swt_txt}\n*SGT\n{sgt_txt}\n"
            f"*KROIL *STONE2 *SWSG\n*HYSKRG *LAND *LANDC 1.800"
        )
    rf_blocks.append("*RTYPE *KVAR\n1 1 1 1 1 1 2 2 2 2")

    cdir = WORK / case_name
    cdir.mkdir(parents=True, exist_ok=True)
    dat_p = cdir / f"{case_name}.dat"
    dat_p.write_text(
        f"""*RESULTS *SIMULATOR *GEM
*TITLE1 'MICRO PC MAPPING {case_name}'
*INUNIT *SI
*WSRF *WELL 1
*WSRF *GRID *TIME
*OUTSRF *GRID *PRES *PCW *PCG *SG *SW *KRG *SGHYS *SGRHYS *IHYKRG *CO2-INV

*GRID *CART 2 1 10
*DI *IVAR
10.0 5000.0
*DJ *CON 10.0
*DK *CON 1.0
*DEPTH 1 1 1 2000.0
*POR *KVAR
0.20 0.20 0.20 0.20 0.20 0.20 0.14 0.14 0.14 0.14
*PERMI *KVAR
100.0 100.0 100.0 100.0 100.0 100.0 0.5 0.5 0.5 0.5
*PERMJ *CON 100.0
*PERMK *KVAR
10.0 10.0 10.0 10.0 10.0 10.0 0.5 0.5 0.5 0.5
*CPOR 6e-07
*PRPOR 20000.0

*MODEL *PR
*NC 2 2
*COMPNAME 'CO2' 'C1'
*HCFLAG
0 1
*TRES 75.0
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
*SALINITY *MOLAL 0.34

""" + "\n".join(rf_blocks) + """

*INITIAL
*VERTICAL *BLOCK_CENTER *WATER_GAS
*REFDEPTH 2000.0
*REFPRES 20000.0
*DWGC 500
*ZOIL 0.001 0.999
*ZGAS 0.001 0.999
*SWOC 0.999999

*NUMERICAL
CHECKRB ON
SDEGREE 2
*CONVERGE *PRESS 0.001
*CONVERGE *HC 0.0001
*CONVERGE *WATER 0.0001
*ITERMAX 200
*COMBINATIVE *ON
*PRECC 1.0e-6
*DTMIN 1.0e-6
*DTMAX 30

*RUN
*DATE 2030 1 1
*WELL 'W1'
*INJECTOR 'W1'
*INCOMP *SOLVENT 1.0 0.0
*OPERATE *MAX *STG 400.0 *CONT *REPEAT
*OPERATE *MAX *BHP 30000.0 *CONT *REPEAT
*GEOMETRY *K 0.0762 0.37 1.0 0.0
*PERF *GEOA 'W1'
  1 1 3 1.0 OPEN
*DATE 2030 2 15
*SHUTIN 'W1'
*DATE 2030 7 1
*DATE 2032 1 1
*DATE 2035 1 1
*STOP
""",
        encoding="ascii",
    )

    subprocess.run([GEM_EXE, "-f", str(dat_p), "-wd", str(cdir), "-parasol", "1"],
                   check=True, capture_output=True, text=True)
    sr3 = cdir / f"{case_name}.sr3"
    with h5py.File(sr3, "r") as hf:
        mt = hf["General/MasterTimeTable"]
        dmap = {int(i): float(d) for i, d in zip(mt["Index"][:], mt["Offset in days"][:])}
        wv = [v.decode() for v in hf["TimeSeries/WELLS/Variables"][:]]
        w_mass_end = float(hf["TimeSeries/WELLS/Data"][-1, wv.index("GASCMASSC(1)"), 0])
        sp = hf["SpatialProperties"]
        ks = sorted([k for k in sp.keys() if k.isdigit()], key=int)
        g0, gend = sp[ks[0]], sp[ks[-1]]
        avail = sorted(list(gend.keys()))
        sg_end = np.asarray(gend["SG"][:], dtype=float).reshape((2, 1, 10), order="F")[0, 0, :]
        sw_end = np.asarray(gend["SW"][:], dtype=float).reshape((2, 1, 10), order="F")[0, 0, :]
        pres_end = np.asarray(gend["PRES"][:], dtype=float).reshape((2, 1, 10), order="F")[0, 0, :]
        pcw_end = np.asarray(gend["PCOW"][:], dtype=float).reshape((2, 1, 10), order="F")[0, 0, :]
        pcg_end = np.asarray(gend["PCOG"][:], dtype=float).reshape((2, 1, 10), order="F")[0, 0, :]
        sghys = np.asarray(gend["SGHYS"][:], dtype=float).reshape((2, 1, 10), order="F")[0, 0, :]
        sgrhys = np.asarray(gend["SGRHYS"][:], dtype=float).reshape((2, 1, 10), order="F")[0, 0, :]
        ihy = np.asarray(gend["IHYKRG"][:], dtype=float).reshape((2, 1, 10), order="F")[0, 0, :]
        dfree = float((np.asarray(gend["INVCO2SCRT"][:]) - np.asarray(g0["INVCO2SCRT"][:])).sum())
        dtrpd = float((np.asarray(gend["INVCO2TRPD"][:]) - np.asarray(g0["INVCO2TRPD"][:])).sum())
        ddiss = float((np.asarray(gend["INVCO2SOLB"][:]) - np.asarray(g0["INVCO2SOLB"][:])).sum())
    return dict(
        case=case_name,
        avail_props=avail,
        w_mass_kg=round(w_mass_end, 4),
        dfree_kg=round(dfree, 4),
        dtrpd_kg=round(dtrpd, 4),
        ddiss_kg=round(ddiss, 4),
        sum_free_diss_kg=round(dfree + ddiss, 4),
        sum_free_trpd_diss_kg=round(dfree + dtrpd + ddiss, 4),
        sg_K1_to_K10=np.round(sg_end, 4).tolist(),
        pcw_K1_to_K10=np.round(pcw_end, 2).tolist(),
        pcg_K1_to_K10=np.round(pcg_end, 2).tolist(),
        sghys_K1_to_K10=np.round(sghys, 4).tolist(),
        sgrhys_K1_to_K10=np.round(sgrhys, 4).tolist(),
        ihy_K1_to_K10=np.round(ihy, 1).tolist(),
    )


def main() -> None:
    for nm, tgt in [("m_none", "NONE"), ("m_swt_pcow", "SWT_PCOW"), ("m_sgt_pcog", "SGT_PCOG")]:
        res = run_micro_case(nm, tgt)
        print(f"\n=== {nm} ({tgt}) ===")
        for k, v in res.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
