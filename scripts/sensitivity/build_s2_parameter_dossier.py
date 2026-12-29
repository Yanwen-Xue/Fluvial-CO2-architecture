# -*- coding: utf-8 -*-
"""Step 2 Sensitivity Preparation (Revised per Review):
S2 (Capillary Pressure + Carlson-Land Hysteresis) parameter provenance classification,
verified CMG-GEM 2024.20 *WATER_GAS *SGT (Pcog = Pg - Pw, Pcow = 0) node tables, and
4-panel publication-grade input constitutive curve proof figure.

Revision highlights:
  1. Uses empirically verified *SGT column 4 (Pcog, with *SWT Pcow = 0) so PRES === Pw
     (continuous hydrostatic brine pressure across all 4 rock types at t = 0).
     Init-A preserves the exact 21 baseline Sw and Sg nodes (0% change to krw, krg, or *QUADGEM).
  2. Explicitly classifies evidence provenance (`evidence_level_Pc`, `evidence_level_Land`),
     distinguishes experimental gas breakthrough pressure (Pb) from Brooks-Corey entry pressure (Pe),
     and labels mudstone C = 3.5 and caprock C = 5.0 strictly as scenario assumptions.
  3. Removes all formula-reconstructed Krevor points from Panel (c) to avoid circular validation,
     showing instead only the published sandstone Land-curve envelope (C = 1.0-2.1) and labeling
     C = 3.5 / 5.0 as scenario assumptions.
"""
from __future__ import annotations

from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROD = ROOT.parent / "connectivity_study/03_production_2000m_v1/prod_2000m_v1_20261223"
if not PROD.is_dir():
    PROD = Path(r"F:\paper2\connectivity_study\03_production_2000m_v1\prod_2000m_v1_20261223")

OUT_RES = ROOT / "sensitivity/results"
OUT_FIG = ROOT / "sensitivity/figures"
OUT_RES.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.4,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.60,
    "xtick.major.width": 0.60,
    "ytick.major.width": 0.60,
    "axes.edgecolor": "#2E343B",
    "xtick.color": "#2E343B",
    "ytick.color": "#2E343B",
    "text.color": "#1A2027",
    "grid.color": "#E5E8EC",
    "grid.linewidth": 0.45,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.default": "regular",
    "savefig.dpi": 300,
})


def grab_table(dat_path: Path, key: str) -> np.ndarray:
    lines = dat_path.read_text(encoding="ascii").splitlines()
    idx = next(i for i, s in enumerate(lines) if s.strip().upper() == key)
    rows = []
    for s in lines[idx + 1:]:
        parts = s.split()
        if len(parts) != 4:
            break
        rows.append([float(x) for x in parts])
    return np.array(rows, dtype=float)


def verify_all_32_s2_baseline_decks() -> tuple[np.ndarray, np.ndarray]:
    ref_swt, ref_sgt = None, None
    count = 0
    for tc in (31, 40):
        for arch in ("poor", "good"):
            for sd in range(2101, 2109):
                p = PROD / "decks" / f"fr_{arch}_t{tc:02d}_s{sd}.dat"
                assert p.exists(), f"Missing baseline deck {p}"
                swt = grab_table(p, "*SWT")
                sgt = grab_table(p, "*SGT")
                if ref_swt is None:
                    ref_swt, ref_sgt = swt, sgt
                else:
                    assert np.allclose(swt, ref_swt) and np.allclose(sgt, ref_sgt)
                count += 1
    assert count == 32 and len(ref_swt) == 21 and len(ref_sgt) == 21
    return ref_swt, ref_sgt


FACIES_SPECS = [
    dict(
        rpt_id=1,
        name="Channel sand",
        zone_applied="Core channel sand (facies 1, 2, 3, 5)",
        phi_anchor=0.20,
        kh_anchor_mD=100.0,
        kv_anchor_mD=10.0,
        pe_kpa=6.5,
        lam=2.0,
        sw_irr_pc=0.15,
        se_min_pc=0.04,
        pc_cap_kpa=9500.0,
        land_C=1.80,
        sgh_typ=0.65,
        color="#2468A2",
        ls="-",
        evidence_pc="Literature-constrained candidate (Leverett-scaled clean sandstone)",
        evidence_land="Literature-constrained candidate (experimental sandstone Land-fit range)",
        lit_pc="Pini et al. (2012, AWR): Berea scCO2-water Brooks-Corey Pe=2.5-4.5 kPa (~3.8 kPa at 290 mD, phi=0.19) scaled via sqrt(phi/k) to 100 mD, phi=0.20 -> 6.6 kPa",
        lit_land="Krevor et al. (2012, WRR, Table 5): scCO2-brine sandstone core-flood Land fits C=1.0-2.1 (Tuscaloosa C=1.7, Mt. Simon C=2.1)",
    ),
    dict(
        rpt_id=2,
        name="Levee / siltstone",
        zone_applied="Core levee & siltstone (facies 7)",
        phi_anchor=0.14,
        kh_anchor_mD=2.0,
        kv_anchor_mD=0.2,
        pe_kpa=35.0,
        lam=1.5,
        sw_irr_pc=0.25,
        se_min_pc=0.05,
        pc_cap_kpa=9500.0,
        land_C=2.10,
        sgh_typ=0.44,
        color="#D78225",
        ls="--",
        evidence_pc="Literature-informed candidate (low-k silty clastic Pd-k & IFT scaling)",
        evidence_land="Literature-constrained candidate (tightest sandstone Land fit in Krevor et al., 2012)",
        lit_pc="Bennion & Bachu (2008, SPE-99326) Viking #1 low-k silty sandstone (2.7 mD, phi=0.125, IFT=32.1 mN/m); Thomas et al. (1968, SPEJ) Pd-k correlation IFT-scaled -> ~34.5 kPa",
        lit_land="Krevor et al. (2012, WRR, Table 5) lower-k Mt. Simon sandstone Land fit C=2.1",
    ),
    dict(
        rpt_id=3,
        name="Floodplain mudstone & buffer",
        zone_applied="Core fine/mudstone (facies 4,6,8,9) + 1 km lateral buffer (phi=0.08, kh=0.01 mD)",
        phi_anchor=0.08,
        kh_anchor_mD=0.01,
        kv_anchor_mD=0.001,
        pe_kpa=400.0,
        lam=1.0,
        sw_irr_pc=0.40,
        se_min_pc=0.05,
        pc_cap_kpa=9500.0,
        land_C=3.50,
        sgh_typ=0.25,
        color="#6B7280",
        ls="-.",
        evidence_pc="Order-of-magnitude scenario candidate (Pb-informed continuum proxy; Pb != Pe noted)",
        evidence_land="Scenario assumption (no direct mudstone core-flood Land C fit available)",
        lit_pc="Order-of-magnitude proxy informed by Hildenbrand et al. (2004, Geofluids) & Busch & Amann-Hildenbrand (2013, MPG) pelitic mudrock CO2 breakthrough Pb=0.25-0.80 MPa at k=10^-18-10^-17 m^2 (noting experimental percolation Pb > pore-entry Pe)",
        lit_land="Scenario assumption (C=3.5): qualitative lower-trapping proxy reflecting high clay-bound water and weakly water-wet clay surfaces (Iglauer et al., 2015, WRR); NOT an experimental fit",
    ),
    dict(
        rpt_id=4,
        name="Caprock / underburden seal",
        zone_applied="Top caprock (30 m) & bottom underburden (20 m) (phi=0.05, kh=10^-4 mD)",
        phi_anchor=0.05,
        kh_anchor_mD=0.0001,
        kv_anchor_mD=0.00001,
        pe_kpa=2500.0,
        lam=1.0,
        sw_irr_pc=0.50,
        se_min_pc=0.05,
        pc_cap_kpa=9500.0,
        land_C=5.00,
        sgh_typ=0.10,
        color="#8E3B68",
        ls=":",
        evidence_pc="Order-of-magnitude scenario candidate (Pb-informed shale proxy; Pb != Pe noted)",
        evidence_land="Scenario assumption (dynamically uninvaded under dP << Pe=2500 kPa)",
        lit_pc="Order-of-magnitude proxy informed by Hildenbrand et al. (2004) & Espinoza & Santamarina (2017, IJGGC) argillaceous shale CO2 breakthrough Pb=1.5-6.2 MPa at k=10^-20-10^-19 m^2 (noting Pb > Pe)",
        lit_land="Scenario assumption (C=5.0): idealized low-trapping end-member for tight shale; inactive in dynamic runs where seal remains uninvaded (Sg <= Sg0)",
    ),
]


def brooks_corey_pc_raw(sw: np.ndarray, pe_kpa: float, lam: float, sw_irr: float) -> np.ndarray:
    sw = np.asarray(sw, dtype=float)
    se = np.maximum((sw - sw_irr) / (1.0 - sw_irr), 1e-4)
    pc = pe_kpa * (se ** (-1.0 / lam))
    return np.where(sw >= 1.0, pe_kpa, pc)


def brooks_corey_pc_gem(sw: np.ndarray, spec: dict, init_mode: str = "A_true_Pe") -> np.ndarray:
    sw = np.asarray(sw, dtype=float)
    pe = float(spec["pe_kpa"])
    lam = float(spec["lam"])
    sw_irr = float(spec["sw_irr_pc"])
    se_min = float(spec["se_min_pc"])
    pc_cap = float(spec["pc_cap_kpa"])
    se = np.clip((sw - sw_irr) / (1.0 - sw_irr), se_min, 1.0)
    pc = np.minimum(pe * (se ** (-1.0 / lam)), pc_cap)
    if init_mode == "B_microramp":
        se_998 = np.clip((0.998 - sw_irr) / (1.0 - sw_irr), se_min, 1.0)
        pc_998 = min(pe * (se_998 ** (-1.0 / lam)), pc_cap)
        pc = np.where(sw >= 0.998, pc_998 * (1.0 - sw) / 0.002, pc)
        pc = np.where(sw >= 1.0 - 1e-12, 0.0, pc)
    return pc


def build_sgt_table(sgt_base: np.ndarray, spec: dict, init_mode: str = "A_true_Pe") -> np.ndarray:
    """Build CMG-GEM *SGT table with gas-water capillary pressure in column 4 (Pcog = Pg - Pw).
      - Init-A ('A_true_Pe'): keeps exact 21 baseline Sg nodes (0.00..1.00), so krw, krg, and
        GEM *QUADGEM smoothing on [0.00, 0.05] are 100% identical to the formal baseline!
      - Init-B ('B_microramp'): inserts low-Sg nodes [0.001, 0.002, 0.005, 0.010, 0.020, 0.035]
        with exact *QUADGEM krg = 0.000080 * (Sg / 0.05)^2.
    """
    if init_mode == "A_true_Pe":
        sgt = sgt_base.copy()
        sgt[:, 3] = brooks_corey_pc_gem(1.0 - sgt[:, 0], spec, init_mode="A_true_Pe")
    else:
        extra_sg = np.array([0.001, 0.002, 0.005, 0.010, 0.020, 0.035])
        sg_all = np.unique(np.concatenate([sgt_base[:, 0], extra_sg]))
        krg_all = np.where(
            sg_all < 0.05 - 1e-12,
            sgt_base[1, 1] * ((sg_all / 0.05) ** 2),
            np.interp(sg_all, sgt_base[:, 0], sgt_base[:, 1]),
        )
        krog_all = np.zeros_like(sg_all)
        pcg_all = brooks_corey_pc_gem(1.0 - sg_all, spec, init_mode="B_microramp")
        sgt = np.column_stack([sg_all, krg_all, krog_all, pcg_all])

    assert np.all(np.diff(sgt[:, 3]) >= -1e-9), f"Non-monotonic Pcog in RPT {spec['rpt_id']}"
    assert float(sgt[:, 3].max()) < 10000.0, f"Pcog exceeds GEM 10,000 kPa limit in RPT {spec['rpt_id']}"
    return sgt


def carlson_land_imbibition_krg(sg_grid: np.ndarray, sgh: float, land_C: float, sgt_base: np.ndarray) -> tuple[np.ndarray, float]:
    sgrh = sgh / (1.0 + land_C * sgh)
    ds = np.maximum(sg_grid - sgrh, 0.0)
    sgf = 0.5 * (ds + np.sqrt(ds ** 2 + (4.0 / land_C) * ds))
    sgf = np.minimum(sgf, sgh)
    krg_imb = np.where(sg_grid <= sgrh, 0.0, np.interp(sgf, sgt_base[:, 0], sgt_base[:, 1]))
    return krg_imb, sgrh


def main() -> None:
    swt_base, sgt_base = verify_all_32_s2_baseline_decks()

    param_rows = []
    tables_dump = {}

    for sp in FACIES_SPECS:
        c_val = float(sp["land_C"])
        sgrmax_gem = 1.0 / (1.0 + c_val)
        sgh_typ = float(sp["sgh_typ"])
        sgr_at_typ = sgh_typ / (1.0 + c_val * sgh_typ)

        sgt_a = build_sgt_table(sgt_base, sp, init_mode="A_true_Pe")
        sgt_b = build_sgt_table(sgt_base, sp, init_mode="B_microramp")

        sw_plateau = float(sp["sw_irr_pc"] + sp["se_min_pc"] * (1.0 - sp["sw_irr_pc"]))
        sw_dense = np.linspace(sw_plateau, 1.0, 2001)
        raw_above_plat = brooks_corey_pc_raw(sw_dense, sp["pe_kpa"], sp["lam"], sp["sw_irr_pc"])
        exceed_mask = raw_above_plat > sp["pc_cap_kpa"]
        sw_cap_onset = float(sw_dense[exceed_mask].max()) if exceed_mask.any() else None

        param_rows.append(dict(
            rpt_id=sp["rpt_id"],
            facies_name=sp["name"],
            zone_applied=sp["zone_applied"],
            phi_anchor=sp["phi_anchor"],
            kh_anchor_mD=sp["kh_anchor_mD"],
            kv_anchor_mD=sp["kv_anchor_mD"],
            gem_pc_mapping="*SGT col 4 (Pcog = Pg - Pw; *SWT Pcow = 0)",
            Pe_kPa=sp["pe_kpa"],
            equiv_buoyancy_col_m=round(sp["pe_kpa"] / 3.73, 2),
            lambda_BC=sp["lam"],
            Sw_irr_Pc=sp["sw_irr_pc"],
            Se_min_plateau=sp["se_min_pc"],
            Sw_dryout_plateau_onset=round(sw_plateau, 4),
            Pc_max_tabulated_kPa=round(float(sgt_a[:, 3].max()), 2),
            Sw_where_9500kPa_cap_activates=round(sw_cap_onset, 3) if sw_cap_onset is not None else "None (<9500 kPa)",
            evidence_level_Pc=sp["evidence_pc"],
            Land_C=c_val,
            Sgrmax_GEM_table_input=round(sgrmax_gem, 4),
            Sgh_typical_facies=sgh_typ,
            Sgr_at_Sgh_typical=round(sgr_at_typ, 4),
            evidence_level_Land=sp["evidence_land"],
            provenance_Pc=sp["lit_pc"],
            provenance_Land=sp["lit_land"],
        ))
        tables_dump[f"RPT{sp['rpt_id']}_{sp['name']}"] = dict(
            spec=sp,
            gem_pc_mapping="*SGT col 4 (Pcog = Pg - Pw; *SWT Pcow = 0 so PRES === Pw)",
            Sgrmax_GEM=round(sgrmax_gem, 6),
            SWT_21node_Pcow0=swt_base.round(6).tolist(),
            SGT_CandidateA_21node_true_Pe=sgt_a.round(6).tolist(),
            SGT_CandidateB_27node_microramp=sgt_b.round(8).tolist(),
        )

    df_params = pd.DataFrame(param_rows)
    df_params.to_csv(OUT_RES / "s2_parameter_table.csv", index=False)
    (OUT_RES / "s2_gem_swt_sgt_tables.json").write_text(json.dumps(tables_dump, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------
    # Plot 4-panel S2 Constitutive Input Proof Figure (Circular Points Removed)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.7), facecolor="white")

    # Panel (a): Full Drainage Capillary Pressure Curves Pcog(1 - Sw) across RPT 1..4
    ax_a = axes[0, 0]
    sw_grid = np.linspace(0.0, 1.0, 1000)
    sg_from_sw = 1.0 - sw_grid
    for sp in FACIES_SPECS:
        sgt_a = np.array(tables_dump[f"RPT{sp['rpt_id']}_{sp['name']}"]["SGT_CandidateA_21node_true_Pe"])
        pc_tab = np.interp(sg_from_sw, sgt_a[:, 0], sgt_a[:, 3])
        pc_raw = brooks_corey_pc_raw(sw_grid, sp["pe_kpa"], sp["lam"], sp["sw_irr_pc"])
        ax_a.plot(sw_grid, np.minimum(pc_raw, 4.0e4), color=sp["color"], ls=":", lw=0.85, alpha=0.45)
        tag_src = "lit.-informed" if sp["rpt_id"] <= 2 else "scenario proxy"
        ax_a.plot(sw_grid, pc_tab, color=sp["color"], ls=sp["ls"], lw=1.55,
                  label=f"RPT {sp['rpt_id']}: {sp['name']} ($P_e={sp['pe_kpa']:g}$ kPa, {tag_src})")
        ax_a.scatter(1.0 - sgt_a[:, 0], sgt_a[:, 3], color=sp["color"], s=11, alpha=0.80, zorder=4)

    ax_a.axhline(10000.0, color="#B91C1C", ls="--", lw=0.85)
    ax_a.text(0.03, 11200.0, "GEM *SGT/*SWT limit (10,000 kPa)", fontsize=7.0, color="#B91C1C")
    ax_a.axhline(3500.0, color="#475569", ls=":", lw=0.80)
    ax_a.text(0.03, 3850.0, "Typical max FR overpressure at NTG 0.31–0.40 (~3,500 kPa)", fontsize=6.9, color="#475569")
    ax_a.axhline(56.0, color="#0F766E", ls=":", lw=0.80)
    ax_a.text(0.03, 63.0, "15 m buoyant CO$_2$ column (~56 kPa)", fontsize=6.9, color="#0F766E")

    ax_a.set_yscale("log")
    ax_a.set_xlim(0.0, 1.02)
    ax_a.set_ylim(0.35, 3.5e4)
    ax_a.set_xlabel(r"Water saturation, $S_w = 1 - S_g$ (-)")
    ax_a.set_ylabel(r"Drainage capillary pressure, $P_{cog}$ (kPa)")
    ax_a.set_title("(a) Facies-specific drainage $P_{cog}(S_g)$ in GEM *SGT (21 nodes)", loc="left", fontweight="bold")
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D4DCE2", fontsize=6.65)
    ax_a.grid(True, which="major", ls="--", alpha=0.65)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel (b): Near-entry Zoom Sw in [0.990, 1.000] (Sg in [0.000, 0.010]) — Init-A vs Init-B
    ax_b = axes[0, 1]
    sw_zoom = np.linspace(0.990, 1.000, 500)
    sg_zoom = 1.0 - sw_zoom
    for sp in FACIES_SPECS:
        sgt_a = np.array(tables_dump[f"RPT{sp['rpt_id']}_{sp['name']}"]["SGT_CandidateA_21node_true_Pe"])
        sgt_b = np.array(tables_dump[f"RPT{sp['rpt_id']}_{sp['name']}"]["SGT_CandidateB_27node_microramp"])
        ax_b.plot(sw_zoom, np.interp(sg_zoom, sgt_a[:, 0], sgt_a[:, 3]),
                  color=sp["color"], ls="-", lw=1.45,
                  label=f"RPT {sp['rpt_id']} Init-A: $P_{{cog}}(0)=P_e={sp['pe_kpa']:g}$ kPa")
        ax_b.plot(sw_zoom, np.interp(sg_zoom, sgt_b[:, 0], sgt_b[:, 3]),
                  color=sp["color"], ls="--", lw=1.05, alpha=0.75)

    ax_b.axvline(0.999, color="#B45309", ls=":", lw=0.95)
    ax_b.text(0.99888, 2.2, "Baseline *SWOC = 0.999\n($S_{g0} = 10^{-3}$, T1 / T3)", ha="right", va="bottom",
              fontsize=6.8, color="#B45309",
              bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.86))
    ax_b.axvline(0.999999, color="#0F766E", ls="-.", lw=0.95)
    ax_b.text(0.99988, 42.0, "GEM default *SWOC\n0.999999 ($S_{g0}=10^{-6}$, T2 / T4)", ha="right", va="bottom",
              fontsize=6.8, color="#0F766E",
              bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.86))

    ax_b.set_yscale("log")
    ax_b.set_xlim(0.990, 1.0003)
    ax_b.set_ylim(1.5, 5000.0)
    ax_b.set_xlabel(r"Near-entry water saturation, $S_w = 1 - S_g$ (-)")
    ax_b.set_ylabel(r"Interpolated *SGT $P_{cog}$ (kPa)")
    ax_b.set_title(r"(b) Near-entry *SGT interpolation ($S_w \in [0.99, 1.00]$): Init-A vs Init-B",
                   loc="left", fontweight="bold", fontsize=8.4)
    ax_b.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D4DCE2", fontsize=6.8)
    ax_b.grid(True, which="major", ls="--", alpha=0.65)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel (c): Land Trapping Curves Sgr(Sgh) — NO formula-reconstructed scatter points!
    ax_c = axes[1, 0]
    sgh_arr = np.linspace(0.0, 0.85, 300)
    # Shaded envelope of published sandstone Land-model parameterizations (Krevor et al., 2012, WRR, Table 5: C = 1.0 to 2.1)
    sgr_krev_hi = sgh_arr / (1.0 + 1.0 * sgh_arr)  # Berea C = 1.0
    sgr_krev_lo = sgh_arr / (1.0 + 2.1 * sgh_arr)  # Mt. Simon C = 2.1
    ax_c.fill_between(
        sgh_arr, sgr_krev_lo, sgr_krev_hi,
        color="#CBD5E1", alpha=0.38,
        label="Published sandstone Land-fit envelope\n(Krevor et al., 2012: $C = 1.0\\text{–}2.1$)",
    )
    ax_c.plot([0, 0.5], [0, 0.5], color="#94A3B8", ls=":", lw=0.8, label="1:1 complete trapping limit")
    for sp in FACIES_SPECS:
        c_val = sp["land_C"]
        sgr_arr = sgh_arr / (1.0 + c_val * sgh_arr)
        prov_tag = "lit. candidate" if sp["rpt_id"] <= 2 else "scenario assumption"
        ax_c.plot(
            sgh_arr, sgr_arr, color=sp["color"], ls=sp["ls"], lw=1.60,
            label=f"RPT {sp['rpt_id']}: $C={c_val:.1f}$ ({prov_tag})",
        )

    ax_c.set_xlim(0.0, 0.85)
    ax_c.set_ylim(0.0, 0.46)
    ax_c.set_xlabel(r"Maximum historical gas saturation at reversal, $S_{gh}$ (-)")
    ax_c.set_ylabel(r"Trapped residual gas saturation, $S_{gr}(S_{gh})$ (-)")
    ax_c.set_title("(c) Land trapping curves (sandstone envelope vs scenario assumptions)",
                   loc="left", fontweight="bold", fontsize=8.5)
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D4DCE2", fontsize=6.65)
    ax_c.grid(True, ls="--", alpha=0.65)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Panel (d): 21-node Drainage Relperm + Exact GEM Carlson-Land Imbibition Scanning Curves
    ax_d = axes[1, 1]
    sg_w = 1.0 - swt_base[:, 0]
    ord_w = np.argsort(sg_w)
    ax_d.plot(sg_w[ord_w], swt_base[ord_w, 1], color="#1D4ED8", lw=1.35, marker="o", ms=3.0,
              label=r"Drainage/imbibition $k_{rw}$ (21 nodes)")
    ax_d.plot(sgt_base[:, 0], sgt_base[:, 1], color="#C83E2B", lw=1.55, marker="s", ms=3.0,
              label=r"Primary drainage $k_{rg}^{\mathrm{dr}}$ (21 nodes)")

    sg_fine = np.linspace(0.0, 1.0, 500)
    for sgh_v, ls_scan in [(0.70, "--"), (0.50, "-."), (0.30, ":")]:
        krg_i, sgrh_v = carlson_land_imbibition_krg(sg_fine, sgh_v, 1.80, sgt_base)
        m_valid = sg_fine <= sgh_v + 1e-9
        ax_d.plot(sg_fine[m_valid], krg_i[m_valid], color="#2468A2", ls=ls_scan, lw=1.20,
                  label=f"Sand imb. scan ($S_{{gh}}={sgh_v:.2f} \\rightarrow S_{{grh}}={sgrh_v:.2f}$)")

    krg_lev, sgrh_lev = carlson_land_imbibition_krg(sg_fine, 0.44, 2.10, sgt_base)
    m_lev = sg_fine <= 0.44 + 1e-9
    ax_d.plot(sg_fine[m_lev], krg_lev[m_lev], color="#D78225", ls="--", lw=1.15,
              label=f"Levee imb. scan ($S_{{gh}}=0.44 \\rightarrow S_{{grh}}={sgrh_lev:.2f}$)")

    ax_in = ax_d.inset_axes([0.31, 0.36, 0.33, 0.24])
    ax_in.plot(sgt_base[:, 0], sgt_base[:, 1] * 1e3, color="#C83E2B", lw=1.25, marker="s", ms=2.6)
    for thr_v, col_t in [(0.02, "#64748B"), (0.05, "#0F766E"), (0.10, "#7C3AED")]:
        ax_in.axvline(thr_v, color=col_t, ls="--", lw=0.75)
    ax_in.set_xlim(0.0, 0.16)
    ax_in.set_xticks([0.00, 0.05, 0.10, 0.15])
    ax_in.set_ylim(0.0, 3.0)
    ax_in.set_title("S1 thresholds (0.02 / 0.05 / 0.10)", fontsize=6.5, pad=2)
    ax_in.set_xlabel("$S_g$", fontsize=6.5, labelpad=1)
    ax_in.set_ylabel("$k_{rg}$ ($\\times 10^{-3}$)", fontsize=6.5, labelpad=1)
    ax_in.tick_params(labelsize=6.1)
    ax_in.grid(True, ls=":", alpha=0.6)

    ax_d.set_xlim(-0.02, 1.02)
    ax_d.set_ylim(-0.03, 1.05)
    ax_d.set_xlabel(r"Gas saturation, $S_g = 1 - S_w$ (-)")
    ax_d.set_ylabel(r"Relative permeability, $k_r$ (-)")
    ax_d.set_title("(d) Drainage $k_r$ & Carlson–Land imbibition scanning curves",
                   loc="left", fontweight="bold")
    ax_d.legend(loc="upper left", bbox_to_anchor=(0.13, 0.99), frameon=True,
                facecolor="white", edgecolor="#D4DCE2", fontsize=6.5)
    ax_d.grid(True, ls="--", alpha=0.65)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.1)
    fig.savefig(OUT_FIG / "S2_input_pc_kr_hysteresis_curves.pdf", facecolor="white")
    fig.savefig(OUT_FIG / "S2_input_pc_kr_hysteresis_curves.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("Updated S2_input_pc_kr_hysteresis_curves (.pdf, .png) and s2_parameter_table.csv")


if __name__ == "__main__":
    main()
