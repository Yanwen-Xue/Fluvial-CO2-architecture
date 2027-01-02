# -*- coding: utf-8 -*-
"""Production plotting script for Fig. 10 (file Fig09_multiphase_physics):
2x2 multiphase sensitivity inputs & cumulative top-arrival evolution.

  (a) Actual Brooks-Corey drainage capillary pressure curves for the four model rock types
  (b) Primary drainage and Carlson-Land imbibition gas relative permeability in channel sand
  (c) Cumulative top arrivals over 0-120 years at NTG = 0.31 (Baseline vs Pc + hysteresis)
  (d) Cumulative top arrivals over 0-120 years at NTG = 0.40 (Baseline vs Pc + hysteresis)

Outputs directly to outputs/figures/ (.pdf, .png, .svg).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
SENS_RES = ROOT / "data/sensitivity" if (ROOT / "data/sensitivity").exists() else ROOT / "sensitivity/results"
OUT = ROOT / "outputs/figures" if (ROOT / "data/sensitivity").exists() else ROOT / "draw_figures/figures"
OUT.mkdir(parents=True, exist_ok=True)

ARCH_COLOR = {"Ribbon": "#1B6CA8", "Standard": "#D97706", "Sheet": "#9D2B5B"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.7,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 8.2,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "axes.edgecolor": "#2E343B",
    "xtick.color": "#2E343B",
    "ytick.color": "#2E343B",
    "text.color": "#1A2027",
    "grid.color": "#E5E8EC",
    "grid.linewidth": 0.45,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 300,
})


def clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle="-", alpha=0.85)
    ax.set_axisbelow(True)


def main() -> None:
    sgt_json = json.loads((SENS_RES / "s2_gem_swt_sgt_tables.json").read_text(encoding="utf-8"))
    df_s2 = pd.read_csv(SENS_RES / "s2_32_paired_vs_baseline.csv")

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.3))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # (a) Actual Brooks-Corey drainage capillary pressure curves
    fac_specs = [
        ("RPT4_Caprock / underburden seal", "Caprock (2500 kPa)", "#4B5563", (0.98, 5600)),
        ("RPT3_Floodplain mudstone & buffer", "Mudstone (400 kPa)", "#647C90", (0.98, 720)),
        ("RPT2_Levee / siltstone", "Levee/silt (35 kPa)", "#7A9478", (0.98, 58)),
        ("RPT1_Channel sand", "Channel sand (6.5 kPa)", "#B9833C", (0.98, 10.5)),
    ]
    for key, lbl, col, (tx, ty) in fac_specs:
        rows = sgt_json[key]["SGT_CandidateA_21node_true_Pe"]
        sg = np.array([r[0] for r in rows], dtype=float)
        pc = np.array([r[3] for r in rows], dtype=float)
        sw = 1.0 - sg
        m = (sw >= 0.08) & (pc > 0)
        ax_a.plot(sw[m], pc[m], color=col, lw=1.65)
        ax_a.text(tx, ty, lbl, fontsize=7.6, color=col, fontweight="semibold", ha="right", va="bottom")

    ax_a.set_yscale("log")
    ax_a.set_xlim(0.0, 1.02)
    ax_a.set_ylim(3.0, 2.0e4)
    ax_a.set_xlabel(r"Water saturation, $S_w$ (-)")
    ax_a.set_ylabel(r"Capillary pressure, $P_c$ (kPa)")
    ax_a.set_title("Drainage capillary pressure inputs", loc="left", fontsize=9.2, fontweight="bold", pad=6)
    ax_a.text(-0.16, 1.06, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold")
    clean_ax(ax_a, grid_axis="both")

    # (b) Channel sand drainage + Carlson-Land imbibition krg hysteresis
    rows_sand = sgt_json["RPT1_Channel sand"]["SGT_CandidateA_21node_true_Pe"]
    sg_d = np.array([r[0] for r in rows_sand], dtype=float)
    krg_d = np.array([r[1] for r in rows_sand], dtype=float)
    sg_rev = 0.85
    c_land = 1.8
    sgr = sg_rev / (1.0 + c_land * sg_rev)
    sg_imb = np.linspace(sgr, sg_rev, 80)
    diff = np.maximum(sg_imb - sgr, 0.0)
    sg_f = 0.5 * (diff + np.sqrt(diff**2 + (4.0 / c_land) * diff))
    krg_imb = np.interp(sg_f, sg_d, krg_d)
    krg_rev = float(np.interp(sg_rev, sg_d, krg_d))

    ax_b.plot(sg_d, krg_d, color="#1F4E79", lw=1.75, label="Primary drainage")
    ax_b.plot(sg_imb, krg_imb, color="#B24A32", lw=1.75, ls="--",
              label=r"Imbibition (Carlson–Land, $C=1.8$)")
    ax_b.fill_between(sg_imb, krg_imb, np.interp(sg_imb, sg_d, krg_d), color="#94A3B8", alpha=0.14)
    ax_b.plot(sg_rev, krg_rev, "o", mfc="white", mec="#1A2027", mew=1.2, ms=5.2, zorder=6)
    ax_b.plot(sgr, 0.0, "s", mfc="#B24A32", mec="#B24A32", ms=4.5, zorder=6)
    ax_b.annotate("Reversal", xy=(sg_rev, krg_rev), xytext=(0.59, 0.72),
                  fontsize=7.6, color="#2B303A",
                  arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.75))
    ax_b.annotate(rf"$S_{{gr}} = {sgr:.2f}$", xy=(sgr, 0.01), xytext=(0.37, 0.16),
                  fontsize=7.6, color="#B24A32", fontweight="semibold",
                  arrowprops=dict(arrowstyle="->", color="#B24A32", lw=0.75))
    ax_b.set_xlim(-0.02, 1.02)
    ax_b.set_ylim(-0.04, 1.06)
    ax_b.set_xlabel(r"Gas saturation, $S_g$ (-)")
    ax_b.set_ylabel(r"Gas relative permeability, $k_{rg}$ (-)")
    ax_b.set_title("Channel-sand relative permeability hysteresis", loc="left", fontsize=9.2, fontweight="bold", pad=6)
    ax_b.text(-0.16, 1.06, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold")
    ax_b.legend(loc="upper left", frameon=False, fontsize=7.6)
    clean_ax(ax_b, grid_axis="both")

    # (c) & (d) Cumulative top-arrival evolution (NTG 0.31 and 0.40)
    for ax, ntg, tag in ((ax_c, 0.31, "c"), (ax_d, 0.40, "d")):
        ax.set_title(f"Top arrivals at NTG = {ntg:.2f}", loc="left", fontsize=9.2, fontweight="bold", pad=6)
        ax.text(-0.16, 1.06, tag, transform=ax.transAxes, fontsize=10.5, fontweight="bold")
        ax.axvspan(0, 20, color="#EFF2F4", lw=0, zorder=0)
        ax.axvline(20, color="#9CA5AE", lw=0.85, ls=":", zorder=1)
        ax.text(10, 8.0, "Injection", ha="center", va="center", fontsize=7.5, color="#526272")
        for arch in ("Ribbon", "Sheet"):
            g = df_s2[(np.isclose(df_s2["ntg"], ntg)) & (df_s2["arch"] == arch)]
            assert len(g) == 8
            col = ARCH_COLOR[arch]
            for k in ("base", "s2"):
                t = np.sort(g[k + "_t_k44_yr"].dropna().values)
                assert len(t) == int(g[k + "_hit44_y120"].sum())
                x = np.r_[0.0, t, 120.0]
                y = np.r_[0, np.arange(1, len(t) + 1), len(t)]
                ax.step(x, y, where="post", color=col,
                        ls="-" if k == "base" else (0, (4, 2.3)),
                        lw=1.55 if k == "base" else 1.70,
                        alpha=0.68 if k == "base" else 1.0, zorder=4)
                ax.scatter(120.0, len(t),
                           s=44 if k == "base" else 16,
                           marker="o" if k == "base" else "s",
                           facecolors="white" if k == "base" else col,
                           edgecolors=col, linewidths=1.1, zorder=6, clip_on=False)
        ax.set_xlim(0, 120)
        ax.set_ylim(-0.32, 8.55)
        ax.set_xticks(np.arange(0, 121, 20))
        ax.set_yticks(range(9))
        ax.set_xlabel("Time since injection began (years)")
        clean_ax(ax, grid_axis="y")

    ax_c.set_ylabel("Cumulative top arrivals (out of 8)")
    ax_d.set_yticklabels([])

    arr_handles = [
        Line2D([], [], color=ARCH_COLOR["Ribbon"], lw=2.4, label="Ribbon"),
        Line2D([], [], color=ARCH_COLOR["Sheet"], lw=2.4, label="Sheet"),
        Line2D([], [], color="#4A5360", marker="o", mfc="white", ms=5.2, ls="-", lw=1.5, label="Baseline"),
        Line2D([], [], color="#4A5360", marker="s", mfc="#4A5360", ms=4.5, ls="--", lw=1.5,
               label="Capillary pressure + hysteresis"),
    ]
    fig.legend(handles=arr_handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.52, 0.004), fontsize=8.1, columnspacing=1.8)
    fig.tight_layout(rect=[0.01, 0.042, 1.0, 0.99], h_pad=1.65, w_pad=1.35)

    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"Fig09_multiphase_physics.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("  saved figures/Fig09_multiphase_physics (.pdf, .png, .svg)")


if __name__ == "__main__":
    main()
