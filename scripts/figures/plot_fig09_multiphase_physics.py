# -*- coding: utf-8 -*-
"""Production plotting script for Fig. 9: Constitutive multiphase flow physics (Section 3.4).

Task-matched chart forms with symmetrical framing and zero visual redundancy:
  (a) Static capillary entry thresholds across facies: horizontal log-scale lollipop plot
      comparing Channel sand (6.5 kPa), Levee (35 kPa), Mudstone (400 kPa), and Caprock
      (2500 kPa) directly against the vertical 15-45 m CO2 buoyancy band (56-168 kPa).
  (b) Drainage-imbibition hysteresis in channel sand (C = 1.8, Sgh = 0.85 -> Sgr = 0.34):
      strictly two curves (solid dark-navy Drainage, dashed warm-orange Imbibition) with
      tiny on-curve directional arrowheads (no stray 3rd offset line), single "Hysteresis loop"
      label, hollow Sgh = 0.85 reversal point with explicit 0.85 x-tick, and Sgr = 0.34
      imbibition endpoint marker.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[2]
SENS_RES = ROOT / "sensitivity/results"
OUT = ROOT / "draw_figures/figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.6,
    "axes.titlesize": 9.8,
    "axes.labelsize": 9.1,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.2,
    "axes.linewidth": 0.70,
    "xtick.major.width": 0.70,
    "ytick.major.width": 0.70,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3.8,
    "ytick.major.size": 3.8,
    "axes.edgecolor": "#1E293B",
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#1E293B",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 300,
})


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_linewidth(0.65)
    ax.spines["right"].set_linewidth(0.65)
    ax.spines["left"].set_linewidth(0.70)
    ax.spines["bottom"].set_linewidth(0.70)
    ax.spines["top"].set_color("#CBD5E1")
    ax.spines["right"].set_color("#CBD5E1")
    ax.tick_params(which="major", top=False, right=False, direction="in")
    ax.minorticks_off()
    ax.grid(True, which="major", axis=grid_axis, linestyle=":", linewidth=0.55, color="#94A3B8", alpha=0.28)
    ax.set_axisbelow(True)


def add_inline_arrowhead(ax: plt.Axes, x_arr: np.ndarray, y_arr: np.ndarray,
                         x_pos: float, forward: bool, color: str) -> None:
    """Place a single crisp arrowhead directly ON the curve (no extra offset line!)."""
    idx = int(np.argmin(np.abs(x_arr - x_pos)))
    idx2 = min(idx + 5, len(x_arr) - 1) if forward else max(idx - 5, 0)
    ax.annotate(
        "",
        xy=(x_arr[idx2], y_arr[idx2]),
        xytext=(x_arr[idx], y_arr[idx]),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.24",
            color=color, lw=0.0, shrinkA=0, shrinkB=0,
        ),
        zorder=6,
    )


def main() -> None:
    tbls = json.loads((SENS_RES / "s2_gem_swt_sgt_tables.json").read_text(encoding="utf-8"))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.2, 4.00), facecolor="white",
                                     gridspec_kw={"width_ratios": [1.05, 1.0]})

    # =================================================================
    # Panel (a): Static capillary entry thresholds across facies (log-scale lollipop)
    # =================================================================
    style_axes(ax_a, grid_axis="x")

    facies_names = ["Channel sand", "Levee", "Mudstone", "Caprock"]
    pe_vals = [6.5, 35.0, 400.0, 2500.0]
    y_pos = np.arange(len(facies_names))

    # Neutral two-tone regime encoding: accessible pathways vs capillary barriers (no clash with Panel b)
    col_acc = "#4A6B82"   # Muted slate (below buoyancy band)
    col_bar = "#1E293B"   # Deep charcoal-slate (above buoyancy band)
    cols = [col_acc, col_acc, col_bar, col_bar]

    # Vertical shaded buoyancy band (15-45 m CO2 column: 56-168 kPa)
    ax_a.axvspan(56.0, 168.0, color="#E8EEF4", alpha=0.80, zorder=1)
    ax_a.axvline(56.0, color="#64748B", ls="--", lw=0.65, alpha=0.85, zorder=2)
    ax_a.axvline(168.0, color="#64748B", ls="--", lw=0.65, alpha=0.85, zorder=2)
    ax_a.text(np.sqrt(56.0 * 168.0), 3.48, "15–45 m CO$_2$ buoyancy\n(56–168 kPa)",
              color="#1E293B", fontsize=7.9, ha="center", va="top", zorder=5,
              bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.86))

    # Horizontal stems + crisp dots + direct value labels
    x_min = 2.0
    for yv, pe, col in zip(y_pos, pe_vals, cols):
        ax_a.plot([x_min, pe], [yv, yv], color=col, lw=1.35, solid_capstyle="round", zorder=3)
        ax_a.scatter([pe], [yv], facecolor=col, edgecolor="white", s=46, lw=0.8, zorder=5)
        pe_str = f"{pe:g} kPa"
        # Place label cleanly to the right of dot (for 35 kPa, place slightly above-left or right before 56 kPa!)
        if pe == 35.0:
            ax_a.text(pe * 0.80, yv + 0.18, pe_str, color=col, fontsize=8.4,
                      fontweight="bold", ha="right", va="bottom", zorder=6)
        else:
            ax_a.text(pe * 1.24, yv, pe_str, color=col, fontsize=8.4,
                      fontweight="bold", ha="left", va="center", zorder=6)

    # Subtle regime captions at bottom left & bottom right
    ax_a.text(10.5, -0.48, "Below reference\nbuoyancy range", color=col_acc, fontsize=7.4,
              ha="center", va="center")
    ax_a.text(1100.0, -0.48, "Above reference\nbuoyancy range", color=col_bar, fontsize=7.4,
              ha="center", va="center")

    ax_a.set_xscale("log")
    ax_a.set_xlim(x_min, 1.1e4)
    ax_a.set_ylim(-0.82, 3.72)
    ax_a.set_xticks([1e1, 1e2, 1e3, 1e4])
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(facies_names, fontweight="bold")
    ax_a.tick_params(axis="y", length=0, pad=6)
    ax_a.set_xlabel(r"Capillary entry pressure, $P_e$ (kPa)")
    ax_a.set_title("(a) Static capillary entry thresholds across facies", loc="left", fontweight="bold", pad=8)

    # =================================================================
    # Panel (b): Drainage-imbibition hysteresis in channel sand (C = 1.8)
    # Strictly two curves, inline arrowheads, single "Hysteresis loop" label
    # =================================================================
    style_axes(ax_b, grid_axis="both")
    sgt = np.array(tbls["RPT1_Channel sand"]["SGT_CandidateA_21node_true_Pe"], dtype=float)
    krg_interp = PchipInterpolator(sgt[:, 0], sgt[:, 1])

    c_sand = 1.80
    sgh = 0.85
    sgr = sgh / (1.0 + c_sand * sgh)  # 0.33597
    krg_rev = float(krg_interp(sgh))  # 0.65562

    col_dr = "#1F4E79"   # Deep navy solid
    col_imb = "#B85A28"  # Refined muted ochre-rust dashed

    sg_dr = np.linspace(0.0, sgh, 400)
    krg_dr = np.clip(krg_interp(sg_dr), 0.0, 1.0)

    sg_imb = np.linspace(sgr, sgh, 350)
    ds = np.maximum(sg_imb - sgr, 0.0)
    sgf = np.minimum(0.5 * (ds + np.sqrt(ds ** 2 + (4.0 / c_sand) * ds)), sgh)
    krg_imb = np.clip(krg_interp(sgf), 0.0, 1.0)
    krg_dr_on_imb = np.clip(krg_interp(sg_imb), 0.0, 1.0)

    # Single soft fill strictly between Drainage and Imbibition
    ax_b.fill_between(sg_imb, krg_imb, krg_dr_on_imb, color="#DCE7F2", alpha=0.65, zorder=1)

    # Strictly two curves
    ax_b.plot(sg_dr, krg_dr, color=col_dr, lw=1.45, ls="-", solid_capstyle="round",
              label="Drainage", zorder=4)
    ax_b.plot(sg_imb, krg_imb, color=col_imb, lw=1.35, ls=(0, (5.0, 2.2)), dash_capstyle="round",
              label="Imbibition ($C = 1.8$)", zorder=5)

    # Tiny inline arrowheads directly ON the two curves (no 3rd offset line!)
    add_inline_arrowhead(ax_b, sg_dr, krg_dr, 0.67, forward=True, color=col_dr)
    add_inline_arrowhead(ax_b, sg_imb, krg_imb, 0.70, forward=False, color=col_imb)

    # Reversal point Sgh = 0.85 (with explicit 0.85 x-tick & contained vertical guide)
    ax_b.plot([sgh, sgh], [0.0, krg_rev], color="#94A3B8", ls=":", lw=0.75, zorder=2)
    ax_b.scatter([sgh], [krg_rev], facecolor="white", edgecolor=col_dr, s=34, lw=1.20, zorder=7)
    ax_b.annotate(
        r"Reversal ($S_{gh} = 0.85$)",
        xy=(sgh, krg_rev), xytext=(0.49, 0.655),
        fontsize=8.2, color="#1E293B", ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.65, shrinkA=3, shrinkB=5),
    )

    # Imbibition endpoint Sgr = 0.34
    ax_b.plot([sgr, sgr], [0.0, 0.165], color=col_imb, ls="--", lw=0.80, alpha=0.85, zorder=3)
    ax_b.scatter([sgr], [0.0], facecolor="white", edgecolor=col_imb, s=32, lw=1.25, zorder=7, clip_on=False)
    ax_b.text(sgr, 0.180, r"$S_{gr} = 0.34$" + "\n(imbibition endpoint,\n" + r"$k_{rg} = 0$)",
              color="#1E293B", fontsize=8.0, ha="center", va="bottom", linespacing=1.18)

    # Single "Hysteresis loop" label (NOT duplicated in legend!)
    ax_b.annotate(
        "Hysteresis loop",
        xy=(0.66, 0.195), xytext=(0.47, 0.36),
        fontsize=8.0, color="#475569", ha="center", va="center",
        arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65, shrinkA=2, shrinkB=2),
    )

    # Compact 2-item legend
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1",
                framealpha=0.95, handlelength=2.2, borderpad=0.50)

    ax_b.set_xlim(0.0, 0.94)
    ax_b.set_ylim(-0.02, 0.74)
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.6, 0.85])
    ax_b.set_xticklabels(["0.0", "0.2", "0.4", "0.6", "0.85"])
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax_b.set_xlabel(r"Gas saturation, $S_g$ (-)")
    ax_b.set_ylabel(r"Gas relative permeability, $k_{rg}$ (-)")
    ax_b.set_title("(b) Drainage–imbibition hysteresis in channel sand", loc="left", fontweight="bold", pad=8)

    fig.tight_layout(w_pad=2.4)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"Fig09_multiphase_physics.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved lollipop+hysteresis Fig09_multiphase_physics (.pdf, .png, .svg)")


if __name__ == "__main__":
    main()
