# -*- coding: utf-8 -*-
"""Production plotting script for Fig. 5 (fixed-rate plume morphology, seed 2101) and
Fig. 7 (fixed-pressure plume morphology, seed 2101).

Outputs directly to outputs/figures/ (.pdf, .png).
"""
from __future__ import annotations

from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/figure_data" if (ROOT / "data/figure_data").exists() else ROOT / "draw_figures/figure_data"
OUT = ROOT / "outputs/figures" if (ROOT / "data/figure_data").exists() else ROOT / "draw_figures/figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 8.2,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "axes.edgecolor": "#7A828A",
    "xtick.color": "#2B303A",
    "ytick.color": "#2B303A",
    "text.color": "#1A2027",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

SEED = 2101
NTGS = [0.12, 0.24, 0.31, 0.40, 0.50]
ARCHS = [("poor", "Ribbon"), ("standard", "Standard"), ("good", "Sheet")]

BG_EMPTY = "#F6F6F5"
PERF_BAND = "#DFE8E3"
Y20_COLOR = "#30889B"
Y120_COLOR = "#3E3942"


def make_desaturated_magma(sat_scale: float = 0.78) -> mcolors.Colormap:
    base = plt.get_cmap("magma")
    rgba = base(np.linspace(0.0, 1.0, 256))
    hsv = mcolors.rgb_to_hsv(rgba[:, :3])
    hsv[:, 1] = np.clip(hsv[:, 1] * sat_scale, 0.0, 1.0)
    rgb_new = mcolors.hsv_to_rgb(hsv)
    cmap = mcolors.ListedColormap(rgb_new, name="magma_desat78")
    cmap.set_bad(alpha=0.0)
    return cmap


CMAP_SG = make_desaturated_magma(0.78)


def make_plan_section_matrix(mode: str, stem: str, fields: np.lib.npyio.NpzFile, meta: dict) -> float:
    vmax = float(meta["shared_sg_vmax"])
    xy_edges = (np.arange(151) - 75.5) * 10.0
    xy_cent = (np.arange(150) - 75.0) * 10.0
    z_edges = np.linspace(2000.5, 1955.5, 46)
    z_cent = np.linspace(2000.0, 1956.0, 45)

    # Tuned so Plan views (1500x1500 m, equal aspect) naturally fill row height with exact 1:1 scale
    fig_w, fig_h = 10.55, 5.05
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    gs_outer = fig.add_gridspec(
        3, 5, hspace=0.14, wspace=0.13,
        left=0.066, right=0.942, top=0.835, bottom=0.185,
    )

    im_ref = None
    plan_axes = []
    sec_axes = []

    for r_i, (arch_code, arch_lbl) in enumerate(ARCHS):
        row_p, row_s = [], []
        for c_i, ntg in enumerate(NTGS):
            tc = int(round(ntg * 100))
            run_name = f"{mode}_{arch_code}_t{tc:02d}_s{SEED}"

            sub_gs = gs_outer[r_i, c_i].subgridspec(1, 2, width_ratios=[1.0, 0.64], wspace=0.08)
            ax_p = fig.add_subplot(sub_gs[0, 0])
            ax_s = fig.add_subplot(sub_gs[0, 1])

            plan20 = fields[f"plan20_{run_name}"].T
            plan120 = fields[f"plan120_{run_name}"].T
            sec20 = fields[f"sec20_{run_name}"].T
            sec120 = fields[f"sec120_{run_name}"].T

            ax_p.set_facecolor(BG_EMPTY)
            p120_m = np.ma.masked_where(plan120 < 0.05, plan120)
            im_ref = ax_p.pcolormesh(xy_edges, xy_edges, p120_m, cmap=CMAP_SG,
                                     vmin=0.0, vmax=vmax, shading="flat", zorder=2, rasterized=True)
            if plan20.max() >= 0.05:
                ax_p.contour(xy_cent, xy_cent, plan20, levels=[0.05], colors=[Y20_COLOR],
                             linestyles="--", linewidths=0.65, zorder=3)
            if plan120.max() >= 0.05:
                ax_p.contour(xy_cent, xy_cent, plan120, levels=[0.05], colors=[Y120_COLOR],
                             linestyles="-", linewidths=0.65, zorder=4)
            ax_p.plot(0, 0, marker="+", color="#1A2027", ms=4.2, mew=0.75, zorder=5)
            ax_p.set_xlim(-755, 745)
            ax_p.set_ylim(-755, 745)
            ax_p.set_aspect("equal", adjustable="box")
            ax_p.set_xticks([-600, 0, 600])
            ax_p.set_yticks([-600, 0, 600])
            ax_p.tick_params(length=2.2, pad=2.0, labelsize=7.0)
            if c_i > 0:
                ax_p.set_yticklabels([])
            else:
                ax_p.set_ylabel(arch_lbl, fontsize=8.8, fontweight="bold", labelpad=5)
            if r_i < 2:
                ax_p.set_xticklabels([])
            if r_i == 0:
                ax_p.set_title("Plan", fontsize=7.8, pad=3, color="#2B303A")

            ax_s.set_facecolor(BG_EMPTY)
            ax_s.axhspan(1970.5, 1985.5, facecolor=PERF_BAND, edgecolor="none", zorder=1)
            s120_m = np.ma.masked_where(sec120 < 0.05, sec120)
            ax_s.pcolormesh(xy_edges, z_edges, s120_m, cmap=CMAP_SG,
                            vmin=0.0, vmax=vmax, shading="flat", zorder=2, rasterized=True)
            if sec20.max() >= 0.05:
                ax_s.contour(xy_cent, z_cent, sec20, levels=[0.05], colors=[Y20_COLOR],
                             linestyles="--", linewidths=0.65, zorder=3)
            if sec120.max() >= 0.05:
                ax_s.contour(xy_cent, z_cent, sec120, levels=[0.05], colors=[Y120_COLOR],
                             linestyles="-", linewidths=0.65, zorder=4)
            ax_s.set_xlim(-755, 745)
            ax_s.set_ylim(2000.5, 1955.5)
            ax_s.set_xticks([-400, 400])
            ax_s.set_yticks([1960, 1980, 2000])
            ax_s.yaxis.tick_right()
            ax_s.tick_params(length=2.2, pad=2.0, labelsize=6.8)
            if c_i < 4:
                ax_s.set_yticklabels([])
                ax_s.tick_params(axis="y", length=0)
            if r_i < 2:
                ax_s.set_xticklabels([])
            if r_i == 0:
                ax_s.set_title("Section", fontsize=7.8, pad=3, color="#2B303A")

            row_p.append(ax_p)
            row_s.append(ax_s)
        plan_axes.append(row_p)
        sec_axes.append(row_s)

    # Resolve equal-aspect Plan boxes, then match each Section height to its paired Plan box
    fig.canvas.draw()
    for r_i in range(3):
        for c_i in range(5):
            pb = plan_axes[r_i][c_i].get_position()
            sb = sec_axes[r_i][c_i].get_position()
            sec_axes[r_i][c_i].set_position([sb.x0, pb.y0, sb.width, pb.height])

    fig.canvas.draw()
    col_centers = []
    for c_i in range(5):
        pb = plan_axes[0][c_i].get_position()
        sb = sec_axes[0][c_i].get_position()
        col_centers.append(0.5 * (pb.x0 + sb.x1))

    sb0 = sec_axes[0][0].get_position()
    ve_measured = ((sb0.height * fig_h) / 45.0) / ((sb0.width * fig_w) / 1500.0)

    for c_i, ntg in enumerate(NTGS):
        fig.text(col_centers[c_i], 0.882, f"NTG = {ntg:.2f}",
                 ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#1A2027")

    fig.text(0.020, 0.840, "Y (m)", ha="left", va="bottom", fontsize=7.8, color="#2B303A")
    fig.text(0.985, 0.51, "Depth (m)", ha="center", va="center", rotation=270, fontsize=8.4, color="#2B303A")
    fig.text(0.504, 0.122, "X offset (m)", ha="center", va="center", fontsize=8.6, color="#2B303A")

    leg_handles = [
        Line2D([0], [0], color=Y20_COLOR, ls="--", lw=1.0, label="Year 20 boundary ($S_g = 0.05$)"),
        Line2D([0], [0], color=Y120_COLOR, ls="-", lw=1.0, label="Year 120 boundary ($S_g = 0.05$)"),
        mpatches.Patch(facecolor=PERF_BAND, edgecolor="#B7C8BE", lw=0.5, label="Perforated interval (1970.5–1985.5 m)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.504, 0.978), fontsize=8.3, handlelength=2.2, columnspacing=2.2)

    cax = fig.add_axes([0.27, 0.056, 0.36, 0.024])
    cb = fig.colorbar(im_ref, cax=cax, orientation="horizontal")
    cb.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cb.ax.tick_params(labelsize=7.6, pad=2)
    cb.outline.set_linewidth(0.55)
    fig.text(0.648, 0.068, "Year 120 gas saturation, $S_g$ (-)", ha="left", va="center", fontsize=8.6, color="#1A2027")

    fig.savefig(OUT / f"{stem}.pdf", facecolor="white")
    fig.savefig(OUT / f"{stem}.png", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  saved figures/{stem} (.pdf, .png) | Section VE = {ve_measured:.2f}x")
    return float(ve_measured)


def main() -> None:
    fields = np.load(DATA / "v4_seed2101_fields.npz")
    meta = json.loads((DATA / "v4_scale_meta.json").read_text(encoding="utf-8"))
    make_plan_section_matrix("fr", "Fig05_fr_plume", fields, meta)
    make_plan_section_matrix("fp", "Fig07_fp_plume", fields, meta)


if __name__ == "__main__":
    main()
