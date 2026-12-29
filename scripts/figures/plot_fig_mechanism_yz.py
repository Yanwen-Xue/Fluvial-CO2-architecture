# -*- coding: utf-8 -*-
"""Publication-grade 4x3 (6-timestep) geological evolution figure:
Actual through-well Y-Z (transverse to paleoflow, X = 0 m) petrofacies cross-sections
overlaid with single-timestep FR CO2 gas saturation (Sg >= 0.05) at 1, 5, 10, 20, 50, and 120 yr
for NTG 0.40, seed 2105 (Ribbon vs. Sheet).

Layout:
  Top block (rows 0-1):    1 yr |  5 yr |  10 yr   (Ribbon / Sheet)
  Bottom block (rows 2-3): 20 yr | 50 yr | 120 yr  (Ribbon / Sheet)
Zero explanatory annotations, zero horizontal dashed lines, unified bottom legend & colorbar.
"""
import pathlib
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches

MODELS_DIR = pathlib.Path(r"F:\paper2\connectivity_study\03_production_2000m_v1\prod_2000m_v1_20261223\models_final_120")
RUNS_DIR = pathlib.Path(r"F:\paper2\connectivity_study\03_production_2000m_v1\prod_2000m_v1_20261223\runs")
OUT_DIR = pathlib.Path(r"F:\paper2\manuscript_new\draw_figures\figures")

SAND_CODES = np.array([1, 2, 3, 5], dtype=np.uint8)
LEVEE_CODES = np.array([7], dtype=np.uint8)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.linewidth": 0.72,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.62,
    "ytick.major.width": 0.62,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_sg_yz(arch, ntg_int=40, seed=2105, target_years=(1.0, 5.0, 10.0, 20.0, 50.0, 120.0)):
    sr3 = RUNS_DIR / f"fr_{arch}_t{ntg_int:02d}_s{seed}" / f"fr_{arch}_t{ntg_int:02d}_s{seed}.sr3"
    with h5py.File(sr3, "r") as f:
        mt = f["General/MasterTimeTable"][:]
        days = mt["Offset in days"] if "Offset in days" in mt.dtype.names else mt["Time"]
        yrs = days / 365.25
        sg_grp = f["SpatialProperties"]
        avail = sorted([(int(k), k) for k in sg_grp.keys() if k.isdigit() and "SG" in sg_grp[k]])
        avail_yrs = np.array([yrs[t] for t, _ in avail])
        out = {}
        for ty in target_years:
            idx = int(np.argmin(np.abs(avail_yrs - ty)))
            _, step_key = avail[idx]
            arr3 = sg_grp[step_key]["SG"][:].reshape(50, 162, 162)
            sl = arr3[2:47, 6:156, 6 + 75].copy()
            out[ty] = (float(avail_yrs[idx]), sl)
    return out


def make_figure():
    # Visual hierarchy:
    # Layer 3 (quietest background): Mudstone very light gray, Levee pale gray-green
    # Layer 2: Channel sand light ochre-yellow
    # Layer 1 (strongest): CO2 plume in low-saturation sequential blue
    c_mud = "#F1F2F4"
    c_lev = "#D9E3D8"
    c_snd = "#ECD9AB"
    fac_cmap = ListedColormap([c_mud, c_lev, c_snd])

    blue_cmap = LinearSegmentedColormap.from_list(
        "muted_co2_blue",
        ["#C9DFEE", "#8FB5D1", "#5582A8", "#355E83", "#23415C"],
        N=256,
    )

    y_centers = (np.arange(150) - 75) * 10.0
    y_edges = np.concatenate([y_centers - 5.0, [y_centers[-1] + 5.0]])
    z_centers = 2000.0 - np.arange(45)
    z_edges = np.concatenate([[2000.5], 1999.5 - np.arange(44), [1955.5]])

    all_times = (1.0, 5.0, 10.0, 20.0, 50.0, 120.0)
    blocks = [
        [(1.0, "1 yr"), (5.0, "5 yr"), (10.0, "10 yr")],
        [(20.0, "20 yr (shut-in)"), (50.0, "50 yr"), (120.0, "120 yr")],
    ]
    rows_cfg = [("poor", "Ribbon"), ("good", "Sheet")]

    # Preload facies and SG for both architectures
    fac_data = {}
    sg_data = {}
    for arch, _ in rows_cfg:
        d = np.load(MODELS_DIR / f"prod2000m_v1_{arch}_t40_s2105.npz")
        fac_yz = d["fac"][75, :, :].T
        cls_yz = np.zeros_like(fac_yz, dtype=np.uint8)
        cls_yz[np.isin(fac_yz, LEVEE_CODES)] = 1
        cls_yz[np.isin(fac_yz, SAND_CODES)] = 2
        fac_data[arch] = cls_yz
        sg_data[arch] = load_sg_yz(arch, 40, 2105, all_times)

    # Use a 5-row GridSpec where row 2 is a clean spacer between top block and bottom block
    fig = plt.figure(figsize=(10.2, 8.05))
    gs = GridSpec(
        5, 3, figure=fig,
        height_ratios=[1.0, 1.0, 0.18, 1.0, 1.0],
        left=0.088, right=0.985, top=0.955, bottom=0.145,
        wspace=0.055, hspace=0.085,
    )

    im_ref = None
    panel_idx = 0
    letters = "abcdefghijkl"

    for b_i, blk in enumerate(blocks):
        gs_row_base = 0 if b_i == 0 else 3
        for r_i, (arch, row_lab) in enumerate(rows_cfg):
            gs_r = gs_row_base + r_i
            cls_yz = fac_data[arch]
            for c_i, (ty, t_title) in enumerate(blk):
                ax = fig.add_subplot(gs[gs_r, c_i])
                _, sg = sg_data[arch][ty]

                # 1) Lithofacies background
                ax.pcolormesh(y_edges, z_edges, cls_yz, cmap=fac_cmap, vmin=0, vmax=2,
                              shading="flat", rasterized=True, zorder=1)

                # 2) CO2 plume (Sg >= 0.05) with subtle softened outline
                sg_masked = np.ma.masked_where(sg < 0.05, sg)
                im = ax.pcolormesh(y_edges, z_edges, sg_masked, cmap=blue_cmap, vmin=0.05, vmax=0.90,
                                   alpha=0.90, shading="flat", rasterized=True, zorder=2)
                if im_ref is None:
                    im_ref = im
                if sg.max() >= 0.05:
                    ax.contour(y_centers, z_centers, sg, levels=[0.05], colors="#294866",
                               linewidths=0.40, linestyles="-", alpha=0.62, zorder=3)

                # 3) Auxiliary wellbore (thin gray) & perforated interval (crimson red)
                ax.plot([0, 0], [1955.5, 2000.5], color="#5A626E", lw=0.50, ls=":", zorder=4)
                ax.plot([0, 0], [1970.5, 1985.5], color="#B22222", lw=1.65, solid_capstyle="butt", zorder=5)

                ax.set_xlim(-460, 460)
                ax.set_ylim(2000.5, 1955.5)
                ax.set_xticks([-400, -200, 0, 200, 400])
                ax.set_yticks([1960, 1970, 1980, 1990, 2000])

                # Subtle panel label
                ax.text(0.022, 0.942, f"({letters[panel_idx]})", transform=ax.transAxes,
                        ha="left", va="top", fontsize=8.4, fontweight="bold", color="#1F2937",
                        bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.72), zorder=7)
                panel_idx += 1

                # Column time titles on top row of each block only
                if r_i == 0:
                    ax.set_title(t_title, fontsize=9.2, fontweight="bold", pad=5, color="#1A2027")

                # Depth ticks & labels ONLY on leftmost column
                if c_i == 0:
                    ax.set_ylabel("Depth (m)", fontsize=8.4, color="#1A2027")
                    ax.text(-0.27, 0.50, row_lab, transform=ax.transAxes, ha="center", va="center",
                            rotation=90, fontsize=9.5, fontweight="bold", color="#1A2027")
                else:
                    ax.set_yticklabels([])

                # Horizontal distance ticks ONLY on bottommost row (b_i == 1 and r_i == 1)
                if not (b_i == 1 and r_i == 1):
                    ax.set_xticklabels([])
                elif c_i == 1:
                    ax.set_xlabel("Transverse distance from injector W1, $Y$ (m)", fontsize=8.8, labelpad=5, color="#1A2027")

                for sp in ax.spines.values():
                    sp.set_color("#2B303A")
                    sp.set_linewidth(0.70)

    # All legends & colorbar unified cleanly at the bottom
    leg_handles = [
        mpatches.Patch(facecolor=c_snd, edgecolor="#8A7953", lw=0.55, label="Channel sand"),
        mpatches.Patch(facecolor=c_lev, edgecolor="#6C7F6B", lw=0.55, label="Levee / silt"),
        mpatches.Patch(facecolor=c_mud, edgecolor="#A3AAB4", lw=0.55, label="Floodplain mudstone"),
        Line2D([0], [0], color="#B22222", lw=1.75, label="Perforated interval"),
    ]
    fig.legend(handles=leg_handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.53, 0.068), fontsize=8.2, handlelength=1.45, columnspacing=1.7)

    cax = fig.add_axes([0.33, 0.040, 0.39, 0.017])
    cb = fig.colorbar(im_ref, cax=cax, orientation="horizontal")
    cb.set_ticks([0.05, 0.20, 0.40, 0.60, 0.80, 0.90])
    cb.ax.tick_params(labelsize=7.6, length=2.4, width=0.6, pad=2)
    cb.outline.set_linewidth(0.58)
    cb.set_label(r"Gas saturation, $S_g$ ($\geq 0.05$)", fontsize=8.3, labelpad=2.5, color="#1A2027")

    # Measure exact vertical exaggeration of each panel
    pos0 = fig.axes[0].get_position()
    ve = (pos0.height * 8.05 / 45.0) / (pos0.width * 10.2 / 920.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT_DIR / f"Fig_mechanism_yz.{ext}", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'Fig_mechanism_yz'} (.pdf, .png, .svg) | Panel VE = {ve:.1f}x")


if __name__ == "__main__":
    make_figure()
