# -*- coding: utf-8 -*-
"""Production plotting script for Fig. 8 (coupled 15-layer perforation gas-entry share +
0–120 yr 45-layer free-phase CO2 inventory evolution across 48 fixed-rate realizations).

Preserves the exact editorial design of v5_editorial/fig8_editorial.py, writing directly to:
    outputs/figures/Fig08_injection_depth.{pdf,png,svg}
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/figure_data" if (ROOT / "data/figure_data").exists() else ROOT / "draw_figures/figure_data"
OUT = ROOT / "outputs/figures" if (ROOT / "data/figure_data").exists() else ROOT / "draw_figures/figures"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    z = np.load(DATA / "fig08_timedepth_48runs.npz")
    s = pd.read_csv(DATA / "fig08_6groups_summary.csv")
    t = z["sp_years"]
    te = np.r_[0, (t[1:] + t[:-1]) / 2, 120]
    dep = np.arange(2000.5, 1954.5, -1)

    mpl.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.linewidth": 0.45,
        "xtick.major.width": 0.45,
        "ytick.major.width": 0.45,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "stixsans",
        "axes.edgecolor": "#595959",
        "text.color": "#242424",
        "axes.labelcolor": "#242424",
    })

    fig = plt.figure(figsize=(7.45, 5.04), facecolor="white")
    cm = LinearSegmentedColormap.from_list(
        "clay",
        [
            (0.000, "#ffffff"),
            (0.025, "#f5efe2"),
            (0.150, "#e6caa4"),
            (0.360, "#d59d77"),
            (0.620, "#b76d58"),
            (0.850, "#864448"),
            (1.000, "#582d3a"),
        ],
        N=512,
    )

    def txt(x, y, strg, sz=8, b="normal", ha="center", **kw):
        fig.text(x, y, strg, fontsize=sz, weight=b, ha=ha, va="center", **kw)

    im = None
    for j, lab in enumerate(["Ribbon", "Standard", "Sheet"]):
        x = 0.105 + j * 0.299
        txt(x + 0.138, 0.965, lab, 10, "bold")
        for i, n in enumerate([31, 40]):
            y = 0.565 - i * 0.406
            h = 0.317
            k = f"t{n}_{lab}"
            u = z[k + "_all_td_kt"]
            data = u.mean(0)
            v = z[k + "_all_entry_pct"].mean(0)
            m = u[:, [80, -1], -5:].sum(-1)
            o = s[(s.label == lab) & (s.ntg == n / 100)].iloc[0]
            assert (
                u.shape == (8, 211, 45)
                and np.allclose(m.mean(0), [o.y20_upper5m_res_kt, o.y120_upper5m_res_kt], atol=0.0006)
                and abs(v.sum() - 100) < 0.001
                and data.max() < 7
            )

            b = fig.add_axes([x, y, 0.049, h])
            a = fig.add_axes([x + 0.063, y, 0.209, h])
            b.barh(z["perf_depth_center_m"], v, height=0.86, color="#4e6d77", edgecolor="none")
            b.set(xlim=(0, 42), ylim=(2000.5, 1955.5), xticks=[0, 40], yticks=[1960, 1970, 1980, 1990, 2000])
            b.tick_params(labelsize=7.4, pad=2, labelleft=(j == 0), labelbottom=(i == 1))
            if i == 1:
                b.get_xticklabels()[-1].set_ha("right")
            for sp in ["top", "right"]:
                b.spines[sp].set_visible(False)
            if j == 0:
                txt(0.022, y + h / 2, "NTG = 0." + str(n), 9, "bold", rotation=90)

            im = a.pcolormesh(te, dep, data.T, cmap=cm, vmin=0, vmax=7, rasterized=True, shading="flat")
            a.set(xlim=(0, 120), ylim=(2000.5, 1955.5), xticks=[0, 20, 60, 90, 120], yticks=[])
            a.tick_params(labelsize=7.4, pad=2, labelbottom=(i == 1))
            for depth in [1970.5, 1985.5]:
                a.axhline(depth, lw=0.42, color="#746451", ls=(0, (1, 2)))
            a.axvline(20, ls=(0, (4, 2)), color="#31474b", lw=0.78)
            a.text(0.97, 0.065, "(" + chr(97 + i * 3 + j) + ")", weight="bold",
                   ha="right", va="bottom", transform=a.transAxes, fontsize=8.5)
            if i == 1:
                b.set_xlabel("Entry (%)", labelpad=2, fontsize=7.6)
                a.set_xlabel("Time (yr)", labelpad=2, fontsize=7.6)
            if i == 0 and j == 0:
                a.annotate(
                    "Shut-in", xy=(20, 1955.6), xytext=(20, 1951.9),
                    annotation_clip=False, ha="center", fontsize=7.4,
                    arrowprops=dict(arrowstyle="-", lw=0.5, shrinkA=0, shrinkB=0),
                )

    txt(0.065, 0.922, "Depth (m)", 7.8)
    cb = fig.colorbar(im, cax=fig.add_axes([0.408, 0.039, 0.445, 0.022]), orientation="horizontal", ticks=range(8))
    cb.ax.tick_params(labelsize=7.4, pad=1.5)
    txt(0.39, 0.05, r"Free-phase CO$_2$ per 1 m layer (kt)", 8, ha="right")

    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"Fig08_injection_depth.{ext}", dpi=400, facecolor="white")
    plt.close(fig)
    print("  saved figures/Fig08_injection_depth (.pdf, .png, .svg)")


if __name__ == "__main__":
    main()
