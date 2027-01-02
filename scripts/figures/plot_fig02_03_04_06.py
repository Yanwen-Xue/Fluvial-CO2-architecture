# -*- coding: utf-8 -*-
"""Production plotting script for Fig. 2 (petrophysics & drainage relperm), Fig. 3 (architecture & C_geo),
Fig. 4 (fixed-rate BHP matrix), and Fig. 6 (fixed-pressure rate & cumulative mass matrix).

Outputs to outputs/figures/ (.pdf, .png, .svg) in standalone repository mode.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROD = Path(os.environ.get("FLUVIAL_CO2_PROD_ROOT", str(ROOT / "raw_simulations")))
RES = ROOT / "data/baseline" if (ROOT / "data/baseline").exists() else ROOT / "analysis/results"
SENS = ROOT / "data/sensitivity" if (ROOT / "data/sensitivity").exists() else ROOT / "sensitivity/results"
DATA = ROOT / "data/figure_data" if (ROOT / "data/figure_data").exists() else ROOT / "draw_figures/figure_data"
OUT = ROOT / "outputs/figures" if (ROOT / "data/baseline").exists() else ROOT / "draw_figures/figures"
OUT.mkdir(parents=True, exist_ok=True)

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

ARCH_LIST = ["Ribbon", "Standard", "Sheet"]
ARCH_COLOR = {"Ribbon": "#2468A2", "Standard": "#D78225", "Sheet": "#A53868"}
ARCH_LS = {"Ribbon": "-", "Standard": "--", "Sheet": "-."}
NTGS = [0.12, 0.24, 0.31, 0.40, 0.50]


def clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.72)
        ax.set_axisbelow(True)


def save_all(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved figures/{stem} (.pdf, .png, .svg)")


def trunc_cmap(name: str, lo: float = 0.05, hi: float = 0.88, n: int = 256):
    base = plt.get_cmap(name)
    cols = base(np.linspace(lo, hi, n))
    cmap = mcolors.LinearSegmentedColormap.from_list(f"{name}_{lo:.2f}_{hi:.2f}", cols)
    cmap.set_bad(alpha=0.0)
    return cmap


def grab_relperm_table(dat_path: Path, key: str) -> np.ndarray:
    lines = dat_path.read_text(encoding="ascii").splitlines()
    i = next(k for k, s in enumerate(lines) if s.strip().upper() == key)
    rows = []
    for s in lines[i + 1:]:
        parts = s.split()
        if len(parts) != 4:
            break
        rows.append([float(x) for x in parts])
    return np.array(rows, dtype=float)


def make_fig02() -> None:
    fr_dat = PROD / "decks/fr_poor_t12_s2101.dat"
    fp_dat = PROD / "decks/fp_poor_t12_s2101.dat"
    if fr_dat.exists() and fp_dat.exists():
        swt_fr = grab_relperm_table(fr_dat, "*SWT")
        sgt_fr = grab_relperm_table(fr_dat, "*SGT")
        swt_fp = grab_relperm_table(fp_dat, "*SWT")
        sgt_fp = grab_relperm_table(fp_dat, "*SGT")
        assert np.allclose(swt_fr, swt_fp) and np.allclose(sgt_fr, sgt_fp)
    else:
        import json
        j = json.loads((SENS / "s2_gem_swt_sgt_tables.json").read_text(encoding="utf-8"))
        r1 = j["RPT1_Channel sand"]
        swt_fr = np.asarray(r1["SWT_21node_Pcow0"], dtype=float)
        sgt_fr = np.asarray(r1["SGT_CandidateA_21node_true_Pe"], dtype=float)
    assert len(swt_fr) == 21 and len(sgt_fr) == 21

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.1))
    specs = [
        (axes[0, 0], "a", "Channel sand",          0.16, 0.24, 0.20, 100.0, 0.40, (12.0, 850.0),  "Anchor: (0.20, 100 mD)"),
        (axes[0, 1], "b", "Levee/silt",            0.11, 0.17, 0.14, 2.0,   0.40, (0.20, 16.0),   "Anchor: (0.14, 2.0 mD)"),
        (axes[1, 0], "c", "Fine-grained mudstone", 0.05, 0.11, 0.08, 0.01,  0.35, (6.0e-4, 0.11), "Anchor: (0.08, 0.01 mD)"),
    ]
    for ax, ltr, title, p0, p1, pc, k_anc, sig, ylim, anc_txt in specs:
        phi = np.linspace(p0, p1, 120)
        cf = k_anc / (pc ** 4)
        k_med = cf * (phi ** 4)
        k_lo = k_med / (10.0 ** sig)
        k_hi = k_med * (10.0 ** sig)
        ax.fill_between(phi, k_lo, k_hi, color="#2468A2", alpha=0.14,
                        label=r"Theoretical $\pm 1\sigma_{\log}$ band")
        ax.plot(phi, k_med, color="#2468A2", lw=1.45, label="Conditional center curve")
        ax.scatter([pc], [k_anc], color="#A91D22", marker="D", s=34, edgecolors="white",
                   lw=0.55, zorder=5, label="Facies anchor")
        ax.annotate(
            anc_txt, xy=(pc, k_anc), xytext=(0.06, 0.88), textcoords="axes fraction",
            fontsize=7.8, color="#1A2027",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFF8F7", ec="#D8A7A7", lw=0.6),
        )
        ax.set_yscale("log")
        ax.set_ylim(ylim)
        ax.set_xlim(p0 - 0.003, p1 + 0.003)
        ax.set_title(title, loc="left", fontsize=9.2, fontweight="normal", pad=5)
        ax.text(-0.18, 1.07, ltr, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
        ax.set_xlabel(r"Porosity, $\phi$ (-)")
        ax.set_ylabel(r"Horizontal permeability, $k_h$ (mD)")
        clean_ax(ax, grid_axis="both")

    from scipy.interpolate import PchipInterpolator

    ax_d = axes[1, 1]
    sg_w = 1.0 - swt_fr[:, 0]
    ord_w = np.argsort(sg_w)
    sg_dense = np.linspace(0.0, 1.0, 400)
    krw_smooth = np.clip(PchipInterpolator(sg_w[ord_w], swt_fr[ord_w, 1])(sg_dense), 0.0, 1.0)
    krg_smooth = np.clip(PchipInterpolator(sgt_fr[:, 0], sgt_fr[:, 1])(sg_dense), 0.0, 1.0)

    ax_d.plot(sg_dense, krw_smooth, color="#2468A2", lw=1.6, label=r"$k_{rw}$ (brine)", zorder=4)
    ax_d.plot(sg_dense, krg_smooth, color="#C83E2B", lw=1.6, label=r"$k_{rg}$ (CO$_2$ gas)", zorder=5)
    ax_d.axvline(0.05, color="#7A8591", ls="--", lw=0.75, zorder=2)
    ax_d.text(0.07, 0.25, r"$S_g = 0.05$", fontsize=7.6, color="#5A646E", rotation=90, va="center")
    ax_d.set_xlim(-0.02, 1.02)
    ax_d.set_ylim(-0.03, 1.08)
    ax_d.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_title("Drainage relative permeability", loc="left", fontsize=9.2, fontweight="normal", pad=5)
    ax_d.text(-0.18, 1.07, "d", transform=ax_d.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
    ax_d.set_xlabel(r"Gas saturation, $S_g = 1 - S_w$ (-)")
    ax_d.set_ylabel(r"Relative permeability, $k_r$ (-)")
    ax_d.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#D4DCE2", fontsize=7.8)
    clean_ax(ax_d, grid_axis="both")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.025), fontsize=8.2)
    fig.tight_layout(rect=[0.02, 0.03, 1.0, 0.99], h_pad=1.6, w_pad=1.8)
    save_all(fig, "Fig02_petrophysics")


def make_fig03() -> None:
    df_s = pd.read_csv(RES / "static_120.csv")
    sel = pd.read_csv(RES / "fig1_selected_models.csv")
    man = pd.read_csv(RES / "models_relocated.csv").set_index("tag")

    xy_edges = (np.arange(151) - 75.5) * 10.0
    z_edges = np.linspace(2000.5, 1955.5, 46)

    cmap_thick = mcolors.LinearSegmentedColormap.from_list(
        "sand_thick", ["#F3F5F7", "#F2E2B8", "#DFA94B", "#A86117", "#5E3108"]
    )
    cmap_fac = mcolors.ListedColormap(["#E3E7EA", "#EFE3B6", "#C98A2E"])
    norm_fac = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap_fac.N)
    # Harmonized warm low-saturation continuous colormap for Panel (c) (0.50-1.00, linear)
    cmap_cgeo = mcolors.LinearSegmentedColormap.from_list(
        "cgeo_warm",
        [
            (0.00, "#F7F5EF"),
            (0.30, "#EBE4D2"),
            (0.50, "#DED1B5"),
            (0.70, "#D3BD98"),
            (0.80, "#C5A77F"),
            (0.90, "#B58B60"),
            (1.00, "#946B48"),
        ],
        N=512,
    )

    fig = plt.figure(figsize=(9.6, 8.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 0.52, 0.48], hspace=0.32, wspace=0.14,
                          top=0.93, bottom=0.07, left=0.08, right=0.89)

    im_th = None
    for c_i, r in enumerate(sel.itertuples(index=False)):
        with np.load(man.loc[r.tag, "final_path"]) as dm:
            fac = dm["fac"]
        sand_th = np.isin(fac[:, :, 15:30], [1, 2, 3, 5]).sum(axis=2).astype(float)
        ax_p = fig.add_subplot(gs[0, c_i])
        im_th = ax_p.pcolormesh(xy_edges, xy_edges, sand_th.T, cmap=cmap_thick,
                                vmin=0, vmax=15, shading="flat", rasterized=True)
        ax_p.add_patch(mpatches.Circle((0, 0), 60.0, fill=False, edgecolor="#1A2027", lw=0.85, ls="--", zorder=4))
        ax_p.plot(0, 0, marker="+", color="#1A2027", ms=5.5, mew=0.9, zorder=5)
        ax_p.axhline(0.0, color="#475569", ls=":", lw=0.6, alpha=0.75, zorder=3)
        ax_p.set_xlim(-750, 750)
        ax_p.set_ylim(-750, 750)
        ax_p.set_aspect("equal", adjustable="box")
        ax_p.set_xticks([-600, 0, 600])
        ax_p.set_yticks([-600, 0, 600])
        ax_p.set_title(f"{r.label}", fontsize=9.2, fontweight="bold",
                       color=ARCH_COLOR[r.label], pad=5)
        if c_i == 0:
            ax_p.set_ylabel("Y offset (m)")
            ax_p.text(-0.24, 1.07, "a", transform=ax_p.transAxes, fontsize=10.5, fontweight="bold")
        else:
            ax_p.set_yticklabels([])
        ax_p.set_xlabel("X offset (m)")
        for sp in ax_p.spines.values():
            sp.set_color("#475569")
            sp.set_linewidth(0.6)

        fac_xz = fac[:, 75, :]
        cls = np.zeros_like(fac_xz, dtype=np.int8)
        cls[fac_xz == 7] = 1
        cls[np.isin(fac_xz, [1, 2, 3, 5])] = 2
        ax_s = fig.add_subplot(gs[1, c_i])
        ax_s.pcolormesh(xy_edges, z_edges, cls.T, cmap=cmap_fac, norm=norm_fac, shading="flat", rasterized=True)
        ax_s.plot([0, 0], [1970.5, 1985.5], color="#1A2027", lw=1.7, solid_capstyle="butt", zorder=5)
        ax_s.set_xlim(-750, 750)
        ax_s.set_ylim(2000.5, 1955.5)
        ax_s.set_xticks([-600, 0, 600])
        ax_s.set_yticks([1960, 1980, 2000])
        ax_s.set_xlabel("X offset (m)")
        if c_i == 0:
            ax_s.set_ylabel("Depth (m)")
            ax_s.text(-0.24, 1.10, "b", transform=ax_s.transAxes, fontsize=10.5, fontweight="bold")
        else:
            ax_s.set_yticklabels([])
        if c_i == 2:
            ax_s.text(0.98, 0.08, "VE ≈ 14×", transform=ax_s.transAxes, ha="right", va="bottom",
                      fontsize=7.0, color="#1A2027",
                      bbox=dict(fc="white", alpha=0.75, ec="none", pad=1.2))
        for sp in ax_s.spines.values():
            sp.set_color("#475569")
            sp.set_linewidth(0.6)

    p0_r = fig.axes[0].get_position()
    cax_th = fig.add_axes([0.905, p0_r.y0, 0.015, p0_r.height])
    cb_th = fig.colorbar(im_th, cax=cax_th)
    cb_th.set_label("Completed sand\nthickness (m)", fontsize=8.0)
    cb_th.set_ticks([0, 5, 10, 15])
    cb_th.outline.set_linewidth(0.55)

    fac_handles = [
        mpatches.Patch(facecolor="#C98A2E", edgecolor="#6E4912", lw=0.5, label="Channel sand"),
        mpatches.Patch(facecolor="#EFE3B6", edgecolor="#9B8D57", lw=0.5, label="Levee/silt"),
        mpatches.Patch(facecolor="#E3E7EA", edgecolor="#7E8A94", lw=0.5, label="Fine mudstone"),
    ]
    fig.legend(handles=fac_handles, loc="center left", bbox_to_anchor=(0.895, 0.375),
               frameon=False, fontsize=7.6, handlelength=1.1)

    ax_h = fig.add_subplot(gs[2, :])
    mat_c = np.zeros((3, 5))
    for r_i, lab in enumerate(ARCH_LIST):
        for c_i, ntg in enumerate(NTGS):
            mat_c[r_i, c_i] = float(df_s[(df_s["label"] == lab) & (df_s["target_ntg"] == ntg)]["c_geo"].median())
    im_c = ax_h.imshow(mat_c, cmap=cmap_cgeo, vmin=0.50, vmax=1.00, aspect="auto")
    ax_h.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax_h.set_yticks(np.arange(-0.5, 3, 1), minor=True)
    ax_h.grid(which="minor", color="white", linestyle="-", linewidth=1.1)
    ax_h.tick_params(which="minor", bottom=False, left=False)
    for r_i in range(3):
        for c_i in range(5):
            v = mat_c[r_i, c_i]
            rgba = cmap_cgeo(np.clip((v - 0.50) / 0.50, 0.0, 1.0))
            lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            txt_col = "white" if lum < 0.52 else "#2B2622"
            ax_h.text(c_i, r_i, f"{v:.3f}", ha="center", va="center", fontsize=8.3,
                      fontweight="semibold", color=txt_col)
    ax_h.set_xticks(range(5), [f"{n:.2f}" for n in NTGS])
    ax_h.set_yticks(range(3), ARCH_LIST)
    ax_h.set_xlabel("Target NTG")
    ax_h.text(-0.08, 1.10, "c", transform=ax_h.transAxes, fontsize=10.5, fontweight="bold")
    for sp in ax_h.spines.values():
        sp.set_color("#94A3B8")
        sp.set_linewidth(0.6)

    hb = ax_h.get_position()
    cax_c = fig.add_axes([0.905, hb.y0, 0.015, hb.height])
    cb_c = fig.colorbar(im_c, cax=cax_c)
    cb_c.set_label(r"Median $C_{\mathrm{geo}}$", fontsize=8.0)
    cb_c.set_ticks([0.50, 0.65, 0.80, 0.90, 1.00])
    cb_c.set_ticklabels(["0.50", "0.65", "0.80", "0.90", "1.00"])
    cb_c.ax.tick_params(labelsize=7.3)
    cb_c.outline.set_linewidth(0.55)

    save_all(fig, "Fig03_architecture")


def make_fig04() -> None:
    d = np.load(DATA / "fr_bhp_120_ts.npz", allow_pickle=True)
    ntgs = d["ntgs"]
    labels = d["labels"]
    days_30d = d["days_30d"]
    yrs_20y = d["days_20y"] / 365.25
    yrs_post = d["days_post"] / 365.25
    bhp_30d = d["bhp_30d"]
    bhp_20y = d["bhp_20y"]
    bhp_post = d["bhp_post"]

    # Independent inset configurations for NTG 0.31, 0.40, 0.50 (y0=0.28 leaves clear gap below 30 MPa cap)
    INSET_CFG = {
        0.31: dict(bounds=[0.30, 0.28, 0.66, 0.53], ylim=(19.85, 21.10),
                   yticks=[20.0, 20.5, 21.0], fmt="{:.1f}"),
        0.40: dict(bounds=[0.25, 0.28, 0.71, 0.53], ylim=(19.85, 20.55),
                   yticks=[19.9, 20.2, 20.5], fmt="{:.1f}"),
        0.50: dict(bounds=[0.25, 0.28, 0.71, 0.53], ylim=(19.87, 20.10),
                   yticks=[19.90, 20.00, 20.10], fmt="{:.2f}"),
    }

    fig, axes = plt.subplots(3, 5, figsize=(10.4, 7.1), sharey="row")
    for c_i, ntg in enumerate(NTGS):
        ax_a = axes[0, c_i]
        ax_b = axes[1, c_i]
        ax_c = axes[2, c_i]
        ax_a.axhline(30.0, color="#94A3B8", ls=":", lw=0.80, zorder=1)
        ax_b.axhline(30.0, color="#94A3B8", ls=":", lw=0.80, zorder=1)

        for lab in ARCH_LIST:
            m = (np.isclose(ntgs, ntg)) & (labels == lab)
            col, ls = ARCH_COLOR[lab], ARCH_LS[lab]
            for ax, x, arr in ((ax_a, days_30d, bhp_30d[m]),
                               (ax_b, yrs_20y, bhp_20y[m]),
                               (ax_c, yrs_post, bhp_post[m])):
                q25, q50, q75 = np.percentile(arr, [25, 50, 75], axis=0)
                ax.fill_between(x, q25, q75, color=col, alpha=0.10, edgecolor="none", zorder=2)
                ax.plot(x, q50, color=col, ls=ls, lw=1.55,
                        label=lab if (c_i == 0 and ax is ax_a) else None, zorder=4)

        ntg_key = round(float(ntg), 2)
        if ntg_key in INSET_CFG:
            cfg = INSET_CFG[ntg_key]
            ax_in = ax_a.inset_axes(cfg["bounds"])
            for lab in ARCH_LIST:
                m = (np.isclose(ntgs, ntg)) & (labels == lab)
                ax_in.plot(days_30d, np.median(bhp_30d[m], axis=0),
                           color=ARCH_COLOR[lab], ls=ARCH_LS[lab], lw=1.25)
            ax_in.set_xlim(0, 30)
            ax_in.set_ylim(*cfg["ylim"])
            ax_in.set_xticks([0, 15, 30])
            ax_in.set_yticks(cfg["yticks"])
            ax_in.set_yticklabels([cfg["fmt"].format(y) for y in cfg["yticks"]])
            ax_in.tick_params(labelsize=6.3, pad=1.2)
            ax_in.grid(True, axis="y", ls="--", lw=0.35, alpha=0.6)
            for sp in ax_in.spines.values():
                sp.set_color("#8C96A0")
                sp.set_linewidth(0.55)

        ax_a.set_title(f"NTG = {ntg:.2f}", fontsize=9.0, fontweight="bold", pad=6)
        ax_a.set_xlim(0, 30)
        ax_a.set_xticks([0, 10, 20, 30])
        ax_a.set_ylim(19.5, 31.5)
        ax_a.set_yticks([20, 22, 24, 26, 28, 30])

        ax_b.set_xlim(0, 20)
        ax_b.set_xticks([0, 5, 10, 15, 20])
        ax_b.set_ylim(19.5, 31.5)
        ax_b.set_yticks([20, 22, 24, 26, 28, 30])

        ax_c.set_xlim(20, 120)
        ax_c.set_xticks([20, 40, 60, 80, 100, 120])
        ax_c.set_ylim(20.0, 25.5)
        ax_c.set_yticks([20, 21, 22, 23, 24, 25])
        ax_c.set_xlabel("Time (years)")

        if c_i == 0:
            ax_a.set_ylabel("BHP, 0–30 d (MPa)")
            ax_b.set_ylabel("BHP, 0–20 yr (MPa)")
            ax_c.set_ylabel("BHP, 20–120 yr (MPa)")
            ax_a.text(-0.34, 1.07, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold")
            ax_b.text(-0.34, 1.05, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold")
            ax_c.text(-0.34, 1.05, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold")
            ax_a.text(29.0, 30.22, "30 MPa cap", ha="right", va="bottom", fontsize=6.8, color="#64748B")
        if c_i == 2:
            ax_a.set_xlabel("Time (days)")
            ax_b.set_xlabel("Time (years)")

        clean_ax(ax_a, grid_axis="y")
        clean_ax(ax_b, grid_axis="y")
        clean_ax(ax_c, grid_axis="y")

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.52, 0.995), fontsize=9.0)
    fig.tight_layout(rect=[0.01, 0.0, 1.0, 0.962], h_pad=0.95, w_pad=0.55)
    save_all(fig, "Fig04_fr_pressure")


def make_fig06() -> None:
    d = np.load(DATA / "fp_rate_mass_120_ts.npz", allow_pickle=True)
    ntgs = d["ntgs"]
    labels = d["labels"]
    days = d["days_20y"]
    yrs = days / 365.25
    q_k = d["q_20y"]
    m_kt = d["m_20y"]

    early_mask = days <= 30.001
    days_e = days[early_mask]
    q_e = q_k[:, early_mask]

    fig, axes = plt.subplots(3, 5, figsize=(10.4, 7.1), sharey="row")
    for c_i, ntg in enumerate(NTGS):
        ax_e, ax_q, ax_m = axes[0, c_i], axes[1, c_i], axes[2, c_i]
        ax_e.axhline(5.0, color="#94A3B8", ls=":", lw=0.80, zorder=1)
        ax_q.axhline(5.0, color="#94A3B8", ls=":", lw=0.80, zorder=1)
        ax_m.axhline(68.27, color="#94A3B8", ls=":", lw=0.80, zorder=1)

        for lab in ARCH_LIST:
            m = (np.isclose(ntgs, ntg)) & (labels == lab)
            col, ls = ARCH_COLOR[lab], ARCH_LS[lab]
            for ax, x, arr in ((ax_e, days_e, np.clip(q_e[m], 0.05, None)),
                               (ax_q, yrs, np.clip(q_k[m], 0.05, None)),
                               (ax_m, yrs, m_kt[m])):
                q25, q50, q75 = np.percentile(arr, [25, 50, 75], axis=0)
                ax.fill_between(x, q25, q75, color=col, alpha=0.11, edgecolor="none", zorder=2)
                ax.plot(x, q50, color=col, ls=ls, lw=1.55,
                        label=lab if (c_i == 0 and ax is ax_e) else None, zorder=4)

        ax_e.set_title(f"NTG = {ntg:.2f}", fontsize=9.0, fontweight="bold", pad=6)
        ax_e.set_xscale("log")
        ax_e.set_yscale("log")
        ax_e.set_xlim(0.01, 30.0)
        ax_e.set_xticks([0.01, 0.1, 1, 10])
        ax_e.set_xticklabels(["0.01", "0.1", "1", "10"])
        ax_e.set_ylim(0.2, 800)
        ax_e.set_yticks([1, 10, 100])

        ax_q.set_yscale("log")
        ax_q.set_xlim(0, 20)
        ax_q.set_xticks([0, 5, 10, 15, 20])
        ax_q.set_ylim(0.2, 800)
        ax_q.set_yticks([1, 10, 100])

        ax_m.set_xlim(0, 20)
        ax_m.set_xticks([0, 5, 10, 15, 20])
        ax_m.set_ylim(0, 205)
        ax_m.set_yticks([0, 50, 100, 150, 200])
        ax_m.set_xlabel("Time (years)")

        if c_i == 0:
            ax_e.set_ylabel(r"Rate, 0.01–30 d ($10^3$ sm$^3$ d$^{-1}$)")
            ax_q.set_ylabel(r"Rate, 0–20 yr ($10^3$ sm$^3$ d$^{-1}$)")
            ax_m.set_ylabel("Cumulative CO$_2$ (kt)")
            ax_e.text(-0.34, 1.07, "a", transform=ax_e.transAxes, fontsize=10.5, fontweight="bold")
            ax_q.text(-0.34, 1.05, "b", transform=ax_q.transAxes, fontsize=10.5, fontweight="bold")
            ax_m.text(-0.34, 1.05, "c", transform=ax_m.transAxes, fontsize=10.5, fontweight="bold")
        if c_i == 2:
            ax_e.set_xlabel("Time (days, log scale)")
            ax_q.set_xlabel("Time (years)")

        for ax in (ax_e, ax_q, ax_m):
            clean_ax(ax, grid_axis="y")

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.52, 0.995), fontsize=9.0)
    fig.tight_layout(rect=[0.01, 0.0, 1.0, 0.962], h_pad=0.95, w_pad=0.55)
    save_all(fig, "Fig06_fp_injection")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["fig2", "fig3", "fig4", "fig8", "all"], default="all")
    args = ap.parse_args()
    if args.only in ("fig2", "all"):
        make_fig02()
    if args.only in ("fig3", "all"):
        make_fig03()
    if args.only in ("fig4", "all"):
        make_fig04()
    if args.only in ("fig8", "all"):
        make_fig06()


if __name__ == "__main__":
    main()
