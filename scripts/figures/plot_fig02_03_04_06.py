# -*- coding: utf-8 -*-
"""Production plotting script for Fig. 2 (petrophysics & drainage relperm), Fig. 3 (architecture & C_geo),
Fig. 4 (fixed-rate BHP matrix), and Fig. 6 (fixed-pressure rate & cumulative mass matrix).

Outputs directly to F:/paper2/manuscript_new/draw_figures/figures/ (.pdf, .png, .svg).
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROD = ROOT.parent / "connectivity_study/03_production_2000m_v1/prod_2000m_v1_20261223"
if not PROD.is_dir():
    PROD = Path(r"F:\paper2\connectivity_study\03_production_2000m_v1\prod_2000m_v1_20261223")

RES = ROOT / "analysis/results"
DATA = ROOT / "draw_figures/figure_data"
OUT = ROOT / "draw_figures/figures"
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
    swt_fr = grab_relperm_table(fr_dat, "*SWT")
    sgt_fr = grab_relperm_table(fr_dat, "*SGT")
    swt_fp = grab_relperm_table(fp_dat, "*SWT")
    sgt_fp = grab_relperm_table(fp_dat, "*SGT")
    assert np.allclose(swt_fr, swt_fp) and np.allclose(sgt_fr, sgt_fp)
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
    ax_d.set_title("Drainage relative permeability (21 nodes)", loc="left", fontsize=9.2, fontweight="normal", pad=5)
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
    cmap_cgeo = trunc_cmap("YlGnBu", 0.05, 0.88)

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
    im_c = ax_h.imshow(mat_c, cmap=cmap_cgeo, vmin=0.0, vmax=1.0, aspect="auto")
    for r_i in range(3):
        for c_i in range(5):
            v = mat_c[r_i, c_i]
            ax_h.text(c_i, r_i, f"{v:.2f}", ha="center", va="center", fontsize=8.4,
                      fontweight="bold", color="white" if v > 0.62 else "#1A2027")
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
    cb_c.set_ticks([0.0, 0.5, 1.0])
    cb_c.outline.set_linewidth(0.55)

    save_all(fig, "Fig03_architecture")


def make_fig04() -> None:
    d = np.load(DATA / "fr_bhp_120_ts.npz", allow_pickle=True)
    ntgs = d["ntgs"]
    labels = d["labels"]
    days_30d = d["days_30d"]
    yrs_20y = d["days_20y"] / 365.25
    bhp_30d = d["bhp_30d"]
    bhp_20y = d["bhp_20y"]

    fig, axes = plt.subplots(2, 5, figsize=(10.2, 5.2), sharey="row")
    for c_i, ntg in enumerate(NTGS):
        ax_top = axes[0, c_i]
        ax_bot = axes[1, c_i]
        ax_top.axhline(30.0, color="#94A3B8", ls=":", lw=0.75, zorder=1)
        ax_bot.axhline(30.0, color="#94A3B8", ls=":", lw=0.75, zorder=1)

        for lab in ARCH_LIST:
            m = (np.isclose(ntgs, ntg)) & (labels == lab)
            col, ls = ARCH_COLOR[lab], ARCH_LS[lab]
            for row_v in bhp_30d[m]:
                ax_top.plot(days_30d, row_v, color=col, lw=0.45, alpha=0.22, zorder=2)
            for row_v in bhp_20y[m]:
                ax_bot.plot(yrs_20y, row_v, color=col, lw=0.45, alpha=0.22, zorder=2)
            ax_top.plot(days_30d, np.median(bhp_30d[m], axis=0), color=col, ls=ls, lw=1.45,
                        label=lab if c_i == 0 else None, zorder=4)
            ax_bot.plot(yrs_20y, np.median(bhp_20y[m], axis=0), color=col, ls=ls, lw=1.45, zorder=4)

        if ntg >= 0.30:
            ax_in = ax_top.inset_axes([0.33, 0.36, 0.63, 0.50])
            for lab in ARCH_LIST:
                m = (np.isclose(ntgs, ntg)) & (labels == lab)
                ax_in.plot(days_30d, np.median(bhp_30d[m], axis=0),
                           color=ARCH_COLOR[lab], ls=ARCH_LS[lab], lw=1.15)
            ax_in.set_xlim(0, 30)
            ax_in.set_ylim(19.95, 21.35)
            ax_in.set_xticks([0, 15, 30])
            ax_in.set_yticks([20.0, 20.6, 21.2])
            ax_in.tick_params(labelsize=6.2, pad=1.2)
            ax_in.grid(True, axis="y", ls="--", lw=0.35, alpha=0.6)
            for sp in ax_in.spines.values():
                sp.set_color("#8C96A0")
                sp.set_linewidth(0.55)

        ax_top.set_title(f"NTG = {ntg:.2f}", fontsize=9.0, fontweight="bold", pad=6)
        ax_top.set_xlim(0, 30)
        ax_top.set_xticks([0, 10, 20, 30])
        ax_top.set_ylim(19.5, 30.8)
        ax_top.set_yticks([20, 22, 24, 26, 28, 30])

        ax_bot.set_xlim(0, 20)
        ax_bot.set_xticks([0, 5, 10, 15, 20])
        ax_bot.set_ylim(19.5, 30.8)
        ax_bot.set_yticks([20, 22, 24, 26, 28, 30])
        ax_bot.set_xlabel("Time (years)")

        if c_i == 0:
            ax_top.set_ylabel("BHP, 0–30 d (MPa)")
            ax_bot.set_ylabel("BHP, 0–20 yr (MPa)")
            ax_top.text(-0.34, 1.07, "a", transform=ax_top.transAxes, fontsize=10.5, fontweight="bold")
            ax_bot.text(-0.34, 1.05, "b", transform=ax_bot.transAxes, fontsize=10.5, fontweight="bold")
            ax_top.text(29.0, 30.18, "30 MPa cap", ha="right", va="bottom", fontsize=6.6, color="#64748B")
        if c_i == 2:
            ax_top.set_xlabel("Time (days)")

        clean_ax(ax_top, grid_axis="y")
        clean_ax(ax_bot, grid_axis="y")

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.52, 1.015), fontsize=9.0)
    fig.tight_layout(rect=[0.01, 0.0, 1.0, 0.955], h_pad=1.05, w_pad=0.55)
    save_all(fig, "Fig04_fr_pressure")


def make_fig06() -> None:
    d = np.load(DATA / "fp_rate_mass_120_ts.npz", allow_pickle=True)
    ntgs = d["ntgs"]
    labels = d["labels"]
    yrs = d["days_20y"] / 365.25
    q_k = d["q_20y"]
    m_kt = d["m_20y"]

    fig, axes = plt.subplots(2, 5, figsize=(10.2, 5.1), sharex=True)
    for c_i, ntg in enumerate(NTGS):
        ax_q = axes[0, c_i]
        ax_m = axes[1, c_i]
        ax_q.axhline(5.0, color="#64748B", ls=":", lw=0.85,
                     label=r"Fixed rate ($5 \times 10^3$ sm$^3$ d$^{-1}$)" if c_i == 0 else None)
        ax_m.axhline(68.27, color="#64748B", ls=":", lw=0.85)

        for lab in ARCH_LIST:
            m = (np.isclose(ntgs, ntg)) & (labels == lab)
            col, ls = ARCH_COLOR[lab], ARCH_LS[lab]
            qa, ma = q_k[m], m_kt[m]
            q_med, q_25, q_75 = np.median(qa, axis=0), np.percentile(qa, 25, axis=0), np.percentile(qa, 75, axis=0)
            m_med, m_25, m_75 = np.median(ma, axis=0), np.percentile(ma, 25, axis=0), np.percentile(ma, 75, axis=0)

            ax_q.fill_between(yrs, np.maximum(q_25, 0.12), q_75, color=col, alpha=0.13, edgecolor="none")
            ax_q.plot(yrs, np.maximum(q_med, 0.12), color=col, ls=ls, lw=1.35,
                      label=lab if c_i == 0 else None)
            ax_m.fill_between(yrs, m_25, m_75, color=col, alpha=0.13, edgecolor="none")
            ax_m.plot(yrs, m_med, color=col, ls=ls, lw=1.35)

        ax_q.set_yscale("log")
        ax_q.set_ylim(0.15, 950.0)
        ax_q.set_xlim(0, 20)
        ax_q.set_title(f"NTG = {ntg:.2f}", fontsize=9.0, fontweight="bold", pad=5)

        ax_m.set_ylim(0, 178)
        ax_m.set_yticks([0, 40, 80, 120, 160])
        ax_m.set_xticks([0, 5, 10, 15, 20])
        ax_m.set_xlabel("Time (years)")

        if c_i == 0:
            ax_q.set_ylabel(r"Injection rate ($10^3$ sm$^3$ d$^{-1}$)")
            ax_m.set_ylabel(r"Cumulative CO$_2$ (kt)")
            ax_q.text(-0.34, 1.07, "a", transform=ax_q.transAxes, fontsize=10.5, fontweight="bold")
            ax_m.text(-0.34, 1.05, "b", transform=ax_m.transAxes, fontsize=10.5, fontweight="bold")
        else:
            ax_q.set_yticklabels([])
            ax_m.set_yticklabels([])
        clean_ax(ax_q, grid_axis="y")
        clean_ax(ax_m, grid_axis="y")

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    order = [1, 2, 3, 0]
    fig.legend([handles[i] for i in order], [leg_labels[i] for i in order],
               loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.51, 1.015), fontsize=8.8)
    fig.tight_layout(rect=[0.01, 0.0, 1.0, 0.955], h_pad=0.85, w_pad=0.50)
    save_all(fig, "Fig06_fp_injection")


def main() -> None:
    make_fig02()
    make_fig03()
    make_fig04()
    make_fig06()


if __name__ == "__main__":
    main()
