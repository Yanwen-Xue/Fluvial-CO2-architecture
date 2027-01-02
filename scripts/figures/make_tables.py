# -*- coding: utf-8 -*-
"""Generate LaTeX Table 1 and Table 2 directly from verified baseline CSVs."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "data/baseline" if (ROOT / "data/baseline").exists() else ROOT / "analysis/results"
TAB_DIR = ROOT / "outputs/tables" if (ROOT / "data/baseline").exists() else ROOT / "latex/tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


def write_table1() -> None:
    tex = r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.15}
\caption{Simulation design, geological ensemble, and physical input parameters for the 2000~m meandering-river baseline.}
\label{tab:params}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lll@{}}
\toprule
Category & Parameter & Value and units \\
\midrule
Domain \& grid
  & Full simulation domain ($X \times Y \times Z$) & $3500 \times 3500 \times 95$~m ($162 \times 162 \times 50$ cells) \\
  & Heterogeneous reservoir & $1500 \times 1500 \times 45$~m ($150 \times 150 \times 45$; $10 \times 10 \times 1$~m) \\
  & Lateral closed buffer (4 sides, 6 cells/side) & 1000~m/side (widths 20, 40, 80, 160, 320, 380~m outward) \\
  & Overburden caprock / underburden seal & 30~m ($3 \times 10$~m) / 20~m ($2 \times 10$~m); closed outer boundaries \\
  & Reservoir depth range / reference datum & 1955.5--2000.5~m / 2000.0~m \\
\addlinespace[2pt]
Geological ensemble
  & Target net-to-gross ratio (NTG) & 0.12, 0.24, 0.31, 0.40, 0.50 ($|\mathrm{NTG}_{\mathrm{real}}-\mathrm{NTG}| \le 0.006$) \\
  & Sandbody architectures (FLUMY ISBX) & Ribbon (20), Standard (80), Sheet (160) \\
  & Realizations per group & 8 realizations per group (common random seeds); 120 static models total \\
  & FLUMY internal 45~m sampling window & 6--50~m (NTG 0.12--0.40); 1--45~m (NTG 0.50$^*$) \\
\addlinespace[2pt]
Petrophysics
  & Channel sand ($\phi$ center / bounds; $K_{\mathrm{anchor}}$; $\sigma_{\log}$) & 0.20 (0.16--0.24); 100~mD; 0.40 \\
  & Levee/silt ($\phi$ center / bounds; $K_{\mathrm{anchor}}$; $\sigma_{\log}$) & 0.14 (0.11--0.17); 2.0~mD; 0.40 \\
  & Fine-grained low-$k$ ($\phi$ center / bounds; $K_{\mathrm{anchor}}$; $\sigma_{\log}$) & 0.08 (0.05--0.11); 0.01~mD; 0.35 \\
  & Permeability law \& anisotropy & $k_h = (K_{\mathrm{anchor}}/\phi_c^4)\phi^4 10^{\sigma_{\log}Z}$; $k_v/k_h = 0.1$ \\
  & Lateral buffer ($\phi$; $k_h / k_v$) & 0.08; 0.01 / 0.001~mD \\
  & Caprock \& underburden seals ($\phi$; $k_h / k_v$) & 0.05; $10^{-4}$ / $10^{-5}$~mD \\
\addlinespace[2pt]
Initial \& fluid state
  & Initial pressure, temperature \& $S_w$ at 2000~m & 20.0~MPa (hydrostatic), 75.0~$^\circ$C, $S_w = 0.999$ \\
  & Brine salinity / rock compressibility & 0.34~mol~kg$^{-1}$ / $6.0 \times 10^{-7}$~kPa$^{-1}$ \\
  & Equation of state \& dissolution & Peng--Robinson EOS; Henry's law aqueous CO$_2$ solubility \\
  & Relative permeability, $P_c$, hysteresis & Drainage relative permeability tabulated at 21 saturation points; $P_c = 0$; no hysteresis \\
\addlinespace[2pt]
Well \& schedule
  & Central vertical injector (W1) completion & 15 consecutive layers (1970.5--1985.5~m depth) \\
  & Fixed-rate (FR) control & 5000~standard~m$^3$~d$^{-1}$ with 30.0~MPa max BHP limit \\
  & Fixed-pressure (FP) control & 26.0~MPa constant flowing BHP \\
  & Timeline & 20~yr injection + 100~yr post-injection (120~yr total; 240 runs) \\
\bottomrule
\end{tabular}%
}
\begin{flushleft}
\scriptsize $^*$All extracted 45~m intervals were mapped onto the same reservoir grid with identical reservoir depths (1955.5--2000.5~m), completion depths (1970.5--1985.5~m), and vertical distances to the reservoir top; only the internal vertical extraction window within the 60~m FLUMY deposit differs at NTG 0.50. $K_{\mathrm{anchor}}$ denotes the power-law anchor at $\phi_c$, not the realized sample mean.
\end{flushleft}
\end{table}
"""
    (TAB_DIR / "table1_params.tex").write_text(tex.strip() + "\n", encoding="utf-8")


def write_table2() -> None:
    df_c = pd.read_csv(RES / "contrasts_ribbon_minus_sheet.csv")
    df_g = pd.read_csv(RES / "group_results_30.csv")

    ntgs = [0.12, 0.24, 0.31, 0.40, 0.50]

    def fmt_diff(mode: str, metric: str, ntg: float, dec: int) -> str:
        r = df_c[(df_c["mode"] == mode) & (df_c["metric"] == metric) & (df_c["target_ntg"] == ntg)].iloc[0]
        d = r["diff_R_minus_S"]
        lo = r["boot_ci_lo"]
        hi = r["boot_ci_hi"]
        sign = "+" if d > 0 else ("" if d == 0 else "$-$")
        d_abs = abs(d)
        lo_s = f"{lo:+.{dec}f}".replace("-", "$-$")
        hi_s = f"{hi:+.{dec}f}".replace("-", "$-$")
        return f"{sign}{d_abs:.{dec}f} [{lo_s}, {hi_s}]"

    def fmt_k39(mode: str, ntg: float) -> str:
        vals = []
        for lab in ("Ribbon", "Standard", "Sheet"):
            v = int(df_g[(df_g["mode"] == mode) & (df_g["target_ntg"] == ntg) & (df_g["label"] == lab)]["hit39_y20_n"].iloc[0])
            vals.append(str(v))
        return " / ".join(vals)

    rows_a = []
    rows_b = []
    for ntg in ntgs:
        lbl = f"{ntg:.2f}"
        rows_a.append(
            f"  {lbl} & {fmt_diff('fr', 'bhp_max30_MPa', ntg, 2)} & {fmt_diff('fp', 'cum_kt_well', ntg, 1)} \\\\"
        )
        rows_b.append(
            f"  {lbl} & {fmt_k39('fr', ntg)} & {fmt_k39('fp', ntg)} \\\\"
        )

    tex = (
        r"""\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{7pt}
\renewcommand{\arraystretch}{1.15}
\caption{Summary of architecture contrasts across target net-to-gross (NTG) ratios ($n = 8$ realizations per group).}
\label{tab:contrasts}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcc@{}}
\toprule
\multicolumn{3}{@{}l}{\textbf{Panel A: Directional median differences (Ribbon minus Sheet) with seed-block bootstrap 95\% CI}} \\
\midrule
Target NTG & FR: early peak BHP difference (MPa) & FP: cumulative mass difference (kt) \\
\midrule
"""
        + "\n".join(rows_a)
        + r"""
\midrule
\multicolumn{3}{@{}l}{\textbf{Panel B: Realizations advancing $\ge 10$~m above the completion by year 20 (of $n = 8$)}} \\
\midrule
Target NTG & FR (Ribbon / Standard / Sheet) & FP (Ribbon / Standard / Sheet) \\
\midrule
"""
        + "\n".join(rows_b)
        + r"""
\bottomrule
\end{tabular}%
}
\begin{flushleft}
\footnotesize Panel A reports the difference between group medians ($\mathrm{median}_{\mathrm{Ribbon}} - \mathrm{median}_{\mathrm{Sheet}}$) for 0--30~d maximum BHP under fixed-rate (FR) control and 20-year cumulative injected mass under fixed-pressure (FP) control, with 95\% percentile intervals from 10{,}000 bootstrap resamples paired by the eight common random seeds. At NTG 0.12 and 0.24, the 30~MPa FR limit caps individual peaks (12/24 and 6/24 runs, respectively). Panel B reports the number of realizations in which the plume reached at least 10~m above the perforated interval by the end of injection ($n = 8$ per group, Ribbon / Standard / Sheet order, $S_g \ge 0.05$).
\end{flushleft}
\end{table}
"""
    )
    (TAB_DIR / "table2_contrasts.tex").write_text(tex.strip() + "\n", encoding="utf-8")


def main() -> None:
    write_table1()
    write_table2()
    print("Generated latex/tables/table1_params.tex and table2_contrasts.tex")


if __name__ == "__main__":
    main()
