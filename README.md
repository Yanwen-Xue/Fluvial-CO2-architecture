# Meandering-River Sandbody Architecture and CO$_2$ Geological Storage

Data, configuration, analysis, and figure-reproduction scripts accompanying the manuscript:

> **Meandering-river sandbody architecture affects CO$_2$ injection and plume migration across net-to-gross ratios**  
> Yanwen Xue, Le Zhang, Xinfeng Cai, Bin Lu\*, Zhibo Li, Huanwei Shi, Xiang Wang, Jun Li, Xudong Jing  
> *Submitted to Journal of Hydrology*  
> (\*Corresponding author: `lubin2026@nju.edu.cn`)

---

## Overview

This study investigates how meandering-river sandbody architecture controls well-scale CO$_2$ injection performance and reservoir-scale vertical plume migration across five target net-to-gross (NTG) ratios (0.12, 0.24, 0.31, 0.40, and 0.50) and three sandbody architectures (`Ribbon`, `Standard`, and `Sheet`; FLUMY `ISBX` = 20, 80, and 160).

- **120 static three-dimensional geological models** generated with FLUMY (`1500 × 1500 × 45 m` heterogeneous reservoir at `10 × 10 × 1 m` resolution, embedded in a closed `3500 × 3500 × 95 m` domain with a 1 km lateral buffer, 30 m caprock, and 20 m underburden; burial depth `1955.5–2000.5 m`).
- **240 baseline compositional multiphase simulations** in CMG-GEM 2024.20 (20 years injection + 100 years post-injection) pairing fixed-rate (`5000 sm³/d`, 30 MPa max BHP) and fixed-pressure (`26 MPa` constant BHP) injection controls across all 120 realizations.
- **Diagnostic and multiphase robustness checks**: gas saturation threshold sensitivity (`Sg >= 0.02, 0.05, 0.10`), near-well sampling radius checks (`30, 60, 90 m`), and **32 paired fixed-rate simulations** at NTG 0.31 and 0.40 (`Ribbon` and `Sheet`) incorporating facies-specific Brooks–Corey drainage capillary pressure and Carlson–Land gas relative permeability hysteresis.

---

## Repository Structure

```text
Fluvial-CO2-architecture/
├── config/
│   └── prod_config_v1.py                    # Grid, petrophysics, well & solver settings
├── data/
│   ├── baseline/
│   │   ├── static_120.csv                   # Static geometry, connectivity (C_geo), and near-well metrics (n = 120)
│   │   ├── fig1_selected_models.csv         # Representative NTG 0.40 realizations for Fig. 3
│   │   ├── master_240.csv                   # Full dynamic responses & audit metrics for all 240 baseline runs
│   │   ├── group_results_30.csv             # Group medians and IQRs across 5 NTG x 3 architectures x 2 controls
│   │   ├── contrasts_ribbon_minus_sheet.csv # Directional Ribbon - Sheet contrasts & 10,000-resample bootstrap 95% CIs
│   │   ├── layer_gas_y20_240.csv            # 15-layer cumulative wellbore gas entry profiles at year 20
│   │   ├── upper_zone_mass_fr_48.csv        # Net CO2 mass above completion (years 20 & 120; FR NTG 0.31 & 0.40)
│   │   ├── fp_core_pressure_t40_24.csv      # Reservoir-averaged pressure evolution (years 0-20; FP NTG 0.40)
│   │   ├── paired_k39.csv                   # Paired FR vs. FP arrival comparison (+10 m above completion by year 20)
│   │   ├── paired_k39_by_arch.csv           # Paired arrival breakdown by architecture
│   │   ├── buffer_crossing_20261224.csv     # Lateral buffer CO2 mass containment audit
│   │   └── anchor_verification.json         # Petrophysical facies-anchor verification
│   ├── sensitivity/
│   │   ├── s1_threshold_240_runs.csv        # Saturation threshold sensitivity (Sg >= 0.02, 0.05, 0.10; n = 240)
│   │   ├── s1_threshold_90_groups.csv       # Group summaries across saturation thresholds
│   │   ├── s1_threshold_contrasts.csv       # Ribbon - Sheet contrasts across saturation thresholds
│   │   ├── r1_radius_120_models.csv         # Near-well sandstone fractions at 30, 60, and 90 m radii (n = 120)
│   │   ├── r1_radius_15_groups.csv          # Group medians across near-well sampling radii
│   │   ├── s2_parameter_table.csv           # Facies-specific capillary pressure & Carlson-Land hysteresis parameters
│   │   ├── s2_gem_swt_sgt_tables.json       # Relative permeability (tabulated at 21 saturation points) & Pc tables
│   │   ├── s2_zero_inj_summary.csv          # Zero-injection hydrostatic equilibrium verification
│   │   ├── s2_32_paired_vs_baseline.csv     # Paired S2 vs. baseline comparison (n = 32 runs at NTG 0.31 & 0.40)
│   │   ├── s2_4groups_summary.csv           # Group summary table for S2 vs. baseline (Table 3)
│   │   └── s2_32_by_rpt.csv                 # Rock-type-resolved CO2 trapping & saturation audit
│   └── figure_data/
│       ├── fr_bhp_120_ts.npz                # Aligned 120-run FR BHP time series (0-30 d, 0-20 yr, 20-120 yr)
│       ├── fp_rate_mass_120_ts.npz          # Aligned 120-run FP injection rate & cumulative mass time series
│       ├── fig08_timedepth_48runs.npz       # Layer-resolved free-phase CO2 mass & entry fractions (n = 48)
│       ├── fig08_6groups_summary.csv        # Group summary metadata for Fig. 6
│       ├── v4_seed2101_fields.npz           # Seed-2101 plan & Y=0 section Sg fields for Figs. 5 and 9
│       └── v4_scale_meta.json               # Shared saturation scale metadata for Figs. 5 and 9
└── scripts/
    ├── modeling/                            # FLUMY static model builder & CMG-GEM batch runner
    ├── analysis/                            # Ensemble statistics & paired bootstrap contrast extraction
    ├── sensitivity/                         # S1, R1, zero-injection equilibrium, and S2 workflow scripts
    └── figures/                             # Publication figure & LaTeX table generation scripts
```

---

## Reproducing Manuscript Tables and Figures

All tables and most figures reproduce directly from the archived CSV/JSON/NPZ files in `data/` without requiring raw 3D `.sr3` simulator archives:

| Manuscript Item | Script | Required Data |
|---|---|---|
| **Table 1 & Table 2** | `python scripts/figures/make_tables.py` | `data/baseline/` |
| **Fig. 2** (Petrophysics & drainage relperm) | `python scripts/figures/plot_fig02_03_04_06.py --only fig2` | `data/sensitivity/s2_gem_swt_sgt_tables.json` |
| **Fig. 4** (Fixed-rate BHP, 0–30 d, 0–20 yr, 20–120 yr) | `python scripts/figures/plot_fig02_03_04_06.py --only fig4` | `data/figure_data/fr_bhp_120_ts.npz` |
| **Fig. 5 & Fig. 9** (FR & FP plume morphology, 1:1 plan, 52× VE) | `python scripts/figures/plot_fig05_07_plume.py` | `data/figure_data/v4_seed2101_fields.npz` |
| **Fig. 6** (Layer gas entry & time–depth redistribution) | `python scripts/figures/plot_fig08_timedepth.py` | `data/figure_data/fig08_timedepth_48runs.npz` |
| **Fig. 8** (Fixed-pressure rate & cumulative mass, 3-row) | `python scripts/figures/plot_fig02_03_04_06.py --only fig8` | `data/figure_data/fp_rate_mass_120_ts.npz` |
| **Fig. 10** (2×2 capillary pressure, hysteresis & top arrivals) | `python scripts/figures/plot_fig09_multiphase_physics.py` | `data/sensitivity/` |
| **Fig. 3a–b & Fig. 7** (3D facies cross-sections & 6-timestep Y–Z) | `plot_fig02_03_04_06.py`, `plot_fig_mechanism_yz.py` | Requires 3D model/SR3 directory via `FLUVIAL_CO2_PROD_ROOT` |

Outputs are written to `outputs/tables/` and `outputs/figures/`.

---

## Software Requirements & Raw Simulation Data

- **Python workflow** (`scripts/analysis/`, `scripts/figures/`): Python 3.10+, `numpy`, `pandas`, `scipy`, `matplotlib`, `h5py`.
- **Geological & flow simulation** (`scripts/modeling/`, `scripts/sensitivity/`): Re-running the full 3D ensemble requires licensed installations of **FLUMY (v8.7)** and **CMG-GEM (2024.20)**. Set the environment variable `FLUVIAL_CO2_PROD_ROOT` to point to your local simulation directory when invoking raw-archive preprocessing scripts (`prep_*.py`, `analyze.py`, or `scripts/sensitivity/*.py`).
- **Raw 3D binary outputs**: Full 3D CMG-GEM `.sr3` spatial archives (~500 GB total across 272 runs) exceed GitHub file-size limits and are available from the corresponding author upon reasonable request or can be regenerated from the archived `config/` and `scripts/` files.

---

## License

This repository is released under the [MIT License](LICENSE).
