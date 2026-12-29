# Fluvial Sandbody Architecture and CO$_2$ Geological Storage

Data, configuration, analysis, and figure-reproduction scripts accompanying the manuscript:

> **Fluvial sandbody architecture affects CO$_2$ injection and vertical plume migration differently across net-to-gross ratios**  
> Yanwen Xue, Le Zhang, Xinfeng Cai, Bin Lu\*, Zhibo Li, Huanwei Shi, Jun Li, Xudong Jing  
> *Submitted to Journal of Hydrology*  
> (\*Corresponding author: `lubin2026@nju.edu.cn`)

---

## Overview

This study investigates how meandering-fluvial sandbody architecture controls well-scale CO$_2$ injection performance and reservoir-scale vertical plume migration across five target net-to-gross (NTG) ratios (0.12, 0.24, 0.31, 0.40, and 0.50) and three lateral channel-belt extension styles (`Ribbon`, `Standard`, and `Sheet`; FLUMY `ISBX` = 20, 80, and 160).

- **120 static three-dimensional geological models** generated with FLUMY (`1500 × 1500 × 45 m` fluvial core at `10 × 10 × 1 m` resolution, embedded in a closed `3500 × 3500 × 95 m` domain with a 1 km lateral buffer, 30 m caprock, and 20 m underburden; burial depth `1955.5–2000.5 m`).
- **240 baseline compositional multiphase simulations** in CMG-GEM (20 years injection + 100 years post-injection) pairing fixed-rate (`5000 sm³/d`, 30 MPa max BHP) and fixed-pressure (`26 MPa` constant BHP) injection controls across all 120 realizations.
- **Diagnostic and multiphase robustness checks**: gas saturation threshold sensitivity (`Sg ≥ 0.02, 0.05, 0.10`), near-well sampling radius checks (`30, 60, 90 m`), and **32 paired fixed-rate simulations** at NTG 0.31 and 0.40 (`Ribbon` and `Sheet`) incorporating facies-specific Brooks–Corey drainage capillary pressure and Carlson–Land gas relative permeability hysteresis.

---

## Repository Structure

```text
Fluvial-CO2-architecture/
├── config/
│   └── prod_config_v1.py               # Single source of truth for grid, petrophysics, well & solver settings
├── data/
│   ├── baseline/
│   │   ├── static_120.csv              # Static geometry, connectivity (C_geo), and near-well properties (n = 120)
│   │   ├── master_240.csv              # Full dynamic responses & numerical audit metrics for all 240 baseline runs
│   │   ├── group_results_30.csv        # Group medians and IQRs across 5 NTG × 3 architectures × 2 controls
│   │   ├── contrasts_ribbon_minus_sheet.csv # Directional Ribbon - Sheet contrasts & 10,000-resample bootstrap 95% CIs
│   │   ├── layer_gas_y20_240.csv       # 15-layer cumulative wellbore gas entry profiles at year 20
│   │   ├── upper_zone_mass_fr_48.csv   # Net CO2 mass above completion (years 20 & 120; FR NTG 0.31 & 0.40)
│   │   ├── fp_core_pressure_t40_24.csv # Core-averaged pressure evolution (years 0-20; FP NTG 0.40)
│   │   ├── paired_k39.csv              # Paired FR vs. FP arrival comparison (+10 m above completion by year 20)
│   │   ├── paired_k39_by_arch.csv      # Paired arrival breakdown by architecture
│   │   ├── buffer_crossing_20261224.csv# Lateral buffer CO2 mass containment audit
│   │   └── anchor_verification.json    # Petrophysical facies-anchor verification
│   └── sensitivity/
│       ├── s1_threshold_240_runs.csv   # Saturation threshold sensitivity (Sg >= 0.02, 0.05, 0.10; n = 240)
│       ├── s1_threshold_90_groups.csv  # Group summaries across saturation thresholds
│       ├── s1_threshold_contrasts.csv  # Ribbon - Sheet contrasts across saturation thresholds
│       ├── r1_radius_120_models.csv    # Near-well sandstone fractions at 30, 60, and 90 m radii (n = 120)
│       ├── r1_radius_15_groups.csv     # Group medians across near-well sampling radii
│       ├── s2_parameter_table.csv      # Facies-specific capillary pressure & Carlson-Land hysteresis parameters
│       ├── s2_gem_swt_sgt_tables.json  # Exact 21-node SWT/SGT tables input to CMG-GEM
│       ├── s2_zero_inj_summary.csv     # Zero-injection hydrostatic equilibrium verification
│       ├── s2_32_paired_vs_baseline.csv# Paired S2 vs. baseline comparison (n = 32 runs at NTG 0.31 & 0.40)
│       ├── s2_4groups_summary.csv      # Group summary table for S2 vs. baseline (Table 3)
│       └── s2_32_by_rpt.csv            # Rock-type-resolved CO2 trapping & saturation audit
└── scripts/
    ├── modeling/                       # FLUMY static model builder & CMG-GEM batch runner
    ├── analysis/                       # Ensemble statistics & bootstrap contrast extraction
    ├── sensitivity/                    # S1, R1, zero-injection equilibrium, and S2 workflow scripts
    └── figures/                        # Publication figure & LaTeX table generation scripts
```

---

## Software Requirements & Reproducibility Notes

- **Python workflow** (`scripts/analysis/`, `scripts/figures/`): Python 3.10+, `numpy`, `pandas`, `scipy`, `matplotlib`, `h5py`. All summary tables and statistical contrasts can be reproduced directly from the CSV/JSON files in `data/`.
- **Geological & flow simulation** (`scripts/modeling/`, `scripts/sensitivity/`): Re-running the full 3D ensemble requires licensed installations of **FLUMY (v8.7)** and **CMG-GEM (2024.20)**.
- **Raw 3D binary outputs**: Full 3D CMG-GEM `.sr3` spatial archives (~500 GB total across 272 runs) exceed GitHub file-size limits and are available from the corresponding author upon reasonable request or can be regenerated from the archived `config/` and `scripts/` files.

---

## License

This repository is released under the [MIT License](LICENSE).
