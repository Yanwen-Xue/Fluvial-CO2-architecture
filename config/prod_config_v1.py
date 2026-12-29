# -*- coding: utf-8 -*-
"""Single source of truth for FLUMY-GEM 2000 m Formal Production Baseline (v1).

Defines the frozen grid geometry, 2000 m petrophysical property model, closed-buffer boundary,
well operating controls, and high-precision CPR-AMG solver configuration.
"""
import pathlib
import numpy as np

VERSION = "prod_2000m_v1_20261223"
PROD_ROOT = pathlib.Path(r"F:\paper2\connectivity_study\03_production_2000m_v1\prod_2000m_v1_20261223")
MODELS_DIR = PROD_ROOT / "models_flumy_45"
DECKS_DIR = PROD_ROOT / "decks"
RUNS_DIR = PROD_ROOT / "runs"
SINGLE_CHK_DIR = PROD_ROOT / "single_repeat_check"
TABLES_DIR = PROD_ROOT / "tables"
FIGURES_DIR = PROD_ROOT / "figures"
LOGS_DIR = PROD_ROOT / "logs"

GEM_EXE = pathlib.Path(r"D:\CMG2024\GEM\2024.20\Win_x64\EXE\gm202420.exe")
TPL_RELPERM_DAT = pathlib.Path(r"D:\CMG2024\GEM\2024.20\TPL\gmc\gmgmc093.dat")

# --- Grid & Depth Geometry ---
NCORE = 150
CORE_DX = 10.0
CORE_DY = 10.0
CORE_DZ = 1.0
CORE_NZ = 45

BUF_W = [380.0, 320.0, 160.0, 80.0, 40.0, 20.0]  # 1000 m closed buffer on all 4 sides
NBUF = len(BUF_W)  # 6
NF = NCORE + 2 * NBUF  # 162
assert abs(sum(BUF_W) - 1000.0) < 1e-9 and NF == 162

UND_DK = [10.0, 10.0]         # 2x10 m underburden (CMG K=1..2)
CAP_DK = [10.0, 10.0, 10.0]   # 3x10 m caprock (CMG K=48..50)
NZ = len(UND_DK) + CORE_NZ + len(CAP_DK)  # 50
DK = np.concatenate([UND_DK, np.full(CORE_NZ, CORE_DZ), CAP_DK])
CORE_I0, CORE_I1 = NBUF, NBUF + NCORE         # 6..156 (CMG I,J = 7..156)
CORE_K0, CORE_K1 = len(UND_DK), len(UND_DK) + CORE_NZ  # 2..47 (CMG K = 3..47)
SEAL_K_INDICES = [0, 1, NZ - 3, NZ - 2, NZ - 1]

# Depths: reservoir top = 1955.5 m, base = 2000.5 m; K=1 cell center = 2015.5 m
DEPTH1_M = 2015.50
REF_DEPTH_M = 2000.0
REF_PRES_KPA = 20000.0
TRES_C = 75.0
SALINITY_MOLAL = 0.34
CPOR_KPA_INV = 6.0e-7

# --- Well W1 (Fixed center well, natural deposition preserved; 60 m descriptive only) ---
WELL_NAME = "W1"
CORE_WI = 75  # 0-based core index
CORE_WJ = 75
CMG_WI = NBUF + CORE_WI + 1  # 82 (1-based)
CMG_WJ = NBUF + CORE_WJ + 1  # 82 (1-based)
CORE_PERF_K0, CORE_PERF_K1 = 15, 30       # 0-based core k=15..29 (15 layers)
CMG_PERF_K1, CMG_PERF_K2 = 18, 32         # 1-based CMG K=18..32 (1970.5-1985.5 m)
assert CMG_WI == 82 and CMG_WJ == 82
assert CORE_PERF_K0 + CORE_K0 + 1 == CMG_PERF_K1
assert CORE_PERF_K1 + CORE_K0 == CMG_PERF_K2

# --- Well Operating Constraints (Both FR and FP include *REPEAT) ---
FR_MAX_STG_SM3D = 5000.0
FR_MAX_BHP_KPA = 30000.0
FP_MAX_BHP_KPA = 26000.0

# --- Timeline (20 yr injection + 100 yr post-injection) ---
INJ_START_YEAR = 2030
INJ_END_YEAR = 2050
SIM_END_YEAR = 2150
INJ_DURATION_DAYS = 7305.0

# --- External Buffer & Seal Properties ---
BUF_PHI = 0.08
BUF_KH_MD = 0.01
BUF_KV_MD = 0.001

SEAL_PHI = 0.05
SEAL_KH_MD = 0.0001
SEAL_KV_MD = 0.00001

# --- Facies Grouping & 2000 m Heterogeneous Petrophysics ---
# Every valid FLUMY code must belong to exactly one group; unrecognized codes raise ValueError.
SAND_CODES = (1, 2, 3, 5)
LEVEE_CODES = (7,)
CREVASSE_CODES = (4, 6)       # tracked separately in QC; grouped into low-k fine-grained for flow
MUD_OTHER_CODES = (8, 9)
FINE_LOWK_CODES = (4, 6, 8, 9)
ALL_VALID_FACIES_CODES = frozenset(SAND_CODES + LEVEE_CODES + FINE_LOWK_CODES)

PETRO_NESTS = ((25.0, 1.5, 0.55), (8.0, 1.2, 0.30), (2.5, 1.0, 0.15))
PHI_CENTER = {"sand": 0.20, "levee": 0.14, "fine_lowk": 0.08}
PHI_BOUNDS = {"sand": (0.16, 0.24), "levee": (0.11, 0.17), "fine_lowk": (0.05, 0.11)}
GRAIN_AMP = 0.02
SIG_PHI = {"sand": 0.025, "levee": 0.020, "fine_lowk": 0.015}
K_ANCHOR_MD = {"sand": 100.0, "levee": 2.0, "fine_lowk": 0.01}
SIG_LOG = {"sand": 0.40, "levee": 0.40, "fine_lowk": 0.35}
POWER_N = 4.0
Z_CAP = 3.0
KV_KH_RATIO = 0.1
PETRO_PHI_SEED = 2024
PETRO_K_SEED = 77

# --- Locked CPR-AMG High-Precision Solver ---
SOLVER_NUMERICAL_BLOCK = """*NUMERICAL
CHECKRB ON
SDEGREE 2
*NORM *PRESS 1000
*MAXCHANGE *PRESS 10000
*NORM *SATUR 0.15
*MAXCHANGE *SATUR 0.5
*CONVERGE *PRESS 0.001
*CONVERGE *HC 0.0001
*CONVERGE *WATER 0.0001
*ITERMAX 200
*NORTH 100
*COMBINATIVE *ON
*PRECC 1.0e-6
*DTMIN 1.0e-6
*DTMAX 365
"""

# --- Formal 120-Model Matrix (Pre-Registered) ---
TARGET_NTGS = (0.12, 0.24, 0.31, 0.40, 0.50)
ARCHITECTURES = (
    ("poor",     "Ribbon",   20),
    ("standard", "Standard", 80),
    ("good",     "Sheet",    160),
)
GEO_SEEDS = (2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108)
FLUMY_HMAX = 3.0
NTG_TOL = 0.006
# Fixed deposit thickness & common 45-layer window verified across 0.12-0.50 NTG
FLUMY_ZUL = 60.0
FLUMY_ZB_COMMON = -10.0
FLUMY_ZT_COMMON = 75.0
WINDOW_IDX0 = 16   # z_center = 6.0 m .. 50.0 m (45 layers, z_iface = 5.5 .. 50.5 m)
WINDOW_IDX1 = 61

# --- Internal Review Thresholds ---
AUDIT_MAX_ABS_MBE_PCT = 0.01
AUDIT_MAX_ABS_INV_ERR_PCT = 0.05
AUDIT_FIRST_WINDOW_DAYS = 30.0
SG_PLUME_THRESH = 0.05
