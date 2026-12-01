"""Project-wide constants: paths, sample, variable names and units.

Every path is built from the location of this file, so the project runs from
any folder on any machine (no absolute paths).
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLES = ROOT / "overleaf" / "tables"
FIGURES = ROOT / "overleaf" / "figures"

FF_FILE = DATA / "ff5_monthly.csv"
GW_FILE = DATA / "goyal_welch_monthly.csv"

# ---------------------------------------------------------------- sample
# Both files are cut to the common period BEFORE lagging (project sheet, hint
# to Task 1): predictors of Jul 1963 predict the returns of Aug 1963.
SAMPLE_START = "1963-07"
SAMPLE_END = "2025-12"
T_EXPECTED = 749                      # Aug 1963 - Dec 2025 target months

# ---------------------------------------------------------------- variables
# Fama-French factors, % per month. MKT is Mkt-RF.
FF_RENAME = {"Mkt-RF": "MKT", "SMB": "SMB", "HML": "HML",
             "RMW": "RMW", "CMA": "CMA", "RF": "RF"}
FACTORS = ["MKT", "SMB", "HML", "RMW", "CMA"]
FF_MISSING_CODE = -99.99

# Goyal-Welch predictors observed at the end of month t.
# ep is a log ratio (not rescaled); the others are decimals in the raw file
# and are multiplied by 100 (project sheet: "all but ep x100").
PREDICTORS = ["ep", "tms", "tbl", "dfy", "ntis"]
SCALE = {"ep": 1.0, "tms": 100.0, "tbl": 100.0, "dfy": 100.0, "ntis": 100.0}

# Numerical tolerance for identities that must hold exactly (floating point).
TOL = 1e-10

# ---------------------------------------------------------------- Task 5
# Sub-samples, by TARGET month (the predictors are one month earlier).
SPLIT = [("1963-08", "1989-12"), ("1990-01", "2025-12")]
LAST_DECADE = ("2016-01", "2025-12")
# Placebo of Task 5.2: 500 draws with a fixed seed (reproducible).
N_PLACEBO = 500
SEED = 10060
# Extra placebo calibrating the Task 5.1 tests: its own seed, so that the
# Task 5.2 draws are exactly those of the sheet's design whatever 5.1 does.
SEED_SPLIT = 10061
# Extra, longer run of the Task 5.2 placebo (same design, its own seed): with
# 500 draws a rejection rate has a Monte Carlo s.e. of about 1 point; 20,000
# draws pin the rates down to about 0.2 points.
N_PLACEBO_LONG = 20000
SEED_LONG = 10062
