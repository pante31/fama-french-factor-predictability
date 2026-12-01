"""Task 1.1: read the two raw files, check them and build the estimation dataset.

The raw files in data/ are never modified: every transformation happens here.

Timing (project sheet, eq. (1)): f_{t+1} = x_t' theta + u_{t+1}.
Both files are first cut to the common period Jul 1963 - Dec 2025 and only
then lagged, so no observation outside the common period enters. The result
has T = 749 rows: targets Aug 1963 - Dec 2025, predictors Jul 1963 - Nov 2025.
"""
import numpy as np
import pandas as pd

import config as C
from checks import record


def _read_monthly(path):
    """Read a monthly csv with a 'date' column 'YYYY-MM' into a PeriodIndex."""
    df = pd.read_csv(path)
    df.index = pd.PeriodIndex(df.pop("date").astype(str), freq="M")
    df.index.name = "month"
    return df


def load_ff(path=C.FF_FILE):
    """Fama-French 5 factors (% per month); -99.99 marks a missing value."""
    ff = _read_monthly(path).rename(columns=C.FF_RENAME)
    n_code = int((ff == C.FF_MISSING_CODE).to_numpy().sum())
    ff = ff.mask(ff == C.FF_MISSING_CODE)          # -99.99 -> NaN
    return ff, n_code


def load_gw(path=C.GW_FILE):
    """Goyal-Welch monthly predictors (raw units: decimals, ep in logs)."""
    return _read_monthly(path)


def cut(df, start=C.SAMPLE_START, end=C.SAMPLE_END):
    return df.loc[pd.Period(start, "M"):pd.Period(end, "M")].copy()


def _consecutive(index):
    """True if a PeriodIndex is strictly monthly, with no gaps or duplicates."""
    steps = np.diff(index.asi8)
    return index.is_unique and bool(np.all(steps == 1))


def build_dataset():
    """Return the estimation dataset and the cut raw files.

    data : DataFrame indexed by the target month t+1, with the five factors
           (% per month) and the five predictors of month t (ep in logs,
           the others x100); column 'z_month' records the predictor month.
    """
    ff_raw, n_code_full = load_ff()
    gw_raw = load_gw()

    # 1) cut both files to the common period, before any lag
    ff, gw = cut(ff_raw), cut(gw_raw)
    n_months = 12 * (2025 - 1963) + (12 - 7) + 1                 # = 750
    record("1.1", "months in common period (FF, GW)",
           f"{len(ff)}, {len(gw)}",
           passed=(len(ff) == len(gw) == n_months and ff.index.equals(gw.index)
                   and _consecutive(ff.index)))

    # 2) missing values: -99.99 codes in the FF file, NaN in the GW columns used
    n_code_cut = int(ff.isna().to_numpy().sum())
    gw_cols = C.PREDICTORS + ["BAA", "AAA", "lty", "Rfree", "E12", "Index"]
    n_nan_gw = int(gw[gw_cols].isna().to_numpy().sum())
    record("1.1", "FF missing codes -99.99 (whole file / common period)",
           f"{n_code_full} / {n_code_cut}", passed=(n_code_cut == 0))
    record("1.1", "GW missing values in common period", f"{n_nan_gw}",
           passed=(n_nan_gw == 0))

    # 3) identities in the GW file (raw decimal units)
    d_dfy = float((gw["dfy"] - (gw["BAA"] - gw["AAA"])).abs().max())
    d_tms = float((gw["tms"] - (gw["lty"] - gw["tbl"])).abs().max())
    d_ep = float((gw["ep"] - np.log(gw["E12"] / gw["Index"])).abs().max())
    record("1.1", "max |dfy - (BAA - AAA)|", d_dfy, tol=C.TOL)
    record("1.1", "max |tms - (lty - tbl)|", d_tms, tol=C.TOL)
    record("1.1", "max |ep - log(E12/Index)|", d_ep, tol=C.TOL)

    # 4) risk-free rate: FF RF (% per month, 2 decimals) vs GW Rfree (decimal),
    #    same month. Agreement is judged against half the rounding unit of RF.
    d_rf = float((ff["RF"] / 100.0 - gw["Rfree"]).abs().max())
    record("1.1", "max |RF/100 - Rfree| (same month)", d_rf, tol=0.5e-4)
    # the same comparison one month off is far worse: the timing is the same
    d_rf_lag = float((ff["RF"] / 100.0 - gw["Rfree"].shift(1)).abs().max())

    # 5) predictors in the units of the project sheet, then the one-month lag
    z = pd.DataFrame({k: gw[k] * C.SCALE[k] for k in C.PREDICTORS})
    data = pd.concat([ff[C.FACTORS], z.shift(1)], axis=1).iloc[1:]
    data["z_month"] = data.index - 1
    T = len(data)
    record("1.1", "T (target months Aug 1963 - Dec 2025)", f"{T}",
           passed=(T == C.T_EXPECTED
                   and str(data.index[0]) == "1963-08"
                   and str(data.index[-1]) == "2025-12"
                   and str(data["z_month"].iloc[0]) == "1963-07"
                   and str(data["z_month"].iloc[-1]) == "2025-11"
                   and not data[C.FACTORS + C.PREDICTORS].isna().any().any()))

    info = {"T": T, "n_code_full": n_code_full, "n_code_cut": n_code_cut,
            "n_nan_gw": n_nan_gw, "d_dfy": d_dfy, "d_tms": d_tms,
            "d_ep": d_ep, "d_rf": d_rf, "d_rf_lag": d_rf_lag}
    return data, ff, gw, info
