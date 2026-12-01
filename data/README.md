# Input data

Place the two **unmodified course snapshots** in this directory. The CSVs were shown in the original folder screenshot but were not attached when this repository was prepared; no replacement data have been generated or downloaded.

| File | Required columns |
| --- | --- |
| `ff5_monthly.csv` | `date`, `Mkt-RF`, `SMB`, `HML`, `RMW`, `CMA`, `RF` |
| `goyal_welch_monthly.csv` | `date`, `ep`, `tms`, `tbl`, `dfy`, `ntis`, `BAA`, `AAA`, `lty`, `Rfree`, `E12`, `Index` |

Additional columns are allowed. Each CSV must have a header and a `date` column formatted as `YYYY-MM`. Within July 1963–December 2025, observations must appear in chronological order, with exactly one observation per month and no gaps. The scripts do not automatically sort or deduplicate the inputs.

## Units and validation

- Fama–French factor returns and `RF` are in percent per month. The code treats `-99.99` as a missing-value marker.
- Goyal–Welch predictors are supplied in their original units: `ep` is already a log ratio; `tms`, `tbl`, `dfy`, and `ntis` are decimal values multiplied by 100 inside the code.
- The modular pipeline also verifies `dfy = BAA - AAA`, `tms = lty - tbl`, `ep = log(E12 / Index)`, and the agreement of `RF / 100` with `Rfree` in the same month.
- Both datasets are cut to the common sample before the one-month predictor lag is applied. The estimation dataset has 749 observations.

The analysis reads these files without modifying them. A newer download may differ from the course snapshot and is not guaranteed to reproduce the report's estimates or pass its report-specific assertions.
