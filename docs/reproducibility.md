# Reproducibility guide

## Report-generation pipeline

Use `python code/run_all.py` for the modular pipeline associated with `report.pdf`. The numerical analysis modules are preserved from the supplied project files.

| Module | Responsibility |
| --- | --- |
| `config.py` | Paths, sample windows, variables, units, and simulation seeds |
| `data.py` | CSV loading, sample alignment, data identities, and one-month timing |
| `task1.py` | Summary statistics, predictor correlations, and standardized-predictor figure |
| `ols.py` | OLS, classical/HC0/HC2/Newey–West covariance matrices, F tests, and Wald tests |
| `system.py` | Equation stacking, SUR/FGLS, and classical/robust/HAC system covariance calculations |
| `task2.py` | Individual-factor regressions, inference, and economic size |
| `task3.py` | System estimation, cross-equation restrictions, and restricted SUR |
| `task4.py` | Market-channel decomposition and conditional system tests |
| `task5.py` | Subsample stability, last-decade estimates, and placebo experiments |
| `checks.py` | Numerical-verification registry and assertions about report statements |
| `latex_out.py` | LaTeX number formatting, table writing, and numerical macros |
| `run_all.py` | Run every stage and write the verification appendix |

## Generated outputs

Paths below are relative to `overleaf/`.

| Output | Content |
| --- | --- |
| `tables/t1_summary.tex` | Table 1: summary statistics and first-order autocorrelations |
| `tables/t1_corr.tex` | Table 2: predictor correlations |
| `figures/f1_predictors.pdf` | Figure 1: standardized predictors |
| `tables/t2_single.tex` | Table 3: single-equation coefficients and inference |
| `tables/t2_size.tex` | Table 4: economic size of fitted expected returns |
| `figures/f2_fitted.pdf` | Figure 2: fitted expected returns for the two factors selected by relative fitted variation |
| `tables/t3_est.tex` | Table 5: system coefficients, robust t statistics, and residual correlations |
| `tables/t3_tests.tex` | Table 6: joint, predictor-specific, and equation-specific restrictions |
| `tables/t3_sur.tex` | Table 7: restricted-system OLS versus SUR |
| `tables/t4_split.tex` | Table 8: omitted-variable/market-channel decomposition |
| `tables/t4_tests.tex` | Table 9: tests before and after controlling for the market |
| `tables/t5_split.tex` | Table 10: subsample results, slope equality, and placebo p-values |
| `tables/t5_last.tex` | Table 11: last-decade estimates and placebo calibration |
| `tables/macros_task1.tex` through `tables/macros_task5.tex` | Numerical macros used in the report's prose |
| `tables/verifications.tex` | Appendix: numerical checks performed during execution |

The pipeline overwrites these outputs. It does not modify the raw CSVs or compile `report.pdf`. Generated `.tex` tables and PDF figures are intentionally allowed by `.gitignore` so they can be committed with the original report sources.

## Numerical checks and report assertions

The pipeline prints numerical verifications as `[OK] Task ...` and raises an error if one fails. Checks include comparisons with `statsmodels`, the equivalence of OLS and SUR with common regressors, alternative covariance calculations, and the omitted-variable decomposition.

It also asserts qualitative statements made in the report, such as which tests reject at 5%. These assertions are specific to the original course data snapshot. A failure after changing the data can reflect a changed empirical result; do not remove an assertion merely to force a successful run.

The standard numerical tolerance is `1e-10`, with some comparisons using their own tolerances. The report lists the original run's verification values in Appendix A.

## Randomness and resource use

| Experiment in the modular pipeline | Draws | Seed |
| --- | --- | --- |
| Last-decade placebo, Task 5.2 | 500 | 10060 |
| Subsample/equality placebo, Task 5.1 | 500 | 10061 |
| Additional last-decade calibration | 20,000 | 10062 |

All seeds and draw counts are defined in `code/config.py`. The last-decade placebo is rerun with the same seed to check that its statistics reproduce exactly. Placebo p-values use `(1 + c) / (1 + B)`, where `c` counts draws at least as large as the observed statistic and `B` is the number of draws.

The literal stacked SUR implementation explicitly constructs a **3,745 × 3,745** matrix, approximately **112 MB** for that matrix alone. Allow additional memory for the remaining arrays and reference-library checks. Runtime depends on the machine, BLAS implementation, and simulation settings; no runtime guarantee is made.

## Notebook and modular scripts

The notebook is an accompanying interactive implementation. Use the modular scripts when reproducing the report's output names and simulation design.

| Aspect | Modular scripts | Notebook |
| --- | --- | --- |
| Launch directory | Paths derived from `code/config.py` | Uses the current working directory; start Jupyter at the repository root |
| Task 1 autocorrelation | Centered full-sample autocovariance ratio, checked against `statsmodels.acf` | Pearson correlation between adjacent observations via `Series.autocorr` |
| Output names | `t1_*.tex`, `t2_*.tex`, and related files listed above | Separate names such as `task1_summary.tex` and `task2_1_results.tex` |
| Task 5.2 placebo seed | 10060 | 2026 |
| Additional calibration | Includes a separate 20,000-draw run | Does not reproduce that modular-pipeline extension |

The prepared notebook has an introductory project note, cleared outputs, reset execution counts, and cleaned notebook metadata. Its analysis-cell source code is preserved. These implementation differences mean its results and generated files should not be described as identical to the modular pipeline.

## Status of this prepared copy

- All 12 supplied Python modules are included under `code/` without changes to their source.
- Dependency minimums are retained. The dependency file does not lock a complete environment, and earlier comments claiming exact cross-version reproduction were removed because they could not be independently verified here.
- The supplied report's analytical pages are retained. The public cover omits student identifiers and unfilled contribution-statement placeholders, while preserving all authors and the AI-use statement.
- The two CSVs and original LaTeX sources were not supplied. End-to-end reproduction and LaTeX compilation require those original files.
- The README's empirical findings summarize the supplied report; they are not results from a new full-data rerun.

## Preparation checks

The prepared copy was checked with Python 3.12.14:

- All 12 Python modules parse successfully and match the supplied source files byte for byte.
- All 33 notebook code cells compile; their analysis source is preserved, and all stored outputs and execution counts are cleared.
- Local Markdown file links resolve within the prepared repository.
- Independent synthetic-data checks pass for OLS coefficients, classical/HC0/HC2/Newey–West covariances, the F-test identity, common-regressor SUR equivalence, restricted SUR block/stacked equivalence, and system covariance calculations.
- Synthetic monthly data pass the loader's 749-observation alignment checks and confirm that month-t predictors are matched with month-t+1 returns without changing the input frames.
- All 14 analytical pages of the public report match the supplied PDF in both extracted text and rendered appearance. The cover was reviewed separately.

The empirical pipeline was **not run end to end**: the original CSVs are missing, and `statsmodels` was not installed or available to install in the preparation environment. The project's embedded comparisons against `statsmodels` therefore still need to be rerun in a complete local environment. These preparation checks do not verify the supplied report's empirical estimates.
