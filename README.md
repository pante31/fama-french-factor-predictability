# Predicting Fama–French Factors with Goyal–Welch Variables

An empirical asset-pricing project developed for **10060 Econometrics** in the **MAFINRISK master's program at Bocconi University**, academic year **2026/27**. **Project P08 · Group G08.**

Can macroeconomic and financial predictors forecast next month's Fama–French factor returns? This project investigates the question through individual predictive regressions, a system of five equations, and tests of stability across time. It combines estimators implemented directly in NumPy with numerical verification against `statsmodels`.

**[Read the report](report.pdf)** · **[Explore the notebook](10060_P08_G08_notebook.ipynb)** · **[Reproducibility guide](docs/reproducibility.md)**

> **Data availability:** The two course CSV files and the original LaTeX report sources were not included in the files used to prepare this repository. Add the CSVs to `data/` before running the analysis. The supplied report can be read independently.

## Research question and approach

The baseline model relates each factor return in month $t+1$ to five predictors observed at the end of month $t$:

$$
f_{k,t+1} = \alpha_k + \beta_k^{\top} z_t + u_{k,t+1},
\qquad k \in \{\mathrm{MKT},\mathrm{SMB},\mathrm{HML},\mathrm{RMW},\mathrm{CMA}\}.
$$

The analysis asks whether the predictors matter individually and jointly, whether apparent predictability operates through the market factor, and whether the relationships persist across different periods.

| Stage | Analysis |
| --- | --- |
| 1. Data | Align monthly observations; verify missing values, spreads, and risk-free rates; summarize persistence and correlations. |
| 2. Individual factors | Estimate OLS regressions; compare classical, HC2, and Newey–West inference; measure the economic size of fitted expected returns. |
| 3. Five-factor system | Implement stacked OLS and feasible GLS/SUR; test restrictions across equations; study gains from SUR with different regressors. |
| 4. Market channel | Add the contemporaneous market return and decompose predictive slopes into direct and market-mediated components. |
| 5. Stability | Compare pre-1990 and post-1990 estimates; examine 2016–2025; use placebo simulations to assess test size. |

## Main findings

The [report](report.pdf) finds that predictability is **jointly significant, economically modest, and unstable over time**:

- **Weak fit for individual factors:** In-sample $R^2$ ranges from approximately **0.96% to 1.85%**. Which individual factor appears predictable depends on the covariance estimator.
- **Stronger evidence in the system:** The joint null that all 25 predictive slopes are zero is rejected at the 1% level with classical, robust, and Newey–West covariances. The default spread is the most consistent predictor across the system tests.
- **Changing relationships:** Slopes differ across the pre-1990 and post-1990 samples. The last decade, 2016–2025, provides no evidence of predictability after placebo calibration.
- **Finite-sample inference matters:** In the 120-month placebo experiment, the uncorrected robust system Wald test rejects a true null in **42.4%** of 500 draws at a nominal 5% level.

These are in-sample results. The project does not evaluate out-of-sample forecasting performance, and persistent predictors remain a limitation for inference.

## Data and timing

The analysis uses the course-provided monthly snapshots `ff5_monthly.csv` and `goyal_welch_monthly.csv`.

The five return series are **MKT** (market excess return, `Mkt-RF` in the input), **SMB** (size), **HML** (value), **RMW** (profitability), and **CMA** (investment).

| Predictor | Description | Transformation in the analysis |
| --- | --- | --- |
| `ep` | Log earnings–price ratio | Used as supplied, in logs |
| `tms` | Term spread: long-term government yield minus Treasury-bill rate | Multiplied by 100 |
| `tbl` | Treasury-bill rate | Multiplied by 100 |
| `dfy` | Default spread: BAA minus AAA corporate bond yield | Multiplied by 100 |
| `ntis` | Net equity issuance | Multiplied by 100 |

Both input files are restricted to **July 1963–December 2025 before lagging**. Predictors from **July 1963–November 2025** are paired with factor returns from **August 1963–December 2025**, giving **749 monthly observations**. Factor returns remain in percent per month.

See [data/README.md](data/README.md) for the required columns and file format.

## Repository structure

The layout follows the original project organization:

| Path | Purpose |
| --- | --- |
| [`10060_P08_G08_notebook.ipynb`](10060_P08_G08_notebook.ipynb) | Accompanying interactive analysis; outputs cleared for a clean starting point |
| [`code/`](code/) | Modular analysis, estimators, numerical checks, and report-output generation |
| [`data/`](data/) | Location for the two original course CSVs; includes input documentation |
| [`overleaf/`](overleaf/) | Report workspace: generated `figures/` and `tables/`; location for the original `main.tex`, `references.bib`, and `sections/` |
| [`report.pdf`](report.pdf) | Public copy of the supplied report |
| [`requirements.txt`](requirements.txt) | Core Python dependencies |
| [`docs/`](docs/) | Reproducibility details and GitHub setup instructions |

The original CSVs, `overleaf/main.tex`, `overleaf/references.bib`, and section sources must be added from the original project. Empty output directories are retained with `.gitkeep` files.

## Getting started

### 1. Set up Python

Use **Python 3.10 or later**. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

### 2. Add the input data

Copy the unmodified course snapshots to:

- `data/ff5_monthly.csv`
- `data/goyal_welch_monthly.csv`

Use the original snapshots to reproduce the report. Revised source data can change estimates and cause the report-specific assertions to fail.

### 3. Run the report-generation pipeline

```bash
python code/run_all.py
```

The script runs all five stages, checks numerical identities and statements made in the report, and writes LaTeX tables, numerical macros, and PDF figures to `overleaf/tables/` and `overleaf/figures/`. A failed check stops execution. **It does not compile or overwrite `report.pdf`.** The Python pipeline does not require LaTeX.

### 4. Open the notebook, optionally

Jupyter is an optional dependency:

```bash
python -m pip install jupyterlab
python -m jupyterlab 10060_P08_G08_notebook.ipynb
```

Launch it from the repository root and run cells in order. The notebook is an accompanying implementation with different output names and a different placebo seed. Use `code/run_all.py` for the pipeline associated with the report; see the [implementation differences](docs/reproducibility.md#notebook-and-modular-scripts).

## Reproducibility

- OLS, covariance estimators, SUR, and restriction tests are implemented directly in NumPy and checked against `statsmodels` within the task modules.
- The modular pipeline uses fixed placebo seeds **10060**, **10061**, and **10062**, including an additional **20,000-draw** calibration run.
- Paths in the modular code are resolved relative to the repository, and the raw data files are read without modification.
- Generated numerical macros keep the LaTeX report's text and tables synchronized when the original report sources are present.

The [reproducibility guide](docs/reproducibility.md) lists the modules, generated outputs, and validation limits of this prepared copy.

## Authors and academic context

**Group G08:** Christos Bouras, Lorenzo Dotti, Quynh Anh Pham, and Alessandro Tutone.

Prepared as a group project for **10060 Econometrics**, **MAFINRISK**, **Bocconi University**, **2026/27**. The report contains the full methodological discussion, references, and original AI-use statement. Its public copy omits student identifiers and unfilled contribution-statement placeholders; the empirical analysis is unchanged.
