"""Task 1.2: summary statistics, predictor correlations and the figure.

Outputs (all in overleaf/):
  tables/t1_summary.tex    Table 1  summary statistics with first-order autocorrelation
  tables/t1_corr.tex       Table 2  correlations of the predictors
  figures/f1_predictors.pdf Figure 1 standardized predictors
  tables/macros_task1.tex  numbers quoted in the Data section
"""
import math

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                           # no display needed
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MultipleLocator
from statsmodels.tsa.stattools import acf

import config as C
from checks import record, claim
from latex_out import num, sci, month_name, write, write_macros

LABELS = {"MKT": "MKT", "SMB": "SMB", "HML": "HML", "RMW": "RMW", "CMA": "CMA",
          "ep": "ep", "tms": "tms", "tbl": "tbl", "dfy": "dfy", "ntis": "ntis"}


# ------------------------------------------------------------ statistics
def acf1(x):
    """First-order sample autocorrelation (textbook estimator):
    rho_1 = sum_{t=2}^T (x_t - xbar)(x_{t-1} - xbar) / sum_{t=1}^T (x_t - xbar)^2
    """
    xc = np.asarray(x, float) - np.mean(x)
    return float(xc[1:] @ xc[:-1] / (xc @ xc))


def summary_stats(frame):
    """Mean, standard deviation (divisor T-1), min, max and rho_1 per column."""
    out = {}
    for k in frame.columns:
        x = frame[k].to_numpy(float)
        out[k] = {"mean": x.mean(), "sd": x.std(ddof=1), "min": x.min(),
                  "max": x.max(), "ac1": acf1(x)}
    return out


def aux_r2(z):
    """R^2 of each predictor regressed (OLS, with a constant) on the other four.

    Own numpy implementation, checked against statsmodels below.
    """
    import statsmodels.api as sm
    out, gap = {}, 0.0
    for k in z.columns:
        y = z[k].to_numpy(float)
        X = np.column_stack([np.ones(len(z)), z.drop(columns=k).to_numpy(float)])
        b = np.linalg.solve(X.T @ X, X.T @ y)
        e = y - X @ b
        out[k] = 1.0 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
        gap = max(gap, abs(out[k] - sm.OLS(y, X).fit().rsquared))
    record("1.2", "max |aux. R^2 (own) - R^2 (statsmodels)|", gap, tol=C.TOL)
    return out


def half_life(rho):
    """Months for a deviation to halve in an AR(1) with coefficient rho."""
    return math.log(0.5) / math.log(rho)


# ------------------------------------------------------------ tables
def table_summary(stats_f, stats_z):
    head = (r"\begin{tabular}{l rrrr r}" "\n" r"\toprule" "\n"
            r" & Mean & SD & Min & Max & $\hat\rho_1$ \\" "\n" r"\midrule" "\n")
    def rows(stats):
        return "".join(
            f"{LABELS[k]} & {num(s['mean'])} & {num(s['sd'])} & {num(s['min'])} & "
            f"{num(s['max'])} & {num(s['ac1'], 3)} \\\\\n" for k, s in stats.items())
    body = (r"\multicolumn{6}{l}{\emph{Panel A: factors, month $t+1$}} \\" "\n"
            + rows(stats_f) + r"\addlinespace" "\n"
            + r"\multicolumn{6}{l}{\emph{Panel B: predictors, month $t$}} \\" "\n"
            + rows(stats_z))
    return head + body + r"\bottomrule" "\n" r"\end{tabular}" "\n"


def table_corr(corr):
    keys = list(corr.columns)
    head = (r"\begin{tabular}{l " + "r" * len(keys) + "}\n" r"\toprule" "\n"
            + " & " + " & ".join(LABELS[k] for k in keys) + r" \\" "\n" r"\midrule" "\n")
    body = ""
    for i, a in enumerate(keys):
        cells = [num(corr.loc[a, b]) if j < i else ("1" if j == i else "")
                 for j, b in enumerate(keys)]
        body += LABELS[a] + " & " + " & ".join(cells) + r" \\" "\n"
    return head + body + r"\bottomrule" "\n" r"\end{tabular}" "\n"


# ------------------------------------------------------------ figure
# Fixed colour per predictor (categorical slots of a validated palette) plus a
# line style, so that the series are told apart also in black-and-white print.
STYLE = {"ep":   ("#2a78d6", "-"),  "tms":  ("#eb6834", ":"),
         "tbl":  ("#1baf7a", "--"), "dfy":  ("#eda100", "-"),
         "ntis": ("#e87ba4", "--")}
PANELS = [("(a) Valuation and interest rates", ["ep", "tbl", "tms"]),
          ("(b) Credit spread and equity issuance", ["dfy", "ntis"])]


def figure_predictors(z, months, path):
    """z: predictors; months: the month t in which each row was observed."""
    zs = (z - z.mean()) / z.std(ddof=1)
    dates = pd.PeriodIndex(months).to_timestamp(how="end")
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"],
                         "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8.5})
    # same vertical scale in both panels, wide enough for the largest |z|
    ylim = (np.floor(zs.min().min()) - 0.25, np.ceil(zs.max().max()) + 0.25)
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 3.0), sharex=True)
    for ax, (title, keys) in zip(axes, PANELS):
        ax.axhline(0, color="#8a8984", lw=0.6)
        for k in keys:
            color, ls = STYLE[k]
            ax.plot(dates, zs[k], color=color, ls=ls, lw=1.1, label=LABELS[k])
        ax.set_title(title, loc="left")
        ax.set_ylabel("standardized")
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(MultipleLocator(2))
        ax.grid(axis="y", color="#e4e3df", lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        # legend above the plotting area, so it never covers the data
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=len(keys),
                  frameon=False, handlelength=2.6, columnspacing=1.2,
                  borderaxespad=0.0)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(10, month=1, day=1))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlim(dates[0], dates[-1])
    fig.tight_layout(h_pad=0.8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None})   # byte-stable reruns
    plt.close(fig)


# ------------------------------------------------------------ main
def run(data, gw, info):
    """data: estimation dataset; gw: Goyal-Welch file cut to the common period."""
    f = data[C.FACTORS]
    z = data[C.PREDICTORS]
    stats_f, stats_z = summary_stats(f), summary_stats(z)

    # own autocorrelation estimator vs statsmodels
    gap = max(abs(acf1(data[k]) - acf(data[k], nlags=1, fft=False)[1])
              for k in C.FACTORS + C.PREDICTORS)
    record("1.2", "max |rho_1 (own) - rho_1 (statsmodels acf)|", gap, tol=C.TOL)

    corr = z.corr()
    write(C.TABLES / "t1_summary.tex", table_summary(stats_f, stats_z))
    write(C.TABLES / "t1_corr.tex", table_corr(corr))
    figure_predictors(z, data["z_month"], C.FIGURES / "f1_predictors.pdf")

    # largest |correlation| among the pairs other than the two large ones
    # quoted in the text (ep-tbl, tbl-tms); dfy-ntis is among them
    quoted = {("ep", "tbl"), ("tms", "tbl")}
    others = [abs(corr.loc[a, b]) for i, a in enumerate(z.columns)
              for b in z.columns[i + 1:] if (a, b) not in quoted and (b, a) not in quoted]
    claim("1.2", "dfy-ntis is not more correlated, in absolute value, than tbl-dfy",
          abs(corr.loc["dfy", "ntis"]) <= abs(corr.loc["tbl", "dfy"]))

    m = {"Tobs": str(info["T"]),
         "sampleTargets": f"{month_name(data.index[0])}--{month_name(data.index[-1])}",
         "samplePredictors": (f"{month_name(data['z_month'].iloc[0])}--"
                              f"{month_name(data['z_month'].iloc[-1])}"),
         "nMonthsCommon": str(info["T"] + 1),
         "nMissFF": str(info["n_code_full"]), "nMissGW": str(info["n_nan_gw"]),
         "maxDiffDfy": sci(info["d_dfy"]), "maxDiffTms": sci(info["d_tms"]),
         "maxDiffEp": sci(info["d_ep"]), "maxDiffRf": sci(info["d_rf"]),
         "maxDiffRfLag": num(100 * info["d_rf_lag"]),
         "maxDiffAcf": sci(gap),
         # the text quotes a bound, not the platform-dependent rounding errors
         "dataTolBound": r"$10^{-14}$",
         "corrEpTbl": num(corr.loc["ep", "tbl"]),
         "corrTblTms": num(corr.loc["tbl", "tms"]),
         "corrDfyNtis": num(corr.loc["dfy", "ntis"]),
         "corrTblDfy": num(corr.loc["tbl", "dfy"]),
         "maxAbsCorrOther": num(max(others)),
         "acMinFactor": num(min(s["ac1"] for s in stats_f.values())),
         "acMaxFactor": num(max(s["ac1"] for s in stats_f.values())),
         "acMinPred": num(min(s["ac1"] for s in stats_z.values()), 3)}
    # extremes of the standardized predictors, dated by the month t they were observed
    zs = (z - z.mean()) / z.std(ddof=1)
    zs.index = data["z_month"]
    for k in C.PREDICTORS:
        cap = k.capitalize()
        m[f"ac{cap}"] = num(stats_z[k]["ac1"], 3)
        m[f"hl{cap}"] = f"{half_life(stats_z[k]['ac1']):.0f}"
        m[f"zmax{cap}"] = num(zs[k].max(), 1)
        m[f"zmin{cap}"] = num(zs[k].min(), 1)
        m[f"datemax{cap}"] = month_name(zs[k].idxmax())
        m[f"datemin{cap}"] = month_name(zs[k].idxmin())

    # collinearity beyond pairs: R^2 of each predictor projected on the other four
    r2 = aux_r2(z)
    worst = max(r2, key=r2.get)
    m["auxRtwoMax"] = num(r2[worst])
    m["auxRtwoMaxVar"] = worst

    # the text says the bill-rate peak and the most inverted curve share a month
    claim("1.1", "dfy, tms, ep and RF identities hold with differences below 1e-14",
          max(info["d_dfy"], info["d_tms"], info["d_ep"], info["d_rf"]) < 1e-14)
    claim("1.2", f"max tbl and min tms in the same month ({m['datemaxTbl']})",
          m["datemaxTbl"] == m["dateminTms"])
    # the text: the two largest |z| of all predictors are the dfy peak and the
    # ep trough, both in the 2008-09 crisis, as are the dfy peak and ntis trough
    crisis = lambda t: pd.Period("2008-08", "M") <= t <= pd.Period("2009-12", "M")
    absz = zs.abs().max().sort_values(ascending=False)   # largest |z| of each predictor
    claim("1.2", "largest |z| by predictor: dfy maximum, then ep minimum, both in 2008-09",
          list(absz.index[:2]) == ["dfy", "ep"]
          and zs["dfy"].max() > 0 > zs["ep"].min()
          and crisis(zs["dfy"].idxmax()) and crisis(zs["ep"].idxmin()))
    claim("1.2", "dfy maximum and ntis minimum both in 2008-09",
          crisis(zs["dfy"].idxmax()) and crisis(zs["ntis"].idxmin()))

    # leverage h_tt = x_t'(X'X)^{-1}x_t of the regressors x_t = (1, z_t')'
    X = np.column_stack([np.ones(len(z)), z.to_numpy(float)])
    h = np.einsum("ij,jk,ik->i", X, np.linalg.inv(X.T @ X), X)
    order = np.argsort(h)[::-1]
    months = data["z_month"].to_numpy()
    in_crisis = [pd.Period("2008-08", "M") <= months[i] <= pd.Period("2009-12", "M")
                 for i in order]
    n_top = in_crisis.index(False)             # leading run of crisis months
    top = sorted(months[order[:n_top]])
    m["nTopLeverage"] = str(n_top)
    m["topLeverageFrom"] = month_name(top[0])
    m["topLeverageTo"] = month_name(top[-1])
    m["hMax"] = num(h[order[0]], 3)
    m["hMaxDate"] = month_name(months[order[0]])
    m["hMaxRatio"] = num(h[order[0]] / h.mean(), 1)
    m["Kreg"] = str(X.shape[1])

    # the 2008-09 trough of ep comes from earnings, not prices (raw GW E12)
    window = gw.loc["2008-08":"2009-12", "E12"]
    m["eTwelveStart"] = f"{window.iloc[0]:.0f}"
    m["eTwelveStartDate"] = month_name(window.index[0])
    m["eTwelveMin"] = f"{window.min():.0f}"
    m["eTwelveMinDate"] = month_name(window.idxmin())
    write_macros("macros_task1", m)
    return {"stats_f": stats_f, "stats_z": stats_z, "corr": corr}
