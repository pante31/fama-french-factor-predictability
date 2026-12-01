"""Task 2: one factor at a time.

2.1  OLS of each factor f_{k,t+1} on x_t = (1, z_t')', coded in ols.py, with
     classical and HC2 covariances verified against statsmodels. Slopes, HC2 t
     statistics, R^2, classical F and HC2 Wald tests that the five slopes are 0.
     Robustness (not required by the sheet): Newey-West Wald, because the
     residuals are autocorrelated.
2.2  Economic size: SD of the fitted expected return against the mean return,
     share of months with a negative fitted expected return, figure of the two
     factors with the largest SD(fitted)/|mean|, and the investor's gain.

Outputs (overleaf/):
  tables/t2_single.tex     Table 3  slopes, HC2 t statistics, R^2 and tests
  tables/t2_size.tex       Table 4  economic size of the fitted expected returns
  figures/f2_fitted.pdf    Figure 2 fitted expected returns of two factors
  tables/macros_task2.tex  numbers quoted in Section 3
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import statsmodels.api as sm
from scipy import stats

import config as C
from checks import record, claim
from latex_out import num, pval, month_name, write, write_macros
from ols import OLS, wald, slope_selector, nw_lags
from task1 import acf1

MAC = {"MKT": "Mkt", "SMB": "Smb", "HML": "Hml", "RMW": "Rmw", "CMA": "Cma",
       "ep": "Ep", "tms": "Tms", "tbl": "Tbl", "dfy": "Dfy", "ntis": "Ntis"}
ALPHA = 0.05


def design(data):
    """X = [1, ep, tms, tbl, dfy, ntis] (T x 6), rows aligned with the targets."""
    return np.column_stack([np.ones(len(data)), data[C.PREDICTORS].to_numpy(float)])


# ------------------------------------------------------------ 2.1 estimation
def estimate(data):
    X = design(data)
    T, K = X.shape
    R = slope_selector(K)                       # H0: the five slopes are zero
    L = nw_lags(T)
    out = {}
    for k in C.FACTORS:
        m = OLS(X, data[k].to_numpy(float))
        Vc, Vh, Vn = m.cov_classical(), m.cov_hc2(), m.cov_hac(L)
        se_c, se_h = np.sqrt(np.diag(Vc)), np.sqrt(np.diag(Vh))
        F, q, df2, pF = m.f_classical(R)
        W, _, pW = wald(m.theta, Vh, R)
        Wn, _, pWn = wald(m.theta, Vn, R)
        out[k] = {"m": m, "se_c": se_c, "se_h": se_h, "t_c": m.theta / se_c,
                  "t_h": m.theta / se_h, "F": F, "pF": pF, "W": W, "pW": pW,
                  "Wnw": Wn, "pWnw": pWn, "rho_res": acf1(m.resid)}
    return X, R, L, out


def verify(X, R, L, res, data):
    """Own estimators against statsmodels (max absolute gap over the five
    equations) and the F-test identity Wald form = RSS form."""
    gaps = dict.fromkeys(["theta", "se_c", "se_h", "r2", "F", "W", "pW", "hac", "Frss"], 0.0)
    for k in C.FACTORS:
        y, m, r = data[k].to_numpy(float), res[k]["m"], res[k]
        s0 = sm.OLS(y, X).fit()                               # classical
        s2 = sm.OLS(y, X).fit(cov_type="HC2")                 # HC2
        # statsmodels' HAC multiplies by T/(T-K) unless use_correction=False
        sn = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L,
                                                         "use_correction": False})
        wt = s2.wald_test(R, use_f=False, scalar=True)
        upd = {"theta": np.abs(m.theta - s0.params).max(),
               "se_c": np.abs(r["se_c"] - s0.bse).max(),
               "se_h": np.abs(r["se_h"] - s2.bse).max(),
               "r2": abs(m.r2 - s0.rsquared),
               "F": abs(r["F"] - s0.fvalue),
               "W": abs(r["W"] - float(wt.statistic)),
               "pW": abs(r["pW"] - float(wt.pvalue)),
               "hac": np.abs(m.cov_hac(L) - sn.cov_params()).max(),
               "Frss": abs(r["F"] - m.f_classical_rss(R))}
        gaps = {g: max(gaps[g], v) for g, v in upd.items()}
    record("2.1", "max |theta (own) - theta (statsmodels)|", gaps["theta"], tol=C.TOL)
    record("2.1", "max |classical SE (own) - statsmodels|", gaps["se_c"], tol=C.TOL)
    record("2.1", "max |HC2 SE (own) - statsmodels HC2|", gaps["se_h"], tol=C.TOL)
    record("2.1", "max |R^2 (own) - statsmodels|", gaps["r2"], tol=C.TOL)
    record("2.1", "max |classical F (own) - statsmodels fvalue|", gaps["F"], tol=C.TOL)
    record("2.1", "max |F (Wald form) - F (RSS form)|", gaps["Frss"], tol=C.TOL)
    record("2.1", "max |HC2 Wald (own) - statsmodels wald_test|", gaps["W"], tol=C.TOL)
    record("2.1", "max |HC2 Wald p-value (own) - statsmodels|", gaps["pW"], tol=C.TOL)
    record("2.1", f"max |Newey-West cov ({L} lags, own) - statsmodels|", gaps["hac"], tol=C.TOL)


# ------------------------------------------------------------ 2.2 economic size
def ct_gain(r2, S):
    """Campbell-Thompson (2008): proportional increase in the expected return
    (equivalently, in certainty-equivalent utility) of a mean-variance investor
    who scales the position by the fitted expected return instead of holding a
    constant one: R^2 (1 + S^2) / (S^2 (1 - R^2)); approx. R^2 / S^2."""
    r2 = max(r2, 0.0)
    return r2 * (1.0 + S ** 2) / (S ** 2 * (1.0 - r2))


def economic_size(res, data):
    size, gap_sd, gap_mean = {}, 0.0, 0.0
    for k in C.FACTORS:
        m = res[k]["m"]
        f, fit = m.y, m.fitted
        mean, sd, sd_fit = f.mean(), f.std(ddof=1), fit.std(ddof=1)
        S = mean / sd                                        # monthly Sharpe ratio
        # identities of OLS with a constant: mean(fit) = mean(f), sd(fit) = sqrt(R^2) sd(f)
        gap_mean = max(gap_mean, abs(fit.mean() - mean))
        gap_sd = max(gap_sd, abs(sd_fit - np.sqrt(m.r2) * sd))
        size[k] = {"mean": mean, "sd": sd, "S": S, "sd_fit": sd_fit,
                   "ratio": sd_fit / abs(mean), "neg": 100.0 * np.mean(fit < 0),
                   "gain": 100.0 * ct_gain(m.r2, S),
                   "gain_adj": 100.0 * ct_gain(m.r2_adj, S),
                   "fit": pd.Series(fit, index=data.index)}
    record("2.2", "max |mean(fitted) - mean(f)|", gap_mean, tol=C.TOL)
    record("2.2", "max |SD(fitted) - sqrt(R^2) SD(f)|", gap_sd, tol=C.TOL)
    return size


# ------------------------------------------------------------ tables
def table_single(res, L):
    """Slope and HC2 t statistic side by side: two aligned sub-columns per factor."""
    cols = C.FACTORS
    line = lambda label, cells: label + " & " + " & ".join(cells) + r" \\" "\n"
    span = lambda v: rf"\multicolumn{{2}}{{c}}{{{v}}}"        # one cell over both sub-columns
    s = (r"\begin{tabular}{l" + r" r@{\,}l" * len(cols) + "}\n" r"\toprule" "\n"
         + line("", [span(k) for k in cols]) + r"\midrule" "\n")
    for j, p in enumerate(C.PREDICTORS, start=1):
        s += line(p, [f"{num(res[k]['m'].theta[j], 3)} & ({num(res[k]['t_h'][j])})"
                      for k in cols])
    s += r"\midrule" "\n"
    s += line(r"$R^2$ (\%)", [span(num(100 * res[k]["m"].r2)) for k in cols])
    s += line(r"$\bar R^2$ (\%)", [span(num(100 * res[k]["m"].r2_adj)) for k in cols])
    s += r"\addlinespace" "\n"
    for stat, p, label in [("F", "pF", r"$F$"), ("W", "pW", r"$W_{\mathrm{HC2}}$"),
                           ("Wnw", "pWnw", rf"$W_{{\mathrm{{NW}}({L})}}$")]:
        s += line(label + r" [$p$]", [span(f"{num(res[k][stat])} [{pval(res[k][p])}]")
                                      for k in cols])
    return s + r"\bottomrule" "\n" r"\end{tabular}" "\n"


def crisis_share(m, j, mask):
    """FWL decomposition of the HC2 / classical variance ratio of slope j.

    With x_tilde_j the residual of column j on the other columns of X and
    w_t = u_t^2 / (1 - h_tt):  Var_HC2 / Var_classical
        = sum_t x_tilde^2 w_t / (s^2 sum_t x_tilde^2).
    Returns the share of the months in `mask` in sum x_tilde^2 w_t (numerator)
    and in sum x_tilde^2 (denominator), and the ratio of standard errors
    without those months."""
    others = np.delete(m.X, j, axis=1)
    xt = OLS(others, m.X[:, j]).resid
    w = m.resid ** 2 / (1.0 - m.h)
    num_, den_ = xt ** 2 * w, xt ** 2
    s2 = m.rss / (m.T - m.K)
    return {"num": num_[mask].sum() / num_.sum(), "den": den_[mask].sum() / den_.sum(),
            "ratio": np.sqrt(num_.sum() / (s2 * den_.sum())),
            "ratio_ex": np.sqrt(num_[~mask].sum() / (s2 * den_[~mask].sum()))}


def table_size(size):
    head = (r"\begin{tabular}{l rrrrrrr}" "\n" r"\toprule" "\n"
            r" & Mean & $S$ & SD$(\hat f)$ & SD$(\hat f)/|\text{Mean}|$"
            r" & Neg.\ (\%) & Gain (\%) & Gain$_{\bar R^2}$ (\%) \\" "\n" r"\midrule" "\n")
    body = "".join(
        f"{k} & {num(s['mean'])} & {num(s['S'], 3)} & {num(s['sd_fit'])} & "
        f"{num(s['ratio'])} & {num(s['neg'], 1)} & {num(s['gain'], 0)} & "
        f"{num(s['gain_adj'], 0)} \\\\\n" for k, s in size.items())
    return head + body + r"\bottomrule" "\n" r"\end{tabular}" "\n"


# ------------------------------------------------------------ figure
def figure_fitted(size, keys, path):
    """Fitted expected return f_hat_{k,t+1} = x_t' theta_k, dated by the target
    month t+1, for the factors in keys (one panel each, common vertical scale)."""
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"],
                         "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8.5})
    series = {k: size[k]["fit"] for k in keys}
    lo = min(s.min() for s in series.values())
    hi = max(s.max() for s in series.values())
    pad = 0.08 * (hi - lo)
    fig, axes = plt.subplots(len(keys), 1, figsize=(6.3, 2.6), sharex=True)
    for ax, k, tag in zip(axes, keys, "abcdefg"):
        s = series[k]
        dates = s.index.to_timestamp(how="end")
        ax.axhline(0, color="#8a8984", lw=0.6)
        ax.fill_between(dates, s.to_numpy(), 0, where=s.to_numpy() < 0,
                        color="#2a78d6", alpha=0.18, lw=0, label="negative")
        ax.plot(dates, s.to_numpy(), color="#2a78d6", lw=1.0, label="fitted")
        ax.axhline(size[k]["mean"], color="#3d3d3a", lw=0.9, ls="--",
                   label="sample mean")
        ax.set_title(f"({tag}) {k}", loc="left")
        ax.set_ylabel(r"% per month")
        ax.set_ylim(lo - pad, hi + pad)
        ax.grid(axis="y", color="#e4e3df", lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(x) for x in ("fitted", "sample mean", "negative")]
    axes[0].legend([handles[i] for i in order], [labels[i] for i in order],
                   loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=3,
                   frameon=False, handlelength=2.4, columnspacing=1.2,
                   borderaxespad=0.0)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(10, month=1, day=1))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlim(dates[0], dates[-1])
    fig.tight_layout(h_pad=0.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


# ------------------------------------------------------------ main
def run(data):
    X, R, L, res = estimate(data)
    T, K = X.shape
    verify(X, R, L, res, data)
    size = economic_size(res, data)
    top = sorted(C.FACTORS, key=lambda k: size[k]["ratio"], reverse=True)[:2]

    write(C.TABLES / "t2_single.tex", table_single(res, L))
    write(C.TABLES / "t2_size.tex", table_size(size))
    figure_fitted(size, top, C.FIGURES / "f2_fitted.pdf")

    # ---- statements made in the text, asserted so a rerun cannot contradict them
    rej = lambda key, a: {k for k in C.FACTORS if res[k][key] < a}
    claim("2.1", "classical F rejects at 5% for MKT and HML only", rej("pF", ALPHA) == {"MKT", "HML"})
    claim("2.1", "HC2 Wald rejects at 5% for RMW only", rej("pW", ALPHA) == {"RMW"})
    claim("2.1", "HML is the only HC2 p-value between 5% and 10%",
          {k for k in C.FACTORS if ALPHA <= res[k]["pW"] < 0.10} == {"HML"})
    claim("2.1", "no rejection at 1% (F or HC2 Wald)", not rej("pF", 0.01) and not rej("pW", 0.01))
    claim("2.1", "Newey-West Wald rejects for no factor at 5%", not rej("pWnw", ALPHA))
    big_t = {(k, C.PREDICTORS[j - 1]) for k in C.FACTORS for j in range(1, K)
             if abs(res[k]["t_h"][j]) >= 1.96}
    claim("4.1", "tms slopes of SMB and CMA are close to zero: HC2 |t| < 1",
          all(abs(res[k]["t_h"][1 + C.PREDICTORS.index("tms")]) < 1 for k in ("SMB", "CMA")))
    t_mkt = {p: abs(res["MKT"]["t_h"][1 + i]) for i, p in enumerate(C.PREDICTORS)}
    claim("4.1", "market equation: HC2 |t| > 1 for ep, tbl, dfy and < 0.5 for tms, ntis",
          all(t_mkt[p] > 1 for p in ("ep", "tbl", "dfy")) and all(t_mkt[p] < 0.5 for p in ("tms", "ntis")))
    claim("2.1", "HC2 |t| >= 1.96 exactly for tbl in MKT and HML, dfy in SMB, tms and ntis in RMW",
          big_t == {("MKT", "tbl"), ("HML", "tbl"), ("SMB", "dfy"), ("RMW", "tms"), ("RMW", "ntis")})
    ratio_h = {k: res[k]["se_h"] / res[k]["se_c"] for k in C.FACTORS}
    claim("2.1", "HC2 SE of ep above classical in every equation",
          all(ratio_h[k][1] > 1 for k in C.FACTORS))
    claim("2.1", "HC2 below classical SE for tms and ntis in RMW",
          ratio_h["RMW"][2] < 1 and ratio_h["RMW"][5] < 1)
    claim("2.1", "HC2 Wald below 5 x classical F for every factor except RMW",
          {k for k in C.FACTORS if res[k]["W"] > 5 * res[k]["F"]} == {"RMW"})
    # dfy in MKT and HML: the HC2 inflation comes from the 2008-09 crisis months
    j_dfy = 1 + C.PREDICTORS.index("dfy")
    crisis = np.array([pd.Period("2008-08", "M") <= p <= pd.Period("2009-12", "M")
                       for p in data["z_month"]])
    cs = {k: crisis_share(res[k]["m"], j_dfy, crisis) for k in ("MKT", "HML")}
    gap_fwl = max(abs(cs[k]["ratio"] - ratio_h[k][j_dfy]) for k in cs)
    record("2.1", "max |FWL ratio (dfy) - HC2/classical SE ratio|",
           gap_fwl, tol=C.TOL)
    claim("2.1", "dfy in MKT and HML: HC2 ratio > 1, crisis share of numerator > 50%, "
          "ratio without crisis within 0.05 of one",
          all(cs[k]["ratio"] > 1 and cs[k]["num"] > 0.5 and abs(cs[k]["ratio_ex"] - 1) < 0.05
              for k in cs))
    claim("2.1", "residual rho_1 of HML, RMW, CMA > 3/sqrt(T); MKT, SMB < 2/sqrt(T)",
          all(res[k]["rho_res"] > 3 / np.sqrt(T) for k in ("HML", "RMW", "CMA"))
          and all(abs(res[k]["rho_res"]) < 2 / np.sqrt(T) for k in ("MKT", "SMB")))
    claim("2.2", "largest SD(fitted)/|mean|: SMB and HML", top == ["SMB", "HML"])

    # ---- Figure 2 in words: which predictor moves the fitted value.
    # contribution of predictor j to fitted - mean: theta_kj (z_j - mean(z_j))
    z = data[C.PREDICTORS]
    contrib = lambda k, dz: dict(zip(C.PREDICTORS, res[k]["m"].theta[1:] * dz.to_numpy()))
    fit_smb, fit_hml = size["SMB"]["fit"], size["HML"]["fit"]
    t_max_smb, t_min_hml = fit_smb.idxmax(), fit_hml.idxmin()
    c_smb = contrib("SMB", z.loc[t_max_smb] - z.mean())
    c_hml = contrib("HML", z.loc[t_min_hml] - z.mean())
    tens = slice(pd.Period("2010-01", "M"), pd.Period("2019-12", "M"))
    c_tens = contrib("HML", z.loc[tens].mean() - z.mean())
    largest = lambda c: max(c, key=lambda j: abs(c[j]))
    claim("2.2", f"max fitted SMB ({t_max_smb}) and min fitted HML ({t_min_hml}) in 2008-09, "
          "both driven mainly by dfy",
          largest(c_smb) == "dfy" and largest(c_hml) == "dfy"
          and all(pd.Period("2008-09", "M") <= t <= pd.Period("2009-06", "M")
                  for t in (t_max_smb, t_min_hml)))
    claim("2.2", "fitted HML negative in 2010s mainly through tbl",
          largest(c_tens) == "tbl" and c_tens["tbl"] < 0)
    claim("2.2", "dfy slope positive for SMB, negative for HML",
          res["SMB"]["m"].theta[4] > 0 > res["HML"]["m"].theta[4])
    cut = {k: 1 - size[k]["gain_adj"] / size[k]["gain"] for k in C.FACTORS}

    # ---- macros for the text
    m = {"dfDen": str(T - K), "nwLags": str(L),
         "critF": num(stats.f.isf(ALPHA, K - 1, T - K)),
         "critChiFifth": num(stats.chi2.isf(ALPHA, K - 1) / (K - 1)),
         "rTwoMin": num(min(100 * res[k]["m"].r2 for k in C.FACTORS)),
         "rTwoMax": num(max(100 * res[k]["m"].r2 for k in C.FACTORS)),
         "rTwoNull": num(100 * (K - 1) / (T - 1)),
         "seRatioEpMin": num(min(ratio_h[k][1] for k in C.FACTORS)),
         "seRatioEpMax": num(max(ratio_h[k][1] for k in C.FACTORS)),
         "rhoSE": num(1 / np.sqrt(T), 3),
         "topOne": top[0], "topTwo": top[1],
         "ratioMin": num(min(s["ratio"] for s in size.values())),
         "ratioMax": num(max(s["ratio"] for s in size.values())),
         "negMin": num(min(s["neg"] for s in size.values()), 0),
         "negMax": num(max(s["neg"] for s in size.values()), 0),
         "SsqMin": num(min(s["S"] ** 2 for s in size.values()), 3),
         "SsqMax": num(max(s["S"] ** 2 for s in size.values()), 3),
         "gainCutMin": num(100 * min(cut.values()), 0),
         "gainCutMax": num(100 * max(cut.values()), 0),
         "fitMaxSmb": num(fit_smb.max()), "fitMaxSmbDate": month_name(t_max_smb),
         "fitMinHml": num(fit_hml.min()), "fitMinHmlDate": month_name(t_min_hml),
         "negHmlTens": num(100 * (fit_hml.loc[tens] < 0).mean(), 0),
         "contribTblHmlTens": num(-c_tens["tbl"]),       # claimed negative above
         "nCrisis": str(int(crisis.sum())),
         "shareDenCrisis": num(100 * cs["MKT"]["den"], 0),   # same X in every equation
         "shareNumCrisisMkt": num(100 * cs["MKT"]["num"], 0),
         "shareNumCrisisHml": num(100 * cs["HML"]["num"], 0),
         "ratioExCrisisMkt": num(cs["MKT"]["ratio_ex"]),
         "ratioExCrisisHml": num(cs["HML"]["ratio_ex"]),
         "contribDfySmbMax": num(c_smb["dfy"]), "contribDfyHmlMin": num(c_hml["dfy"])}
    for k in C.FACTORS:
        r, s, kk = res[k], size[k], MAC[k]
        m.update({f"rTwo{kk}": num(100 * r["m"].r2), f"rTwoAdj{kk}": num(100 * r["m"].r2_adj),
                  f"Fstat{kk}": num(r["F"]), f"pF{kk}": pval(r["pF"]),
                  f"Wstat{kk}": num(r["W"]), f"pW{kk}": pval(r["pW"]),
                  f"Wnw{kk}": num(r["Wnw"]), f"pWnw{kk}": pval(r["pWnw"]),
                  f"rhoRes{kk}": num(r["rho_res"]),
                  f"ratio{kk}": num(s["ratio"]), f"neg{kk}": num(s["neg"], 0),
                  f"sharpe{kk}": num(s["S"], 3), f"sharpeAnn{kk}": num(np.sqrt(12) * s["S"]),
                  f"gain{kk}": num(s["gain"], 0), f"gainAdj{kk}": num(s["gain_adj"], 0),
                  f"ratioNull{kk}": num(np.sqrt((K - 1) / (T - 1)) / abs(s["S"]))})
        for j, p in enumerate(C.PREDICTORS, start=1):
            pp = MAC[p]
            m.update({f"b{kk}{pp}": num(r["m"].theta[j], 3),
                      f"th{kk}{pp}": num(r["t_h"][j]), f"tc{kk}{pp}": num(r["t_c"][j]),
                      f"seRatio{kk}{pp}": num(ratio_h[k][j])})
    write_macros("macros_task2", m)
    return {"X": X, "res": res, "size": size, "top": top}
