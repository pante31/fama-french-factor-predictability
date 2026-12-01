"""Task 4: does the predictability come through the market?

4.1  For SMB, HML, RMW, CMA add MKT_{t+1} to (1) (the "long" regression,
     coefficient g_k). Omitted-variable formula (exact in sample):
         theta_k = beta_k + theta_MKT * g_k
     with theta_MKT the slopes of the market equation (Task 2/3), beta_k the
     long slopes. Verified numerically, with two further identities (FWL):
     g_k = Cov(u_MKT, u_k)/Var(u_MKT) from the short residuals, and
     beta_k = A X'(f_k - g_k MKT), the predictive slope of the hedged return.
4.2  Tests that the predictors' slopes are zero, without and with MKT_{t+1},
     in the four-equation system (20 slopes) and equation by equation (5).
     The long equations share w_t = (x_t', MKT_{t+1})', so OLS = SUR (verified)
     and V_R is eq. (2) with w_t in place of x_t.

Outputs (overleaf/):
  tables/t4_split.tex      Table 8  short = long + market channel, g_k, R^2
  tables/t4_tests.tex      Table 9  tests without and with MKT_{t+1}
  tables/macros_task4.tex  numbers quoted in Section 5
"""
import numpy as np
import statsmodels.api as sm

import config as C
import system as S
from checks import record, claim
from latex_out import num, pval, write, write_macros
from ols import wald, nw_lags
from task2 import design, MAC

HEDGED = ["SMB", "HML", "RMW", "CMA"]


def wtxt(w):
    return f"{num(w[0])} [{pval(w[2])}]"


def tests(Xr, Yr, n_pred, L):
    """Wald tests that the n_pred predictor slopes (columns 1..n_pred of Xr) are
    zero: jointly in the system and equation by equation, with V_R, the
    classical Sigma kron A and the Newey-West V_R. Columns of Xr beyond n_pred
    (here MKT_{t+1}) are not tested."""
    T, Kr = Xr.shape
    n = Yr.shape[1]
    theta, U = S.ols_eqs([Xr] * n, Yr)
    Sig = U.T @ U / (T - Kr)
    covs = {"R": S.cov_robust(U, Xr), "c": np.kron(Sig, np.linalg.inv(Xr.T @ Xr)),
            "NW": S.cov_hac(U, Xr, L)}
    out = {}
    for name, V in covs.items():
        R = S.selector(n, Kr, [(k, j) for k in range(n) for j in range(1, n_pred + 1)])
        out[name] = {"system": wald(theta, V, R)}
        for k in range(n):
            Rk = S.selector(n, Kr, [(k, j) for j in range(1, n_pred + 1)])
            out[name][HEDGED[k]] = wald(theta, V, Rk)
    return out, theta, U


def table_split(th_s, beta, g, r2_long, sd_ratio):
    """Rows: predictors; for each factor three columns: short slope = long slope
    + market channel."""
    cols = "".join(r" rrr" for _ in HEDGED)
    s = (r"\begin{tabular}{l" + cols + "}\n" r"\toprule" "\n"
         + " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{k}}}" for k in HEDGED) + r" \\" "\n"
         + "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(HEDGED))) + "\n"
         + " & " + " & ".join([r"$\hat\theta_{kj}$ & $\hat\beta_{kj}$ & $\hat b_j\hat g_k$"] * len(HEDGED))
         + r" \\" "\n" r"\midrule" "\n")
    for j, p in enumerate(C.PREDICTORS, start=1):
        cells = []
        for k in HEDGED:
            cells += [num(th_s[k][j], 3), num(beta[k][j], 3), num(th_s["MKT"][j] * g[k], 3)]
        s += p + " & " + " & ".join(cells) + r" \\" "\n"
    s += r"\midrule" "\n"
    span = lambda v: rf"\multicolumn{{3}}{{c}}{{{v}}}"
    s += r"$\hat g_k$ & " + " & ".join(span(num(g[k], 3)) for k in HEDGED) + r" \\" "\n"
    s += r"$R^2$ of (\ref{eq:long}), \% & " + " & ".join(span(num(100 * r2_long[k], 1)) for k in HEDGED) + r" \\" "\n"
    s += (r"SD ratio & "
          + " & ".join(span(num(sd_ratio[k])) for k in HEDGED) + r" \\" "\n")
    return s + r"\bottomrule" "\n" r"\end{tabular}" "\n"


def table_tests(t0, t1, L):
    cols = ["system"] + HEDGED
    line = lambda label, cells: label + " & " + " & ".join(cells) + r" \\" "\n"
    s = (r"\begin{tabular}{l ccccc}" "\n" r"\toprule" "\n"
         + line("", [r"System, $\chi^2_{20}$"] + [rf"{k}, $\chi^2_5$" for k in HEDGED])
         + r"\midrule" "\n")
    for t, title in ((t0, r"Panel A: without $MKT_{t+1}$, regressors $x_t$"),
                     (t1, r"Panel B: with $MKT_{t+1}$, regressors $w_t=(x_t',MKT_{t+1})'$")):
        s += rf"\multicolumn{{6}}{{l}}{{\emph{{{title}}}}} \\" "\n"
        for key, lab in (("R", r"$\hat V_R$"), ("c", r"$\hat\Sigma\otimes A$"),
                         ("NW", rf"$\hat V_{{\mathrm{{NW}}({L})}}$")):
            s += line(lab, [wtxt(t[key][c]) for c in cols])
        if t is t0:
            s += r"\addlinespace" "\n"
    return s + r"\bottomrule" "\n" r"\end{tabular}" "\n"


def run(data):
    X = design(data)
    T, K = X.shape
    L = nw_lags(T)
    Y = data[C.FACTORS].to_numpy(float)
    mkt = data["MKT"].to_numpy(float)
    Yh = data[HEDGED].to_numpy(float)
    Wm = np.column_stack([X, mkt])                     # w_t = (x_t', MKT_{t+1})'

    # ---- short regressions (all five factors) and long regressions (four)
    th_short, U_short = S.ols_eqs([X] * len(C.FACTORS), Y)
    th_s = {k: th_short[i * K:(i + 1) * K] for i, k in enumerate(C.FACTORS)}
    u = {k: U_short[:, i] for i, k in enumerate(C.FACTORS)}
    th_long, U_long = S.ols_eqs([Wm] * len(HEDGED), Yh)
    beta = {k: th_long[i * (K + 1):i * (K + 1) + K] for i, k in enumerate(HEDGED)}
    g = {k: th_long[i * (K + 1) + K] for i, k in enumerate(HEDGED)}

    # ---- 4.1 verifications
    gap_sm = max(float(np.abs(np.concatenate([beta[k], [g[k]]])
                              - sm.OLS(data[k].to_numpy(float), Wm).fit().params).max())
                 for k in HEDGED)
    record("4.1", "max |long-regression coefficients (own) - statsmodels|", gap_sm, tol=C.TOL)
    gap_ovb = max(float(np.abs(th_s[k] - (beta[k] + th_s["MKT"] * g[k])).max()) for k in HEDGED)
    record("4.1", "max |theta_kj - (beta_kj + b_MKT,j g_k)| (omitted-variable split)",
           gap_ovb, tol=C.TOL)
    gap_g = max(abs(g[k] - (u["MKT"] @ u[k]) / (u["MKT"] @ u["MKT"])) for k in HEDGED)
    record("4.1", "max |g_k - sum(u_MKT u_k)/sum(u_MKT^2)| (FWL)", gap_g, tol=C.TOL)
    A = np.linalg.inv(X.T @ X)
    gap_h = max(float(np.abs(beta[k] - A @ X.T @ (data[k].to_numpy(float) - g[k] * mkt)).max())
                for k in HEDGED)
    record("4.1", "max |beta_k - A X'(f_k - g_k MKT)| (hedged-return regression)", gap_h, tol=C.TOL)

    # ---- 4.2 tests; long system: OLS = SUR because the regressors are shared
    t0, _, _ = tests(X, Yh, K - 1, L)
    t1, th1, U1 = tests(Wm, Yh, K - 1, L)
    th_sur, V_sur = S.sur_stacked([Wm] * len(HEDGED), Yh, U1.T @ U1 / (T - K - 1))
    record("4.2", "max |theta_SUR - theta_OLS| in the long system", float(np.abs(th_sur - th1).max()),
           tol=C.TOL)

    # ---- descriptive measures
    r2_long, sd_ratio, share = {}, {}, {}
    for i, k in enumerate(HEDGED):
        f = data[k].to_numpy(float)
        r2_long[k] = 1 - U_long[:, i] @ U_long[:, i] / ((f - f.mean()) @ (f - f.mean()))
        sd_ratio[k] = np.std(X @ beta[k]) / np.std(X @ th_s[k])
        for j, p in enumerate(C.PREDICTORS, start=1):
            share[(k, p)] = th_s["MKT"][j] * g[k] / th_s[k][j]   # market channel / short slope

    write(C.TABLES / "t4_split.tex", table_split(th_s, beta, g, r2_long, sd_ratio))
    write(C.TABLES / "t4_tests.tex", table_tests(t0, t1, L))

    # ---- statements made in the text
    big = {"ep", "tbl"}
    claim("4.1", "the market channel exceeds half of the short slope only for dfy in CMA, where "
          "|short slope| < 0.01 because the long slope and the channel offset each other",
          {x for x in share if share[x] > 0.5} == {("CMA", "dfy")}
          and abs(th_s["CMA"][4]) < 0.01 and beta["CMA"][4] * th_s["MKT"][4] * g["CMA"] < 0)
    claim("4.1", "market channel share of ep and tbl in SMB and CMA between 35% and 50%",
          all(0.35 <= share[(k, p)] <= 0.50 for k in ("SMB", "CMA") for p in big))
    claim("4.1", "market channel share of tbl in HML, dfy in SMB, tms in RMW below 20%",
          all(0 <= share[x] < 0.20 for x in (("HML", "tbl"), ("SMB", "dfy"), ("RMW", "tms"))))
    chan = lambda k, j: th_s["MKT"][j] * g[k]
    claim("4.1", "tms and ntis: |market slope| below 0.07, so |market channel| at most 0.011",
          abs(th_s["MKT"][2]) < 0.07 and abs(th_s["MKT"][5]) < 0.07
          and all(abs(chan(k, j)) < 0.0115 for k in HEDGED for j in (2, 5)))
    claim("4.1", "|g_k| below 0.2 for every factor", all(abs(g[k]) < 0.2 for k in HEDGED))
    claim("4.2", "system robust test: p < 0.05 without MKT; with MKT p within 0.005 of 0.05 and below it",
          t0["R"]["system"][2] < 0.05 and abs(t1["R"]["system"][2] - 0.05) < 0.005
          and t1["R"]["system"][2] < 0.05)
    claim("4.2", "RMW robust p falls with MKT (below 5% in both); SMB, HML, CMA p rise above 0.15",
          t1["R"]["RMW"][2] < t0["R"]["RMW"][2] < 0.05
          and all(t1["R"][k][2] > max(t0["R"][k][2], 0.15) for k in ("SMB", "HML", "CMA")))
    claim("4.2", "NW system statistic changes by less than 1 with MKT, p < 0.05 in both",
          abs(t1["NW"]["system"][0] - t0["NW"]["system"][0]) < 1
          and t0["NW"]["system"][2] < 0.05 and t1["NW"]["system"][2] < 0.05)

    # ---- macros
    m = {"nwChange": num(t1["NW"]["system"][0] - t0["NW"]["system"][0]),
         # five decimals: this p-value is within 0.005 of 5% (the text says on which side)
         "psysWiRfine": f"{t1['R']['system'][2]:.5f}"}
    for which, t in (("Wo", t0), ("Wi", t1)):          # without / with MKT
        for key, lab in (("R", "R"), ("c", "C"), ("NW", "NW")):
            m[f"sys{which}{lab}"] = num(t[key]["system"][0])
            m[f"psys{which}{lab}"] = pval(t[key]["system"][2])
            for k in HEDGED:
                m[f"p{which}{lab}{MAC[k]}"] = pval(t[key][k][2])
    for k in HEDGED:
        m[f"g{MAC[k]}"] = num(g[k], 2)
        m[f"rTwoLong{MAC[k]}"] = num(100 * r2_long[k], 1)
        m[f"sdRatio{MAC[k]}"] = num(sd_ratio[k])
        for p in C.PREDICTORS:
            m[f"share{MAC[k]}{MAC[p]}"] = num(100 * share[(k, p)], 0)
    big_shares = [share[(k, p)] for k in ("SMB", "CMA") for p in big]
    m.update({"shareBigMin": num(100 * min(big_shares), 0), "shareBigMax": num(100 * max(big_shares), 0)})
    m.update({"gMin": num(min(g.values()), 2), "gMax": num(max(g.values()), 2),
              "rTwoLongMin": num(100 * min(r2_long.values()), 1),
              "rTwoLongMax": num(100 * max(r2_long.values()), 1),
              "sdRatioMin": num(min(sd_ratio.values())), "sdRatioMax": num(max(sd_ratio.values())),
              "bMktEpFour": num(th_s["MKT"][1], 2), "bMktTblFour": num(th_s["MKT"][3], 2),
              "bMktTmsFour": num(th_s["MKT"][2], 2), "bMktNtisFour": num(th_s["MKT"][5], 2),
              "maxChanTmsNtis": num(max(abs(chan(k, j)) for k in HEDGED for j in (2, 5)), 3),
              "longCmaDfy": num(beta["CMA"][4], 2), "chanCmaDfy": num(chan("CMA", 4), 2)})
    write_macros("macros_task4", m)
    return {"beta": beta, "g": g}
