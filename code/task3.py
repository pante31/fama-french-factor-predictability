"""Task 3: the five factors as a system.

3.1  SUR (FGLS on the stacked system) = equation-by-equation OLS when all
     equations share X: coefficients and classical covariance, numerically.
3.2  Sigma_hat kron A and V_R; their diagonal blocks are the classical and HC0
     covariances of the single equations. Estimates with robust t statistics
     and correlations of the residuals.
3.3  Wald tests: (a) all 25 slopes are zero (both covariances); (b) predictor j
     forecasts none of the factors (V_R); single equations (diagonal blocks of
     V_R) with a Bonferroni correction. Robustness: Newey-West; decomposition
     of W into own-equation and cross-equation parts.
3.4  Drop the predictors with robust |t| < 1; OLS vs SUR (stacked FGLS with
     Sigma_hat from the OLS residuals, divisor T); slopes and classical SEs.

Outputs (overleaf/):
  tables/t3_est.tex       Table 5  system estimates, robust t, residual correlations
  tables/t3_tests.tex     Table 6  system and single-equation Wald tests
  tables/t3_sur.tex       Table 7  restricted system: OLS vs SUR
  tables/macros_task3.tex numbers quoted in Section 4
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import config as C
import system as S
from checks import record, claim
from latex_out import num, pval, sci, write, write_macros
from ols import wald, nw_lags
from task2 import design, MAC

ALPHA = 0.05
NAMES = ["const"] + C.PREDICTORS          # columns of X


def wtxt(w, p):
    return f"{num(w)} [{pval(p)}]"


# ------------------------------------------------------------ 3.1 SUR = OLS
def task31(X, Y):
    T, K = X.shape
    N = Y.shape[1]
    theta, U = S.ols_eqs([X] * N, Y)
    Sigma = U.T @ U / (T - K)                         # sheet: U'U / (T - 6)
    A = np.linalg.inv(X.T @ X)
    th_sur, V_sur = S.sur_stacked([X] * N, Y, Sigma)
    record("3.1", "max |theta_SUR - theta_OLS| (common X)",
           float(np.abs(th_sur - theta).max()), tol=C.TOL)
    record("3.1", "max |(Z'Omega^-1 Z)^-1 - Sigma kron A|",
           float(np.abs(V_sur - np.kron(Sigma, A)).max()), tol=C.TOL)
    # the coefficients do not depend on Sigma_hat at all: try divisor T
    th_T, _ = S.sur_stacked([X] * N, Y, U.T @ U / T)
    record("3.1", "max |theta_SUR - theta_OLS| with Sigma divisor T",
           float(np.abs(th_T - theta).max()), tol=C.TOL)
    return theta, U, Sigma, A, {"gap_th": float(np.abs(th_sur - theta).max()),
                                "gap_V": float(np.abs(V_sur - np.kron(Sigma, A)).max())}


# ------------------------------------------------------------ 3.2 covariances
def task32(X, Y, theta, U, Sigma, A):
    T, K = X.shape
    N = Y.shape[1]
    Vc = np.kron(Sigma, A)                            # classical
    VR = S.cov_robust(U, X)                           # robust, eq. (2)
    gaps = {"c": 0.0, "r": 0.0}
    for k in range(N):
        blk = slice(k * K, (k + 1) * K)
        s0 = sm.OLS(Y[:, k], X).fit()
        s1 = sm.OLS(Y[:, k], X).fit(cov_type="HC0")
        gaps["c"] = max(gaps["c"], float(np.abs(Vc[blk, blk] - s0.cov_params()).max()))
        gaps["r"] = max(gaps["r"], float(np.abs(VR[blk, blk] - s1.cov_params()).max()))
    record("3.2", "max |diagonal block of Sigma kron A - classical cov (statsmodels)|",
           gaps["c"], tol=C.TOL)
    record("3.2", "max |diagonal block of V_R - HC0 cov (statsmodels)|", gaps["r"], tol=C.TOL)
    record("3.2", "max |V_R (G'G form) - V_R (sum of Kronecker products, term by term)|",
           float(np.abs(VR - S.cov_robust_literal(U, X)).max()), tol=C.TOL)
    # whole V_R, off-diagonal blocks included: cluster-robust covariance of the
    # stacked OLS with one cluster per month (no small-sample correction)
    cl = sm.OLS(S.stack_y(Y), S.stack_Z([X] * N)).fit(
        cov_type="cluster", cov_kwds={"groups": np.tile(np.arange(T), N),
                                      "use_correction": False})
    record("3.2", "max |V_R - stacked OLS clustered by month (statsmodels)|",
           float(np.abs(VR - cl.cov_params()).max()), tol=C.TOL)
    t_R = theta / np.sqrt(np.diag(VR))
    sd = np.sqrt(np.diag(Sigma))
    corr = Sigma / np.outer(sd, sd)
    return Vc, VR, t_R, corr


# ------------------------------------------------------------ 3.3 tests
def task33(X, Y, U, theta, Vc, VR, L):
    T, K = X.shape
    N = U.shape[1]
    VN = S.cov_hac(U, X, L)
    VRbd = S.block_diagonal(VR, N)
    Ra = S.selector(N, K, [(k, j) for k in range(N) for j in range(1, K)])
    a = {"c": wald(theta, Vc, Ra), "R": wald(theta, VR, Ra),
         "bd": wald(theta, VRbd, Ra), "NW": wald(theta, VN, Ra)}
    b = {}
    for j in range(1, K):
        Rj = S.selector(N, K, [(k, j) for k in range(N)])
        b[NAMES[j]] = {"R": wald(theta, VR, Rj), "bd": wald(theta, VRbd, Rj),
                       "NW": wald(theta, VN, Rj)}
    single = {}
    for k in range(N):
        Rk = S.selector(N, K, [(k, j) for j in range(1, K)])
        single[C.FACTORS[k]] = wald(theta, VR, Rk)     # diagonal block of V_R only
    # independent check of the selection matrices: the same Wald statistics from
    # statsmodels, with restrictions written by NAME on the stacked regression
    # clustered by month (whose covariance is V_R, see 3.2)
    names = [f"{f}_{p}" for f in C.FACTORS for p in NAMES]
    cl = sm.OLS(pd.Series(S.stack_y(Y)), pd.DataFrame(S.stack_Z([X] * N), columns=names)).fit(
        cov_type="cluster", cov_kwds={"groups": np.tile(np.arange(T), N), "use_correction": False})
    sm_w = lambda cons: float(cl.wald_test(", ".join(f"{c} = 0" for c in cons),
                                           use_f=False, scalar=True).statistic)
    gap = abs(a["R"][0] - sm_w([f"{f}_{p}" for f in C.FACTORS for p in C.PREDICTORS]))
    for p in C.PREDICTORS:
        gap = max(gap, abs(b[p]["R"][0] - sm_w([f"{f}_{p}" for f in C.FACTORS])))
    for f in C.FACTORS:
        gap = max(gap, abs(single[f][0] - sm_w([f"{f}_{p}" for p in C.PREDICTORS])))
    record("3.3", "max |W own - statsmodels wald_test by name| over (a), (b) and single equations",
           gap, tol=1e-8)
    # identity: with the cross blocks set to zero, W(a) is the sum of the five
    # single-equation statistics
    record("3.3", "|W(a) with block-diagonal V_R - sum of single-equation W|",
           abs(a["bd"][0] - sum(w[0] for w in single.values())), tol=1e-8)
    # the Wald statistic is the largest squared t of a linear combination c'R theta,
    # attained at c* = (R V R')^{-1} R theta
    d, V = Ra @ theta, Ra @ VR @ Ra.T
    c = np.linalg.solve(V, d)
    record("3.3", "|W(a) - (c*'R theta)^2 / c*'R V_R R'c*|",
           abs(a["R"][0] - (c @ d) ** 2 / (c @ V @ c)), tol=1e-8)
    return a, b, single, VN


# ------------------------------------------------------------ 3.4 restricted system
def task34(X, Y, t_R):
    T, K = X.shape
    N = Y.shape[1]
    tR = t_R.reshape(N, K)
    keep = [[0] + [j for j in range(1, K) if abs(tR[k, j]) >= 1.0] for k in range(N)]
    Xs = [X[:, kp] for kp in keep]
    th_o, Uo = S.ols_eqs(Xs, Y)
    Sig = Uo.T @ Uo / T                               # sheet: divisor T
    th_s, V_s = S.sur_stacked(Xs, Y, Sig)
    se_o = np.concatenate([np.sqrt(np.diag(V)) for V in S.ols_cov_eqs(Xs, Sig)])
    se_s = np.sqrt(np.diag(V_s))

    # ---- verification of the stacked FGLS estimator
    th_b, V_b = S.sur_blocks(Xs, Y, Sig)
    record("3.4", "max |theta_SUR (stacked) - theta_SUR (block formula)|",
           float(np.abs(th_s - th_b).max()), tol=C.TOL)
    g = sm.GLS(S.stack_y(Y), S.stack_Z(Xs), sigma=np.kron(Sig, np.eye(T))).fit()
    record("3.4", "max |theta_SUR - statsmodels GLS(sigma = Sigma kron I_T)|",
           float(np.abs(th_s - g.params).max()), tol=C.TOL)
    record("3.4", "max |(Z'Omega^-1 Z)^-1 - statsmodels GLS normalized_cov_params|",
           float(np.abs(V_s - g.normalized_cov_params).max()), tol=C.TOL)
    th_d, _ = S.sur_stacked(Xs, Y, np.diag(np.diag(Sig)))
    record("3.4", "max |theta_SUR - theta_OLS| with diagonal Sigma",
           float(np.abs(th_d - th_o).max()), tol=C.TOL)
    record("3.4", "max SE_SUR / SE_OLS over all coefficients, same Sigma (Aitken: <= 1)",
           float((se_s / se_o).max()), passed=bool(np.all(se_s <= se_o * (1 + 1e-12))),
           fmt="{:.4f}")

    # ---- exact two-equation result: HML (all predictors) and CMA (a subset)
    kh, kc = C.FACTORS.index("HML"), C.FACTORS.index("CMA")
    assert set(keep[kc]) <= set(keep[kh])
    S2 = Sig[np.ix_([kh, kc], [kh, kc])]
    rho = S2[0, 1] / np.sqrt(S2[0, 0] * S2[1, 1])
    th2, V2 = S.sur_stacked([Xs[kh], Xs[kc]], Y[:, [kh, kc]], S2)
    Kh = Xs[kh].shape[1]
    se_o2 = [np.sqrt(np.diag(V)) for V in S.ols_cov_eqs([Xs[kh], Xs[kc]], S2)]
    ratio_h = np.sqrt(np.diag(V2)[:Kh]) / se_o2[0]
    excl = [i for i, j in enumerate(keep[kh]) if j not in keep[kc]]   # tms, dfy
    record("3.4", "HML+CMA alone: max |SE ratio of HML slopes excluded from CMA - sqrt(1-rho^2)|",
           float(np.abs(ratio_h[excl] - np.sqrt(1 - rho ** 2)).max()), tol=1e-10)
    record("3.4", "HML+CMA alone: max |theta_SUR(CMA) - theta_OLS(CMA)|",
           float(np.abs(th2[Kh:] - th_o[sum(len(k) for k in keep[:kc]):][:len(keep[kc])]).max()),
           tol=C.TOL)

    # ---- benchmark for each slope: sqrt(1 - R^2) of u_k on the residuals of
    #      the equations that exclude predictor j
    rows, i = [], 0
    for k in range(N):
        for j in keep[k]:
            E = [l for l in range(N) if l != k and j not in keep[l]]
            r2 = (Sig[k, E] @ np.linalg.solve(Sig[np.ix_(E, E)], Sig[E, k]) / Sig[k, k]) if E else 0.0
            rows.append({"k": C.FACTORS[k], "j": NAMES[j], "b_o": th_o[i], "se_o": se_o[i],
                         "b_s": th_s[i], "se_s": se_s[i], "ratio": se_s[i] / se_o[i],
                         "bench": np.sqrt(1 - r2), "excl": [C.FACTORS[l] for l in E]})
            i += 1
    return keep, rows, rho, Sig


# ------------------------------------------------------------ tables
def table_est(theta, t_R, corr, N, K):
    cols = C.FACTORS
    line = lambda label, cells: label + " & " + " & ".join(cells) + r" \\" "\n"
    span = lambda v: rf"\multicolumn{{2}}{{c}}{{{v}}}"
    s = (r"\begin{tabular}{l" + r" r@{\,}l" * N + "}\n" r"\toprule" "\n"
         + line("", [span(k) for k in cols]) + r"\midrule" "\n"
         + rf"\multicolumn{{{2 * N + 1}}}{{l}}{{\emph{{Panel A: estimates, robust $t$ from $\hat V_R$}}}} \\" "\n")
    for j in range(K):
        s += line(NAMES[j].replace("const", "constant"),
                  [f"{num(theta[k * K + j], 3)} & ({num(t_R[k * K + j])})" for k in range(N)])
    s += (r"\addlinespace" "\n"
          + rf"\multicolumn{{{2 * N + 1}}}{{l}}{{\emph{{Panel B: correlations of the residuals}}}} \\" "\n")
    for a in range(N):
        cells = [span(num(corr[a, b])) if b < a else (span("1") if b == a else span(""))
                 for b in range(N)]
        s += line(cols[a], cells)
    return s + r"\bottomrule" "\n" r"\end{tabular}" "\n"


def table_tests(a, b, single, L):
    line = lambda label, cells: label + " & " + " & ".join(cells) + r" \\" "\n"
    panel = lambda txt: rf"\multicolumn{{6}}{{l}}{{\emph{{{txt}}}}} \\" "\n"
    s = r"\begin{tabular}{l ccccc}" "\n" r"\toprule" "\n"
    s += panel(r"Panel A: (a) all 25 slopes are zero, $\chi^2_{25}$")
    s += line("Covariance", [r"$\hat\Sigma\otimes A$", r"$\hat V_R$", r"$\hat V_R^{\mathrm{bd}}$",
                             rf"$\hat V_{{\mathrm{{NW}}({L})}}$", ""])
    s += line(r"$W$ [$p$]", [wtxt(*a[x][::2]) for x in ("c", "R", "bd", "NW")] + [""])
    s += r"\midrule" "\n"
    s += panel(r"Panel B: (b) predictor $j$ forecasts none of the five factors, $\chi^2_5$")
    s += line("", C.PREDICTORS)
    for key, label in (("R", r"$\hat V_R$"), ("bd", r"$\hat V_R^{\mathrm{bd}}$"),
                       ("NW", rf"$\hat V_{{\mathrm{{NW}}({L})}}$")):
        s += line(label, [wtxt(*b[p][key][::2]) for p in C.PREDICTORS])
    s += r"\midrule" "\n"
    s += panel(r"Panel C: single equations, the five slopes of factor $k$ are zero, $\chi^2_5$")
    s += line("", C.FACTORS)
    s += line(r"$\hat V_{R,kk}$", [wtxt(*single[k][::2]) for k in C.FACTORS])
    # Bonferroni p = min(1, 5p) for the five tests (as in the course's sample P00)
    s += line(r"Bonferroni $p$", [pval(min(1.0, len(C.FACTORS) * single[k][2])) for k in C.FACTORS])
    return s + r"\bottomrule" "\n" r"\end{tabular}" "\n"


def table_sur(rows):
    s = (r"\begin{tabular}{ll rr rr rr}" "\n" r"\toprule" "\n"
         r" & & \multicolumn{2}{c}{OLS} & \multicolumn{2}{c}{SUR} & & \\"
         "\n" r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}" "\n"
         r"Factor & Predictor & Slope & SE & Slope & SE & SE ratio"
         r" & $\sqrt{1-R^2_{kj}}$ \\" "\n" r"\midrule" "\n")
    prev = None
    for r in rows:
        if r["j"] == "const":
            continue
        if prev is not None and r["k"] != prev:
            s += r"\addlinespace" "\n"
        lab = r["k"] if r["k"] != prev else ""
        prev = r["k"]
        s += (f"{lab} & {r['j']} & {num(r['b_o'], 3)} & {num(r['se_o'], 3)} & "
              f"{num(r['b_s'], 3)} & {num(r['se_s'], 3)} & {num(r['ratio'], 3)} & "
              f"{num(r['bench'], 3)} \\\\\n")
    return s + r"\bottomrule" "\n" r"\end{tabular}" "\n"


# ------------------------------------------------------------ main
def run(data):
    X = design(data)
    Y = data[C.FACTORS].to_numpy(float)
    T, K = X.shape
    N = Y.shape[1]
    L = nw_lags(T)

    theta, U, Sigma, A, g31 = task31(X, Y)
    Vc, VR, t_R, corr = task32(X, Y, theta, U, Sigma, A)
    a, b, single, VN = task33(X, Y, U, theta, Vc, VR, L)
    keep, rows, rho_hc, Sig_T = task34(X, Y, t_R)

    write(C.TABLES / "t3_est.tex", table_est(theta, t_R, corr, N, K))
    write(C.TABLES / "t3_tests.tex", table_tests(a, b, single, L))
    write(C.TABLES / "t3_sur.tex", table_sur(rows))

    # ---- statements made in the text
    fi = {f: i for i, f in enumerate(C.FACTORS)}
    pj = {p: j for j, p in enumerate(NAMES)}
    idx = lambda f, p: fi[f] * K + pj[p]
    p_single = {k: v[2] for k, v in single.items()}
    k_min = min(p_single, key=p_single.get)
    claim("3.3", "(a) rejects at 1% with Sigma kron A, V_R and Newey-West",
          a["c"][2] < 0.01 and a["R"][2] < 0.01 and a["NW"][2] < 0.01)
    claim("3.3", "Bonferroni: smallest single-equation p (RMW) is above 0.05/5 and below 0.05",
          k_min == "RMW" and ALPHA / N < p_single[k_min] < ALPHA)
    claim("3.3", "Bonferroni p = min(1, 5p): smallest is RMW's, above 0.05",
          min(min(1.0, N * v) for v in p_single.values()) == min(1.0, N * p_single["RMW"]) > ALPHA)
    claim("3.3", "unadjusted: exactly HML and RMW reject at 5% (HML p just below 0.05)",
          {k for k, v in p_single.items() if v < ALPHA} == {"HML", "RMW"}
          and 0.045 < p_single["HML"] < ALPHA)
    claim("3.3", "(b): dfy rejects at 1%, tbl at 5% not 1%, tms in [5%,10%), ep and ntis above 10%",
          b["dfy"]["R"][2] < 0.01 and 0.01 <= b["tbl"]["R"][2] < 0.05
          and 0.05 <= b["tms"]["R"][2] < 0.10 and b["ep"]["R"][2] > 0.10 and b["ntis"]["R"][2] > 0.10)
    claim("3.3", "with Newey-West, dfy still rejects at 1% and is the only predictor rejected at 5%",
          b["dfy"]["NW"][2] < 0.01
          and all(b[p]["NW"][2] >= 0.05 for p in C.PREDICTORS if p != "dfy"))
    claim("3.3", "cross-equation blocks raise W for (a) robust and for dfy, lower it for tbl and (a) classical",
          a["R"][0] > a["bd"][0] and b["dfy"]["R"][0] > b["dfy"]["bd"][0]
          and b["tbl"]["R"][0] < b["tbl"]["bd"][0])
    # dfy: SMB minus HML slope, estimates positively correlated, opposite signs
    i1, i2 = idx("SMB", "dfy"), idx("HML", "dfy")
    r = np.zeros(N * K); r[i1], r[i2] = 1.0, -1.0
    t_diff = (r @ theta) / np.sqrt(r @ VR @ r)
    corr_est = VR[i1, i2] / np.sqrt(VR[i1, i1] * VR[i2, i2])
    claim("3.3", "dfy: SMB-HML estimates positively correlated, opposite signs, |t| of difference above both",
          corr_est > 0 and theta[i1] > 0 > theta[i2]
          and abs(t_diff) > max(abs(t_R[i1]), abs(t_R[i2])))
    # why: under V_R the correlation of the two dfy estimates is the correlation
    # of the SMB and HML residuals weighted by x~_t^2 (dfy net of the other
    # regressors, Frisch-Waugh-Lovell); the weights concentrate in 2008-09
    jd = pj["dfy"]
    x_t = X[:, jd] - X[:, [c for c in range(K) if c != jd]] @ np.linalg.lstsq(
        X[:, [c for c in range(K) if c != jd]], X[:, jd], rcond=None)[0]
    u1, u2 = U[:, fi["SMB"]], U[:, fi["HML"]]
    w2 = x_t ** 2
    corr_w = (w2 * u1 * u2).sum() / np.sqrt((w2 * u1 ** 2).sum() * (w2 * u2 ** 2).sum())
    record("3.3", "|corr of dfy estimates SMB, HML under V_R - x~^2-weighted residual corr|",
           abs(corr_est - corr_w), tol=C.TOL)
    zm = data["z_month"].to_numpy()
    cris = np.array([pd.Period("2008-08", "M") <= t <= pd.Period("2009-12", "M") for t in zm])
    c_cris = np.corrcoef(u1[cris], u2[cris])[0, 1]
    c_rest = np.corrcoef(u1[~cris], u2[~cris])[0, 1]
    claim("3.3", "SMB-HML residuals: |corr| < 0.05 overall and outside 2008-09, > 0.5 in 2008-09",
          abs(corr[fi["SMB"], fi["HML"]]) < 0.05 and abs(c_rest) < 0.05 and c_cris > 0.5)
    # tbl: HML and CMA slopes have the same sign and positively correlated estimates
    j1, j2 = idx("HML", "tbl"), idx("CMA", "tbl")
    corr_tbl = VR[j1, j2] / np.sqrt(VR[j1, j1] * VR[j2, j2])
    claim("3.3", "tbl: HML and CMA slopes same sign, estimates positively correlated",
          theta[j1] * theta[j2] > 0 and corr_tbl > 0)
    # classical: the cross blocks reduce W(a)
    Vcbd = S.block_diagonal(Vc, N)
    Ra = S.selector(N, K, [(k, j) for k in range(N) for j in range(1, K)])
    W_c_bd = wald(theta, Vcbd, Ra)[0]
    claim("3.3", "classical: cross blocks lower W(a)", a["c"][0] < W_c_bd)

    rr = {(x["k"], x["j"]): x for x in rows}
    slopes = [x for x in rows if x["j"] != "const"]
    smallest2 = sorted(slopes, key=lambda x: x["ratio"])[:2]
    claim("3.4", "largest SUR gains: HML tms and HML dfy, both within 0.01 of sqrt(1-rho^2(HML,CMA))",
          {(x["k"], x["j"]) for x in smallest2} == {("HML", "tms"), ("HML", "dfy")}
          and all(abs(x["ratio"] - np.sqrt(1 - rho_hc ** 2)) < 0.01 for x in smallest2))
    claim("3.4", "CMA excludes tms and dfy, keeps a subset of HML's predictors",
          set(keep[fi["CMA"]]) <= set(keep[fi["HML"]])
          and pj["tms"] not in keep[fi["CMA"]] and pj["dfy"] not in keep[fi["CMA"]])
    claim("3.4", "HML keeps all five predictors", len(keep[fi["HML"]]) == K)
    cma = [x["ratio"] for x in slopes if x["k"] == "CMA"]
    claim("3.4", "CMA SE ratios all above 0.93", min(cma) > 0.93)
    kept_everywhere = [x for x in slopes if not x["excl"]]
    claim("3.4", "tbl is kept by every equation and its slopes still gain (ratio < 1)",
          all(x["j"] == "tbl" for x in kept_everywhere) and len(kept_everywhere) == N
          and all(x["ratio"] < 1 for x in kept_everywhere))
    claim("3.4", "CMA SE ratios within 0.01 of sqrt(1 - R^2_kj) (the rule holds for CMA)",
          all(abs(x["ratio"] - x["bench"]) < 0.01 for x in slopes if x["k"] == "CMA"))
    miss = sorted(slopes, key=lambda x: x["ratio"] - x["bench"])
    claim("3.4", "largest shortfalls of the ratio below sqrt(1 - R^2_kj): HML tbl, then HML ntis",
          [(x["k"], x["j"]) for x in miss[:2]] == [("HML", "tbl"), ("HML", "ntis")]
          and all(x["ratio"] <= x["bench"] + 0.01 for x in slopes))
    claim("3.1", "SUR - OLS gaps (coefficients, covariance) below 1e-11",
          max(g31["gap_th"], g31["gap_V"]) < 1e-11)

    # ---- macros
    dropped = "; ".join(f"{C.FACTORS[k]}: " + (", ".join(NAMES[j] for j in range(1, K) if j not in keep[k]) or "none")
                        for k in range(N))
    m = {"gapSurBound": r"$10^{-11}$",          # bound quoted in the text (gaps in the appendix)
         "corrSmbHml": num(corr[fi["SMB"], fi["HML"]]), "corrSmbHmlCrisis": num(c_cris),
         "corrSmbHmlRest": num(c_rest),
         "ratioHmlNtis": num(rr[("HML", "ntis")]["ratio"], 3),
         "benchHmlNtis": num(rr[("HML", "ntis")]["bench"], 3),
         "nKept": str(sum(len(kp) - 1 for kp in keep)), "droppedList": dropped,
         "corrHmlCma": num(corr[fi["HML"], fi["CMA"]]), "corrMktCma": num(corr[fi["MKT"], fi["CMA"]]),
         "corrSmbRmw": num(corr[fi["SMB"], fi["RMW"]]), "corrMktSmb": num(corr[fi["MKT"], fi["SMB"]]),
         "WaC": num(a["c"][0]), "paC": pval(a["c"][2]), "WaR": num(a["R"][0]), "paR": pval(a["R"][2]),
         "WaBd": num(a["bd"][0]), "paBd": pval(a["bd"][2]), "WaNW": num(a["NW"][0]), "paNW": pval(a["NW"][2]),
         "WaCBd": num(W_c_bd), "crossA": num(a["R"][0] - a["bd"][0]),
         "critChiTwentyFive": num(stats.chi2.isf(0.01, 25)),
         "maxSingleW": num(max(v[0] for v in single.values())),
         "pSingleMin": pval(p_single[k_min]),
         # five decimals: HML's p is within 0.0001 of 5% (the text says it rejects)
         "pSingleHmlFine": f"{p_single['HML']:.5f}",
         "pBonfMin": pval(min(1.0, N * p_single[k_min])), "kSingleMin": k_min, "bonf": f"{ALPHA / N:.2f}",
         "dfyDiff": num(r @ theta), "dfyDiffT": num(t_diff), "dfyCorrEst": num(corr_est),
         "tRSmbDfy": num(t_R[i1]), "tRHmlDfy": num(t_R[i2]),
         "tblCorrEst": num(corr_tbl), "rhoHmlCmaT": num(rho_hc), "sqrtOneMinusRho": num(np.sqrt(1 - rho_hc ** 2), 3),
         "ratioHmlTms": num(rr[("HML", "tms")]["ratio"], 3), "ratioHmlDfy": num(rr[("HML", "dfy")]["ratio"], 3),
         "ratioHmlTbl": num(rr[("HML", "tbl")]["ratio"], 3), "ratioCmaMin": num(min(cma), 3),
         "bOlsHmlTms": num(rr[("HML", "tms")]["b_o"], 3), "bSurHmlTms": num(rr[("HML", "tms")]["b_s"], 3),
         "bOlsMktEp": num(rr[("MKT", "ep")]["b_o"], 3), "bSurMktEp": num(rr[("MKT", "ep")]["b_s"], 3)}
    for p in C.PREDICTORS:
        pp = MAC[p]
        m.update({f"Wb{pp}": num(b[p]["R"][0]), f"pb{pp}": pval(b[p]["R"][2]),
                  f"WbBd{pp}": num(b[p]["bd"][0]), f"pbNW{pp}": pval(b[p]["NW"][2])})
    for k in C.FACTORS:
        m.update({f"Ws{MAC[k]}": num(single[k][0]), f"ps{MAC[k]}": pval(single[k][2])})
    write_macros("macros_task3", m)
    return {"theta": theta, "U": U, "Sigma": Sigma, "VR": VR, "t_R": t_R, "keep": keep, "a": a}
