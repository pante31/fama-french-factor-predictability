"""Task 5: is the predictability stable?

5.1  The system on targets Aug 1963 - Dec 1989 and Jan 1990 - Dec 2025: test (a)
     in each part with both covariances; equality of the slopes across parts,
     W = d'(V_1 + V_2)^{-1} d with d = theta_1 - theta_2 and V_i the robust V_R
     of part i (the sheet treats the two estimates as independent), jointly
     (25 slopes) and equation by equation (5).
     Extra (not in the sheet): the single-equation version of test (a) in each
     part (diagonal blocks of V_R), to see which factors were predictable when;
     and the same placebo design as 5.2, applied to each part, which gives
     placebo p-values for all these tests (they use V_R in samples of 317 and
     432 months).
5.2  Test (a), robust and classical, on targets Jan 2016 - Dec 2025 (T = 120).
     Placebo: keep those 120 predictor rows and replace the targets with months
     drawn with replacement from the full sample (all five factors of a month
     together), 500 draws, fixed seed. Rejection frequency at 5%.
     Extra: the same design with 20,000 draws (own seed), which pins the two
     rejection rates down (Monte Carlo s.e. about 0.2 points instead of 1).
Placebo p-values are (1 + c)/(1 + B), c = number of the B placebo statistics at
least as large as the actual one (the convention of the course's sample P00);
the smallest attainable value with B = 500 is 1/501 = 0.002.

Outputs (overleaf/):
  tables/t5_split.tex      Table 10  the two halves: test (a) and equality of slopes
  tables/t5_last.tex       Table 11  last ten years and placebo
  tables/macros_task5.tex  numbers quoted in Section 6
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import config as C
import system as S
from checks import record, claim
from latex_out import num, pval, prel, month_name, write, write_macros
from ols import wald
from task2 import design, MAC

NAMES = ["const"] + C.PREDICTORS
ALPHA = 0.05


def sub(data, start, end):
    return data.loc[pd.Period(start, "M"):pd.Period(end, "M")]


def test_a(X, Y):
    """Test (a) of Task 3.3: all 25 slopes are zero, with Sigma kron A
    (Sigma = U'U/(T-6)) and with V_R. Returns both Wald results, theta, V_R."""
    T, K = X.shape
    N = Y.shape[1]
    theta, U = S.ols_eqs([X] * N, Y)
    Vc = np.kron(U.T @ U / (T - K), np.linalg.inv(X.T @ X))
    VR = S.cov_robust(U, X)
    R = S.selector(N, K, [(k, j) for k in range(N) for j in range(1, K)])
    return wald(theta, Vc, R), wald(theta, VR, R), theta, VR


def singles(theta, VR, N, K):
    """Single-equation versions of test (a) in one part: the five slopes of
    factor k are zero, with the diagonal block k of V_R (HC0), chi2(5)."""
    return {C.FACTORS[k]: wald(theta, VR, S.selector(N, K, [(k, j) for j in range(1, K)]))
            for k in range(N)}


def equality(th1, V1, th2, V2, N, K):
    """Wald tests of equal slopes in two independent samples, Var(d) = V1 + V2."""
    d, V = th1 - th2, V1 + V2
    out = {"joint": wald(d, V, S.selector(N, K, [(k, j) for k in range(N) for j in range(1, K)]))}
    for k in range(N):
        out[C.FACTORS[k]] = wald(d, V, S.selector(N, K, [(k, j) for j in range(1, K)]))
    return out, d / np.sqrt(np.diag(V))


def placebo_targets(rng, Y_full, T):
    """T months drawn with replacement from the full sample, all five factors
    of a month together: nothing is predictable by construction."""
    return Y_full[rng.integers(0, Y_full.shape[0], size=T)]


def placebo_last(X, Y_full, seed, n):
    """Test (a) statistics (classical, robust) over n placebo draws."""
    rng = np.random.default_rng(seed)
    W = np.empty((n, 2))
    for b in range(n):
        wc, wr, _, _ = test_a(X, placebo_targets(rng, Y_full, X.shape[0]))
        W[b] = wc[0], wr[0]
    return W


def placebo_split(X1, X2, Y_full, seed, n, N, K):
    """Placebo for 5.1: independent draws for each part, then the same tests
    (test (a) and single equations in each part, equality across parts)."""
    rng = np.random.default_rng(seed)
    out = {"a1": [], "a2": [], "joint": [], **{f: [] for f in C.FACTORS},
           **{f"{p}_{f}": [] for p in ("s1", "s2") for f in C.FACTORS}}
    for _ in range(n):
        r1 = test_a(X1, placebo_targets(rng, Y_full, X1.shape[0]))
        r2 = test_a(X2, placebo_targets(rng, Y_full, X2.shape[0]))
        eq, _ = equality(r1[2], r1[3], r2[2], r2[3], N, K)
        out["a1"].append(r1[1][0]); out["a2"].append(r2[1][0])
        for key in ["joint"] + C.FACTORS:
            out[key].append(eq[key][0])
        for p, r in (("s1", r1), ("s2", r2)):
            for f, w in singles(r[2], r[3], N, K).items():
                out[f"{p}_{f}"].append(w[0])
    return {k: np.array(v) for k, v in out.items()}


def placebo_p(draws, actual):
    """Placebo p-value (1 + c)/(1 + B), with c the number of the B placebo
    statistics at least as large as the actual one (as in the course's sample
    P00); it is never zero: with B = 500 the smallest value is 1/501."""
    draws = np.asarray(draws)
    return float((1 + np.sum(draws >= actual)) / (1 + draws.size))


def ptxt(p, n=None):
    """Placebo p-value, three decimals (never zero by construction)."""
    return f"{p:.3f}"


def prel_pl(p, n=None):
    """Placebo p-value with its relation sign, for '$p\\macro$' in the text."""
    return rf"\ensuremath{{=}}{p:.3f}"


def wtxt(w):
    return f"{num(w[0])} [{pval(w[2])}]"


# ------------------------------------------------------------ tables
def table_split(a1, a2, eq, s1, s2, pl, T1, T2, n):
    line = lambda label, cells: label + " & " + " & ".join(cells) + r" \\" "\n"
    s = (r"\begin{tabular}{l ccccc}" "\n" r"\toprule" "\n"
         + r"\multicolumn{6}{l}{\emph{Panel A: test (a), all 25 slopes are zero, and equality of the 25 slopes, $\chi^2_{25}$}} \\" "\n"
         + line("", [rf"1963--89, $T={T1}$", rf"1990--2025, $T={T2}$", "Equal slopes", "", ""])
         + line(r"$\hat\Sigma\otimes A$", [wtxt(a1[0]), wtxt(a2[0]), "", "", ""])
         + line(r"$\hat V_R$", [wtxt(a1[1]), wtxt(a2[1]), wtxt(eq["joint"]), "", ""])
         + line(r"\quad placebo $p$", [ptxt(pl["a1"], n), ptxt(pl["a2"], n), ptxt(pl["joint"], n), "", ""])
         + r"\midrule" "\n"
         + r"\multicolumn{6}{l}{\emph{Panel B: single equations, the five slopes of factor $k$, $\chi^2_5$}} \\" "\n"
         + line("", C.FACTORS)
         + line(r"Zero, 1963--89", [wtxt(s1[k]) for k in C.FACTORS])
         + line(r"\quad placebo $p$", [ptxt(pl[f"s1_{k}"], n) for k in C.FACTORS])
         + line(r"Zero, 1990--2025", [wtxt(s2[k]) for k in C.FACTORS])
         + line(r"\quad placebo $p$", [ptxt(pl[f"s2_{k}"], n) for k in C.FACTORS])
         + line(r"Equal", [wtxt(eq[k]) for k in C.FACTORS])
         + line(r"\quad placebo $p$", [ptxt(pl[k], n) for k in C.FACTORS]))
    return s + r"\bottomrule" "\n" r"\end{tabular}" "\n"


def table_last(last, W, n, W_long):
    crit = stats.chi2.isf(ALPHA, 25)
    s = (r"\begin{tabular}{l c cccc c}" "\n" r"\toprule" "\n"
         r" & 2016--2025 & \multicolumn{4}{c}{Placebo, " + f"{n:,}" + r" draws} & "
         + f"{W_long.shape[0]:,}" + r" draws \\"
         "\n" r"\cmidrule(lr){3-6}\cmidrule(lr){7-7}" "\n"
         r" & $W$ [$p$] & Reject at 5\% & Mean $W$ & 95th pct. & $p$ of $W$ & Reject at 5\% \\"
         "\n" r"\midrule" "\n")
    for i, (key, lab) in enumerate((("c", r"$\hat\Sigma\otimes A$"), ("R", r"$\hat V_R$"))):
        w = W[:, i]
        s += (f"{lab} & {wtxt(last[key])} & {num(100 * np.mean(w > crit), 1)}\\% & "
              f"{num(w.mean())} & {num(np.quantile(w, 0.95))} & "
              f"{ptxt(placebo_p(w, last[key][0]))} & "
              f"{num(100 * np.mean(W_long[:, i] > crit), 1)}\\% \\\\\n")
    s += (rf"$\chi^2_{{25}}$ & & 5.0\% & 25.00 & {num(crit)} & & 5.0\% \\" "\n")
    return s + r"\bottomrule" "\n" r"\end{tabular}" "\n"


# ------------------------------------------------------------ main
def run(data, a_full):
    X_full, Y_full = design(data), data[C.FACTORS].to_numpy(float)
    T, K = X_full.shape
    N = Y_full.shape[1]
    n = C.N_PLACEBO

    # ---- the test (a) function reproduces Section 4 on the full sample
    wc, wr, _, _ = test_a(X_full, Y_full)
    record("5.1", "|test (a) function - Task 3.3 values| on the full sample (both covariances)",
           max(abs(wc[0] - a_full["c"][0]), abs(wr[0] - a_full["R"][0])), tol=C.TOL)

    # ---- 5.1 the two halves
    parts = [sub(data, *se) for se in C.SPLIT]
    T1, T2 = len(parts[0]), len(parts[1])
    record("5.1", "T of the two parts (Aug 1963-Dec 1989, Jan 1990-Dec 2025)", f"{T1}, {T2}",
           passed=(T1 == 317 and T2 == 432 and T1 + T2 == T))
    X1, Y1 = design(parts[0]), parts[0][C.FACTORS].to_numpy(float)
    X2, Y2 = design(parts[1]), parts[1][C.FACTORS].to_numpy(float)
    r1, r2 = test_a(X1, Y1), test_a(X2, Y2)
    eq, t_diff = equality(r1[2], r1[3], r2[2], r2[3], N, K)

    # independent check: pooled regression with separate coefficients for each
    # part, clustered by month -> covariance blockdiag(V_1, V_2); equality
    # constraints written by name
    names = [f"{p}_{f}_{x}" for p in "ab" for f in C.FACTORS for x in NAMES]
    blocks = [Xp for Xp in (X1, X2) for _ in range(N)]
    Z = np.zeros((N * T, 2 * N * K)); row, col = 0, 0
    for B in blocks:
        Z[row:row + B.shape[0], col:col + K] = B; row += B.shape[0]; col += K
    y = np.concatenate([S.stack_y(Y1), S.stack_y(Y2)])
    groups = np.concatenate([np.tile(np.arange(T1), N), T1 + np.tile(np.arange(T2), N)])
    cl = sm.OLS(pd.Series(y), pd.DataFrame(Z, columns=names)).fit(
        cov_type="cluster", cov_kwds={"groups": groups, "use_correction": False})
    sm_w = lambda pairs: float(cl.wald_test(", ".join(f"a_{f}_{x} = b_{f}_{x}" for f, x in pairs),
                                            use_f=False, scalar=True).statistic)
    gap = abs(eq["joint"][0] - sm_w([(f, x) for f in C.FACTORS for x in C.PREDICTORS]))
    for f in C.FACTORS:
        gap = max(gap, abs(eq[f][0] - sm_w([(f, x) for x in C.PREDICTORS])))
    record("5.1", "max |equality W (own) - statsmodels pooled regression clustered by month|",
           gap, tol=1e-8)

    # single-equation test (a) in each part (diagonal blocks of V_R = HC0),
    # checked against statsmodels HC0 equation by equation
    s1, s2 = singles(r1[2], r1[3], N, K), singles(r2[2], r2[3], N, K)
    gap = 0.0
    for (Xp, Yp), sp in (((X1, Y1), s1), ((X2, Y2), s2)):
        for k, f in enumerate(C.FACTORS):
            fit = sm.OLS(Yp[:, k], Xp).fit(cov_type="HC0")
            w_sm = float(fit.wald_test(np.eye(K)[1:], use_f=False, scalar=True).statistic)
            gap = max(gap, abs(sp[f][0] - w_sm))
    record("5.1", "max |single-equation W in each part (own) - statsmodels HC0 wald_test|",
           gap, tol=1e-8)

    pl_split = placebo_split(X1, X2, Y_full, C.SEED_SPLIT, n, N, K)
    pl = {"a1": placebo_p(pl_split["a1"], r1[1][0]), "a2": placebo_p(pl_split["a2"], r2[1][0]),
          **{k: placebo_p(pl_split[k], eq[k][0]) for k in ["joint"] + C.FACTORS},
          **{f"s1_{k}": placebo_p(pl_split[f"s1_{k}"], s1[k][0]) for k in C.FACTORS},
          **{f"s2_{k}": placebo_p(pl_split[f"s2_{k}"], s2[k][0]) for k in C.FACTORS}}

    # ---- 5.2 last ten years and placebo
    last_df = sub(data, *C.LAST_DECADE)
    X3, Y3 = design(last_df), last_df[C.FACTORS].to_numpy(float)
    record("5.2", "last ten years: T, first and last predictor month",
           f"{len(last_df)}, {last_df['z_month'].iloc[0]}, {last_df['z_month'].iloc[-1]}",
           passed=(len(last_df) == 120 and str(last_df["z_month"].iloc[0]) == "2015-12"
                   and str(last_df["z_month"].iloc[-1]) == "2025-11"))
    l3 = test_a(X3, Y3)
    last = {"c": l3[0], "R": l3[1]}
    W = placebo_last(X3, Y_full, C.SEED, n)
    W_again = placebo_last(X3, Y_full, C.SEED, n)
    record("5.2", f"placebo rerun with the same seed ({C.SEED}): max |W difference|",
           float(np.abs(W - W_again).max()), passed=bool(np.array_equal(W, W_again)), fmt="{:.1f}")
    crit = stats.chi2.isf(ALPHA, 25)
    rej = {"c": float(np.mean(W[:, 0] > crit)), "R": float(np.mean(W[:, 1] > crit))}
    mc_se = np.sqrt(ALPHA * (1 - ALPHA) / n)
    # extra: the same design with 20,000 draws (own seed) pins the rates down
    nl = C.N_PLACEBO_LONG
    W_long = placebo_last(X3, Y_full, C.SEED_LONG, nl)
    rej_long = {"c": float(np.mean(W_long[:, 0] > crit)), "R": float(np.mean(W_long[:, 1] > crit))}
    se_rate = lambda r, B: np.sqrt(r * (1 - r) / B)      # Monte Carlo s.e. of a rate
    pp = {"c": placebo_p(W[:, 0], last["c"][0]), "R": placebo_p(W[:, 1], last["R"][0])}
    h3 = np.einsum("ij,jk,ik->i", X3, np.linalg.inv(X3.T @ X3), X3)

    write(C.TABLES / "t5_split.tex", table_split(r1[:2], r2[:2], eq, s1, s2, pl, T1, T2, n))
    write(C.TABLES / "t5_last.tex", table_last(last, W, n, W_long))

    # ---- statements made in the text
    claim("5.1", "test (a) rejects at 1% in both parts with both covariances",
          all(r[i][2] < 0.01 for r in (r1, r2) for i in (0, 1)))
    claim("5.1", "equal slopes rejected jointly at 0.1%, placebo p below 1%",
          eq["joint"][2] < 0.001 and pl["joint"] < 0.01)
    claim("5.1", "by equation: MKT, SMB reject at 1%; HML in [5%, 10%); RMW, CMA above 10%",
          eq["MKT"][2] < 0.01 and eq["SMB"][2] < 0.01 and 0.05 <= eq["HML"][2] < 0.10
          and eq["RMW"][2] > 0.10 and eq["CMA"][2] > 0.10)
    claim("5.1", "placebo p-values lead to the same 5% decisions as the chi2 p-values",
          all((pl[k] < ALPHA) == (eq[k][2] < ALPHA) for k in ["joint"] + C.FACTORS)
          and all((pl[f"{p}_{k}"] < ALPHA) == (sp[k][2] < ALPHA)
                  for p, sp in (("s1", s1), ("s2", s2)) for k in C.FACTORS)
          and (pl["a1"] < ALPHA) and (pl["a2"] < ALPHA))
    claim("5.1", "single equations: MKT and SMB reject at 1% before 1990 and not at 10% after",
          all(s1[k][2] < 0.01 and s2[k][2] > 0.10 for k in ("MKT", "SMB")))
    claim("5.1", "single equations: HML does not reject at 10% before 1990, rejects at 5% after",
          s1["HML"][2] > 0.10 and s2["HML"][2] < 0.05)
    claim("5.1", "single equations: RMW rejects at 5% before 1990, not at 10% after",
          s1["RMW"][2] < 0.05 and s2["RMW"][2] > 0.10)
    t_rmw2 = r2[2][3 * K + 1:3 * K + K] / np.sqrt(np.diag(r2[3])[3 * K + 1:3 * K + K])
    t_rmw1 = r1[2][3 * K + 1:3 * K + K] / np.sqrt(np.diag(r1[3])[3 * K + 1:3 * K + K])
    claim("5.1", "RMW after 1990: no slope with robust |t| above 1.5; tms has the largest |t| before 1990",
          np.abs(t_rmw2).max() < 1.5 and int(np.argmax(np.abs(t_rmw1))) == C.PREDICTORS.index("tms"))
    slope_idx = [k * K + j for k in range(N) for j in range(1, K)]
    top = sorted(slope_idx, key=lambda i: -abs(t_diff[i]))[:4]
    claim("5.1", "the four largest |t| of slope changes are in the MKT and SMB equations",
          all(C.FACTORS[i // K] in ("MKT", "SMB") for i in top))
    claim("5.1", "part 1 has the larger robust test (a) statistic", r1[1][0] > r2[1][0])
    claim("5.2", "last ten years: both tests have p between 5% and 10%",
          all(0.05 <= last[k][2] < 0.10 for k in last))
    claim("5.2", "placebo: classical rejects in (5% + 1.96 MC s.e., 10%); robust above 30%",
          ALPHA + 1.96 * mc_se < rej["c"] < 0.10 and rej["R"] > 0.30)
    claim("5.2", "placebo p of the actual W: classical in [5%, 20%), robust above 30%",
          0.05 <= pp["c"] < 0.20 and pp["R"] > 0.30)
    claim("5.2", "20,000 draws: classical rate in (5% + 3 MC s.e., 10%), robust in (35%, 50%)",
          ALPHA + 3 * se_rate(rej_long["c"], nl) < rej_long["c"] < 0.10
          and 0.35 < rej_long["R"] < 0.50)
    claim("5.2", "500-draw rates within 2 MC s.e. of the 20,000-draw rates (the gap is noise)",
          all(abs(rej[k] - rej_long[k]) < 2 * se_rate(rej_long[k], n) for k in rej))

    # ---- macros
    lab = lambda i: (C.FACTORS[i // K], NAMES[i % K])
    m = {"Tone": str(T1), "Ttwo": str(T2), "nPlacebo": str(n), "seed": str(C.SEED),
         "seedSplit": str(C.SEED_SPLIT),
         "WaOneC": num(r1[0][0]), "WaOneR": num(r1[1][0]), "WaTwoC": num(r2[0][0]),
         "WaTwoR": num(r2[1][0]), "paTwoC": prel(r2[0][2]), "paTwoR": prel(r2[1][2]),
         "Weq": num(eq["joint"][0]), "peq": prel(eq["joint"][2]), "pleq": prel_pl(pl["joint"], n),
         "critChiOne": num(stats.chi2.isf(0.01, 25)),
         "rejC": num(100 * rej["c"], 1), "rejR": num(100 * rej["R"], 1),
         "mcSE": num(100 * mc_se, 1), "bandLo": num(100 * (ALPHA - 1.96 * mc_se), 1),
         "bandHi": num(100 * (ALPHA + 1.96 * mc_se), 1),
         "meanWC": num(W[:, 0].mean()), "meanWR": num(W[:, 1].mean()),
         "qWC": num(np.quantile(W[:, 0], 0.95)), "qWR": num(np.quantile(W[:, 1], 0.95)),
         "critChiFive": num(crit),
         "WlastC": num(last["c"][0]), "plastC": prel(last["c"][2]),
         "WlastR": num(last["R"][0]), "plastR": prel(last["R"][2]),
         "pplC": ptxt(pp["c"]), "pplR": ptxt(pp["R"]),
         "nPlaceboLong": f"{nl:,}", "seedLong": str(C.SEED_LONG),
         "rejLongC": num(100 * rej_long["c"], 1), "rejLongR": num(100 * rej_long["R"], 1),
         "seRejC": num(100 * se_rate(rej["c"], n), 1), "seRejR": num(100 * se_rate(rej["R"], n), 1),
         "seRejLongC": num(100 * se_rate(rej_long["c"], nl), 1),
         "seRejLongR": num(100 * se_rate(rej_long["R"], nl), 1),
         "plMin": f"{1 / (n + 1):.3f}",
         "hMaxLast": num(h3.max(), 2), "hMaxLastRatio": num(h3.max() / h3.mean(), 1),
         "nParam": str(N * K), "KoverTlast": num(K / len(last_df), 2)}
    for k in C.FACTORS:
        m[f"Weq{MAC[k]}"] = num(eq[k][0]); m[f"peq{MAC[k]}"] = prel(eq[k][2])
        m[f"psOne{MAC[k]}"] = prel(s1[k][2]); m[f"psTwo{MAC[k]}"] = prel(s2[k][2])
    tms = C.PREDICTORS.index("tms")
    m.update({"tRmwTmsOne": num(t_rmw1[tms]), "tRmwTmsTwo": num(t_rmw2[tms]),
              "tRmwMaxTwo": num(np.abs(t_rmw2).max())})
    for r, i in enumerate(top, start=1):
        f, x = lab(i)
        key = ["One", "Two", "Three", "Four"][r - 1]
        m.update({f"chg{key}Fac": f, f"chg{key}Pred": x, f"chg{key}Before": num(r1[2][i], 2),
                  f"chg{key}After": num(r2[2][i], 2), f"chg{key}T": num(t_diff[i])})
    write_macros("macros_task5", m)
    return {"rej": rej, "eq": eq}
