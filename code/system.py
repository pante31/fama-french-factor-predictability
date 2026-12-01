"""Own implementation (numpy) of the stacked system of N equations.

Ordering (project sheet): everything is stacked BY EQUATION.
    y     = (f_1', ..., f_N')'          (N T x 1)   f_k = the T returns of factor k
    theta = (theta_1', ..., theta_N')'  (sum_k K_k x 1)
    Z     = blockdiag(X_1, ..., X_N)    (N T x sum_k K_k)
    u     = (u_1', ..., u_N')',  Var(u) = Omega = Sigma kron I_T
With this ordering Omega^{-1} = Sigma^{-1} kron I_T. (Stacking by month instead
would give I_T kron Sigma; mixing the two orderings gives wrong numbers.)
"""
import numpy as np


def stack_y(Y):
    """Y is T x N (one column per equation) -> y = (f_1', ..., f_N')'."""
    return np.asarray(Y, float).T.reshape(-1)


def stack_Z(Xs):
    """Block-diagonal Z with blocks X_1, ..., X_N (each T x K_k)."""
    T = Xs[0].shape[0]
    P = sum(X.shape[1] for X in Xs)
    Z = np.zeros((len(Xs) * T, P))
    c = 0
    for k, X in enumerate(Xs):
        Z[k * T:(k + 1) * T, c:c + X.shape[1]] = X
        c += X.shape[1]
    return Z


def ols_eqs(Xs, Y):
    """Equation-by-equation OLS. Returns stacked theta and the T x N residuals."""
    thetas, U = [], []
    for k, X in enumerate(Xs):
        b = np.linalg.solve(X.T @ X, X.T @ Y[:, k])
        thetas.append(b)
        U.append(Y[:, k] - X @ b)
    return np.concatenate(thetas), np.column_stack(U)


def sur_stacked(Xs, Y, Sigma):
    """SUR = FGLS on the stacked system, written literally as in the sheet:
        Omega^{-1} = Sigma^{-1} kron I_T
        theta_SUR  = (Z' Omega^{-1} Z)^{-1} Z' Omega^{-1} y
        V_SUR      = (Z' Omega^{-1} Z)^{-1}          (classical covariance)
    Omega^{-1} is (N T x N T): 3745 x 3745 here, about 110 MB."""
    T = Y.shape[0]
    y, Z = stack_y(Y), stack_Z(Xs)
    Omega_inv = np.kron(np.linalg.inv(Sigma), np.eye(T))
    ZtOi = Z.T @ Omega_inv
    V = np.linalg.inv(ZtOi @ Z)
    return V @ (ZtOi @ y), V


def sur_blocks(Xs, Y, Sigma):
    """The same estimator without forming Omega: block (k,l) of Z'Omega^{-1}Z
    is sigma^{kl} X_k'X_l, block k of Z'Omega^{-1}y is sum_l sigma^{kl} X_k'f_l
    (sigma^{kl}: element of Sigma^{-1}). Used only to check sur_stacked."""
    Si = np.linalg.inv(Sigma)
    n = len(Xs)
    M = np.block([[Si[k, l] * Xs[k].T @ Xs[l] for l in range(n)] for k in range(n)])
    v = np.concatenate([sum(Si[k, l] * Xs[k].T @ Y[:, l] for l in range(n)) for k in range(n)])
    V = np.linalg.inv(M)
    return V @ v, V


def ols_cov_eqs(Xs, Sigma):
    """Classical covariance of equation-by-equation OLS: block k = sigma_kk (X_k'X_k)^{-1}."""
    return [Sigma[k, k] * np.linalg.inv(X.T @ X) for k, X in enumerate(Xs)]


# ---------------------------------------------------------------- common regressors
def scores(U, X):
    """g_t = u_t kron x_t (T x N K), the score of the stacked OLS in month t."""
    T, N = U.shape
    return np.einsum("tk,tj->tkj", U, X).reshape(T, N * X.shape[1])


def cov_robust(U, X):
    """V_R = (I_N kron A) [sum_t (u_t u_t') kron (x_t x_t')] (I_N kron A), eq. (2)
    of the sheet, computed as (I kron A) G'G (I kron A) since
    (u_t u_t') kron (x_t x_t') = (u_t kron x_t)(u_t kron x_t)'."""
    N = U.shape[1]
    IA = np.kron(np.eye(N), np.linalg.inv(X.T @ X))
    G = scores(U, X)
    return IA @ (G.T @ G) @ IA


def cov_robust_literal(U, X):
    """Eq. (2) term by term (slow loop over t). Used only to check cov_robust."""
    N = U.shape[1]
    IA = np.kron(np.eye(N), np.linalg.inv(X.T @ X))
    meat = sum(np.kron(np.outer(u, u), np.outer(x, x)) for u, x in zip(U, X))
    return IA @ meat @ IA


def cov_hac(U, X, lags):
    """Newey-West version of V_R (Bartlett weights, no small-sample factor):
    the meat sums w_l (G_t G_{t-l}' + G_{t-l} G_t') over l = 0..L."""
    N = U.shape[1]
    IA = np.kron(np.eye(N), np.linalg.inv(X.T @ X))
    G = scores(U, X)
    S = G.T @ G
    for lag in range(1, lags + 1):
        Gl = G[lag:].T @ G[:-lag]
        S += (1.0 - lag / (lags + 1.0)) * (Gl + Gl.T)
    return IA @ S @ IA


def block_diagonal(V, N):
    """Keep the N diagonal blocks of V, set the cross-equation blocks to zero."""
    K = V.shape[0] // N
    return V * np.kron(np.eye(N), np.ones((K, K)))


def selector(N, K, pairs):
    """Rows selecting theta_{k,j} for (k, j) in pairs, with theta stacked by
    equation: theta_{k,j} is element k*K + j."""
    R = np.zeros((len(pairs), N * K))
    for r, (k, j) in enumerate(pairs):
        R[r, k * K + j] = 1.0
    return R
