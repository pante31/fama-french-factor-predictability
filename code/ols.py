"""Own implementation (numpy) of single-equation OLS, its covariance matrices
and Wald/F tests. Every function is checked against statsmodels in the task
modules (see checks.record), as the general instructions require.

Notation (project sheet): y = X theta + u, X is T x K with a constant in the
first column, A = (X'X)^{-1}, u_hat the OLS residuals, h_tt = x_t' A x_t the
leverage of observation t.
"""
import numpy as np
from scipy import stats


class OLS:
    """OLS of y (length T) on X (T x K)."""

    def __init__(self, X, y):
        self.X = np.asarray(X, float)
        self.y = np.asarray(y, float)
        self.T, self.K = self.X.shape
        self.A = np.linalg.inv(self.X.T @ self.X)                 # A = (X'X)^{-1}
        self.theta = self.A @ (self.X.T @ self.y)                 # theta = A X'y
        self.fitted = self.X @ self.theta
        self.resid = self.y - self.fitted
        self.h = np.einsum("ij,jk,ik->i", self.X, self.A, self.X)  # h_tt = x_t' A x_t

    # ---------------------------------------------------------- fit
    @property
    def rss(self):
        return float(self.resid @ self.resid)

    @property
    def tss(self):
        yc = self.y - self.y.mean()
        return float(yc @ yc)

    @property
    def r2(self):
        return 1.0 - self.rss / self.tss

    @property
    def r2_adj(self):
        return 1.0 - (1.0 - self.r2) * (self.T - 1) / (self.T - self.K)

    # ---------------------------------------------------------- covariances
    def cov_classical(self):
        """s^2 A with s^2 = u'u / (T - K): valid under homoskedasticity."""
        return self.rss / (self.T - self.K) * self.A

    def _sandwich(self, w):
        """A (sum_t w_t x_t x_t') A, the common form of HC0 and HC2."""
        meat = (self.X.T * w) @ self.X
        return self.A @ meat @ self.A

    def cov_hc0(self):
        """White (HC0): weights u_t^2."""
        return self._sandwich(self.resid ** 2)

    def cov_hc2(self):
        """HC2: weights u_t^2 / (1 - h_tt). OLS residuals are too small on
        average, E[u_t^2] = sigma^2 (1 - h_tt) under homoskedasticity, and most
        so where the leverage is high; dividing by 1 - h_tt undoes this."""
        return self._sandwich(self.resid ** 2 / (1.0 - self.h))

    def cov_hac(self, lags):
        """Newey-West (Bartlett weights 1 - l/(L+1)), no small-sample factor:
        A [sum_l w_l sum_t (g_t g_{t-l}' + g_{t-l} g_t')] A with g_t = x_t u_t."""
        g = self.X * self.resid[:, None]
        S = g.T @ g
        for lag in range(1, lags + 1):
            G = g[lag:].T @ g[:-lag]
            S += (1.0 - lag / (lags + 1.0)) * (G + G.T)
        return self.A @ S @ self.A

    # ---------------------------------------------------------- tests
    def f_classical(self, R):
        """Classical F for H0: R theta = 0 (Wald form with s^2 A, divided by q).
        Reference distribution F(q, T - K)."""
        W, q, _ = wald(self.theta, self.cov_classical(), R)
        F = W / q
        return F, q, self.T - self.K, float(stats.f.sf(F, q, self.T - self.K))

    def f_classical_rss(self, R):
        """Same F from restricted and unrestricted RSS. Used only as a check, for
        R = [0 | I] (all slopes zero), where the restricted model is the mean."""
        q = R.shape[0]
        return ((self.tss - self.rss) / q) / (self.rss / (self.T - self.K))


def wald(theta, V, R, r=None):
    """Wald statistic for H0: R theta = r with covariance V of theta_hat.
    W = (R theta - r)' (R V R')^{-1} (R theta - r), chi2(q) under H0."""
    R = np.atleast_2d(R)
    d = R @ theta - (0.0 if r is None else r)
    W = float(d @ np.linalg.solve(R @ V @ R.T, d))
    q = R.shape[0]
    return W, q, float(stats.chi2.sf(W, q))


def slope_selector(K):
    """R = [0 | I_{K-1}]: picks the K-1 slopes, leaving out the constant."""
    return np.hstack([np.zeros((K - 1, 1)), np.eye(K - 1)])


def nw_lags(T):
    """Newey-West (1994) rule of thumb: floor(4 (T/100)^(2/9))."""
    return int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))
