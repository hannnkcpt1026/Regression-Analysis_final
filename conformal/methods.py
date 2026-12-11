"""Prediction-interval methods. Each returns (lo, hi) arrays evaluated at x_new."""
import numpy as np
from scipy import stats
from scipy.interpolate import make_smoothing_spline

from .config import RHO_FLOOR_FRAC


# ---------------- OLS helpers ----------------
def design(x):
    return np.column_stack([np.ones_like(x), x])


def ols_fit(x, y):
    X = design(x)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta, X


def split_indices(n, rng):
    """Random equal split into fitting set I1 and calibration set I2."""
    perm = rng.permutation(n)
    return perm[: n // 2], perm[n // 2:]


def conformal_quantile(scores, alpha):
    """k-th smallest score with k = ceil((m+1)(1-alpha)); +inf if k > m."""
    m = len(scores)
    k = int(np.ceil((m + 1) * (1 - alpha)))
    return np.inf if k > m else np.sort(scores)[k - 1]


#  Classical Gaussian OLS PI ----------------
def classical_pi(x, y, x_new, alpha):
    """Fits on all n points; valid under linearity + normal homoskedastic errors."""
    beta, X = ols_fit(x, y)
    n, p = X.shape
    resid = y - X @ beta
    s2 = resid @ resid / (n - p)
    XtX_inv = np.linalg.inv(X.T @ X)
    X0 = design(x_new)
    h = np.einsum("ij,jk,ik->i", X0, XtX_inv, X0)   # leverage x0'(X'X)^{-1}x0
    half = stats.t.ppf(1 - alpha / 2, df=n - p) * np.sqrt(s2 * (1 + h))
    mu = X0 @ beta
    return mu - half, mu + half


#  Split conformal (Lei et al. 2018, Alg. 2) ----------------
def split_conformal_pi(x, y, x_new, alpha, rng):
    i1, i2 = split_indices(len(x), rng)
    beta, _ = ols_fit(x[i1], y[i1])
    R = np.abs(y[i2] - design(x[i2]) @ beta)
    d = conformal_quantile(R, alpha)
    mu = design(x_new) @ beta
    return mu - d, mu + d


#  Locally weighted split conformal (Sec. 5.2) ----------------
def fit_rho(x1, abs_res1):
    """rho_hat(x) ~ E[|Y - mu(X)| | X = x]: smoothing spline of |residuals| on x,
    smoothness chosen by GCV (same idea as R's smooth.spline). Fit on I1 only."""
    order = np.argsort(x1)
    spline = make_smoothing_spline(x1[order], abs_res1[order])
    floor = RHO_FLOOR_FRAC * abs_res1.mean()
    return lambda z: np.maximum(spline(z), floor)


def lw_split_conformal_pi(x, y, x_new, alpha, rng):
    i1, i2 = split_indices(len(x), rng)
    beta, X1 = ols_fit(x[i1], y[i1])
    rho = fit_rho(x[i1], np.abs(y[i1] - X1 @ beta))       # I1 only -> keeps exchangeability
    R = np.abs(y[i2] - design(x[i2]) @ beta) / rho(x[i2])  # normalized scores on I2
    d = conformal_quantile(R, alpha)
    mu, r_new = design(x_new) @ beta, rho(x_new)
    return mu - d * r_new, mu + d * r_new


METHODS = {
    "OLS": lambda x, y, xn, a, rng: classical_pi(x, y, xn, a),
    "Split": split_conformal_pi,
    "LW-Split": lw_split_conformal_pi,
}
