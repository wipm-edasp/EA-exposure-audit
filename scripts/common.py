"""Shared helpers: OLS/logit with HC1, bootstrap, exact tests. numpy/scipy only."""
import numpy as np
from scipy import stats


def ols_hc1(X, y):
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    meat = X.T @ (X * (resid ** 2)[:, None])
    V = XtX_inv @ meat @ XtX_inv * n / (n - k)
    se = np.sqrt(np.diag(V))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    return beta, se, p, n


def logit_hc1(X, y, maxit=60, tol=1e-10):
    X = np.asarray(X, float); y = np.asarray(y, float)
    keep = np.isfinite(X).all(1) & np.isfinite(y)
    X, y = X[keep], y[keep]
    n, k = X.shape
    b = np.zeros(k)
    for _ in range(maxit):
        eta = np.clip(X @ b, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        w = np.clip(p * (1 - p), 1e-8, None)
        z = eta + (y - p) / w
        XtWX = X.T @ (X * w[:, None]) + 1e-9 * np.eye(k)
        b_new = np.linalg.pinv(XtWX) @ (X.T @ (w * z))
        if np.max(np.abs(b_new - b)) < tol:
            b = b_new
            break
        b = b_new
    eta = np.clip(X @ b, -30, 30); p = 1 / (1 + np.exp(-eta))
    XtWX_inv = np.linalg.pinv(X.T @ (X * (p * (1 - p))[:, None]))
    meat = X.T @ (X * ((y - p) ** 2)[:, None])
    V = XtWX_inv @ meat @ XtWX_inv * n / (n - k)
    se = np.sqrt(np.diag(V))
    z = b / se
    pv = 2 * stats.norm.sf(np.abs(z))
    return b, se, pv, n


def boot_median_pct(x, q=(2.5, 97.5), B=10000, seed=7):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    rng = np.random.default_rng(seed)
    bs = np.median(rng.choice(x, (B, x.size)), axis=1)
    return np.percentile(bs, q)


def boot_mean_ci(x, B=10000, seed=11):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (B, x.size)).mean(axis=1)
    return np.percentile(bs, [2.5, 97.5])


def boot_diff_rate(y, arm, B=5000, seed=13):
    """bootstrap CI for a paired rate difference arm - base (both binary)."""
    y = np.asarray(y, float); arm = np.asarray(arm, float)
    d = arm - y
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, (B, d.size))
    return np.percentile(d[idx].mean(axis=1) * 100, [2.5, 97.5])


def tost_p(deltas, bound=0.5):
    """Two one-sided tests for equivalence within +/- bound (paired deltas)."""
    d = np.asarray([v for v in deltas if np.isfinite(v)], float)
    n = d.size; m = d.mean(); sd = d.std(ddof=1); se = sd / np.sqrt(n)
    t_lo = (m + bound) / se          # H0: mu <= -bound
    t_hi = (bound - m) / se          # H0: mu >= +bound
    p_lo = stats.t.sf(t_lo, n - 1)
    p_hi = stats.t.sf(t_hi, n - 1)
    ci90 = stats.t.interval(0.90, n - 1, loc=m, scale=se)
    return dict(n=n, mean=m, sd=sd, ci90=[float(ci90[0]), float(ci90[1])],
                p_tost=float(max(p_lo, p_hi)), p_lo=float(p_lo), p_hi=float(p_hi))
