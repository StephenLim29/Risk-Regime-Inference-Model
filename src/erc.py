"""Equal Risk Contribution (ERC) weights for any covariance matrix.

Math
----
Portfolio volatility sigma(w) = sqrt(w' S w) is homogeneous of degree 1, so by
Euler's theorem it splits exactly into per-asset pieces:

    sigma(w) = sum_i w_i * d sigma / d w_i = sum_i w_i (S w)_i / sigma(w)

The risk contribution of asset i is RC_i = w_i (S w)_i, and sum_i RC_i = w' S w.
ERC asks for RC_i = RC_j for all i, j (more generally RC_i / w'Sw = b_i for a
risk budget b; ERC is b_i = 1/n).

Solving it
----------
Directly solving RC_i = RC_j is non-convex. Use the convex reformulation
(Maillard, Roncalli & Teiletche 2010; Spinu 2013):

    min_y  0.5 * y' S y  -  sum_i b_i ln(y_i),     y > 0

The first-order condition is (S y)_i = b_i / y_i, i.e. y_i (S y)_i = b_i, so the
risk contributions of y are exactly the budget. Normalizing w = y / sum(y)
scales every RC by the same constant, so w is the (unique, long-only) ERC portfolio.

We minimize it by cyclical coordinate descent (Griveau-Billion, Richard &
Roncalli 2013). Holding the others fixed, the condition for coordinate i is the
quadratic  S_ii y_i^2 + c_i y_i - b_i = 0  with  c_i = sum_{j != i} S_ij y_j,
whose positive root is

    y_i = (-c_i + sqrt(c_i^2 + 4 S_ii b_i)) / (2 S_ii)
"""
import numpy as np


def risk_contributions(w, cov):
    """RC_i = w_i (S w)_i. Sums to the portfolio variance w' S w."""
    w = np.asarray(w, dtype=float)
    return w * (np.asarray(cov, dtype=float) @ w)


def erc_weights(cov, budget=None, tol=1e-12, max_iter=10_000):
    """Long-only weights (summing to 1) whose risk contributions match `budget`.

    cov:    (n, n) symmetric positive-definite covariance matrix.
    budget: (n,) positive risk budget; defaults to equal (ERC).
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    if cov.shape != (n, n):
        raise ValueError(f"cov must be square, got {cov.shape}")
    if not np.allclose(cov, cov.T):
        raise ValueError("cov must be symmetric")
    diag = np.diag(cov)
    if np.any(diag <= 0) or not np.all(np.isfinite(cov)):
        raise ValueError("cov must have a positive, finite diagonal")

    b = np.full(n, 1.0 / n) if budget is None else np.asarray(budget, dtype=float)
    if b.shape != (n,) or np.any(b <= 0):
        raise ValueError("budget must be a positive vector of length n")
    b = b / b.sum()

    # Start from inverse-vol weights (the exact answer when assets are uncorrelated).
    y = 1.0 / np.sqrt(diag)
    y = y / np.sqrt(y @ cov @ y)

    for _ in range(max_iter):
        y_old = y.copy()
        for i in range(n):
            c = cov[i] @ y - cov[i, i] * y[i]
            y[i] = (-c + np.sqrt(c * c + 4.0 * cov[i, i] * b[i])) / (2.0 * cov[i, i])
        if np.max(np.abs(y - y_old)) < tol * np.max(np.abs(y)):
            break
    else:
        raise RuntimeError("ERC coordinate descent did not converge")

    return y / y.sum()
