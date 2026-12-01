"""Phase 3: Gaussian HMM on raw features -> regime-conditioned covariance.

Model
-----
Features x_t (10-dim): for each of the 5 assets, the daily log return and
log(rv30), where rv30 is the annualized 30-day realized vol, the same definition
as features_sql in buildb.py. Logging rv makes its heavily right-skewed level
closer to Gaussian. Features are z-scored with training-window statistics only.

A K-state Gaussian HMM with full emission covariances is fit by EM (hmmlearn) on
the training window, using several random restarts and keeping the best
log-likelihood.

Regime-conditioned covariance (what ERC consumes):

    Sigma_hat_t = sum_k gamma_{t,k} Sigma_k

where Sigma_k is the return block of state k's emission covariance, converted
back to return units and annualized, and gamma_{t,k} = P(s_t = k | x_1..x_t) is
the FILTERED posterior from the forward recursion.

Why not smoothed posteriors?
----------------------------
hmmlearn's predict_proba / score_samples run forward-backward and return
P(s_t = k | x_1..x_T): the backward pass carries information from every day
after t back to t. At a rebalance on day t, that means the regime estimate (and
so the weights) would be shaped by the crash that has not happened yet: lookahead.
Worse, the estimate for a given past day keeps changing as data arrives, so a
backtest that runs it once over the full sample uses a number nobody could have
had. The forward filter only conditions on x_1..x_t; appending future data
never changes it. tests/test_hmm.py checks both properties.

(Smoothing inside the *training* window during EM is fine: parameters are
fit once on data that is entirely in the past relative to the test year.)

Label switching
---------------
EM state indices are arbitrary, and each annual refit can permute them. The
covariance mix sum_k gamma_k Sigma_k is invariant to the permutation, so
weights are unaffected. But anything that names a regime (plots, "stress"
probability, regime-conditional stats across folds) is not. After every fit the
states are relabelled by ascending average return variance, so state 0 is always
the calmest regime and state K-1 the most stressed.
"""
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import multivariate_normal

TRADING_DAYS = 252
RV_WINDOW = 30


def make_features(simple_returns: pd.DataFrame, rv_window=RV_WINDOW) -> pd.DataFrame:
    """[log returns | log rv] per asset from simple returns. Uses data <= t only.

    The first rv_window - 1 days are dropped (incomplete rv window).
    """
    log_ret = np.log1p(simple_returns)
    rv = np.sqrt(TRADING_DAYS * (log_ret ** 2).rolling(rv_window).mean())
    feats = pd.concat([log_ret.add_suffix("_ret"), np.log(rv).add_suffix("_logrv")], axis=1)
    return feats.dropna()


def forward_filter(log_b, startprob, transmat):
    """Filtered posteriors gamma[t, k] = P(s_t = k | x_1..x_t).

    log_b: (T, K) emission log-likelihoods log p(x_t | s_t = k).

    Scaled forward recursion (Rabiner 1989):
        predict  pi_t   = gamma_{t-1} A            (P(s_t | x_1..x_{t-1}))
        update   gamma_t ∝ pi_t * p(x_t | s_t)
    Each step is renormalized, and the emission likelihoods are shifted by
    their per-row max before exponentiating (the shift cancels in the
    normalization), so nothing under- or overflows.
    """
    T, K = log_b.shape
    b = np.exp(log_b - log_b.max(axis=1, keepdims=True))
    gamma = np.empty((T, K))
    g = startprob * b[0]
    gamma[0] = g / g.sum()
    for t in range(1, T):
        g = (gamma[t - 1] @ transmat) * b[t]
        s = g.sum()
        # Every state assigns ~0 likelihood relative to the best: fall back to the prediction.
        gamma[t] = g / s if s > 0 else gamma[t - 1] @ transmat
    return gamma


class RegimeHMM:
    """Gaussian HMM on standardized features, with states sorted calm -> stress."""

    def __init__(self, n_states=3, n_restarts=5, n_iter=500, tol=1e-4,
                 min_covar=1e-3, seed=0):
        self.n_states = n_states
        self.n_restarts = n_restarts
        self.n_iter = n_iter
        self.tol = tol
        self.min_covar = min_covar
        self.seed = seed

    def fit(self, features: pd.DataFrame):
        self.columns = list(features.columns)
        self.ret_cols = [c for c in self.columns if c.endswith("_ret")]
        self.ret_idx = [self.columns.index(c) for c in self.ret_cols]

        X = features.to_numpy()
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        Z = (X - self.mean_) / self.std_

        best, best_ll = None, -np.inf
        for r in range(self.n_restarts):
            m = GaussianHMM(n_components=self.n_states, covariance_type="full",
                            n_iter=self.n_iter, tol=self.tol, min_covar=self.min_covar,
                            random_state=self.seed + r)
            m.fit(Z)
            ll = m.score(Z)
            if np.isfinite(ll) and ll > best_ll:
                best, best_ll = m, ll
        if best is None:
            raise RuntimeError("every HMM restart failed")
        self.loglik_ = best_ll
        self.converged_ = best.monitor_.converged

        # Canonical labels: sort states by average return variance (calm -> stress).
        covars = np.asarray(best.covars_)
        ret_var = covars[:, self.ret_idx, self.ret_idx].mean(axis=1)
        order = np.argsort(ret_var)
        self.startprob_ = best.startprob_[order]
        self.transmat_ = best.transmat_[np.ix_(order, order)]
        self.means_ = best.means_[order]
        self.covars_ = covars[order]
        return self

    def _standardize(self, features):
        return (features[self.columns].to_numpy() - self.mean_) / self.std_

    def log_emission(self, features: pd.DataFrame) -> np.ndarray:
        Z = self._standardize(features)
        return np.column_stack([multivariate_normal.logpdf(Z, self.means_[k], self.covars_[k])
                                for k in range(self.n_states)])

    def filtered_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        """Causal regime probabilities for every row of `features`."""
        gamma = forward_filter(self.log_emission(features), self.startprob_, self.transmat_)
        return pd.DataFrame(gamma, index=features.index,
                            columns=[f"p{k}" for k in range(self.n_states)])

    def return_covariances(self) -> np.ndarray:
        """(K, n_assets, n_assets) annualized return covariance of each regime.

        Un-standardizes the return block of each emission covariance:
        Sigma_k = D C_k D * 252, with D = diag(training std of each return).
        Log returns stand in for simple returns (they agree to second order at
        daily frequency).
        """
        d = self.std_[self.ret_idx]
        D = np.outer(d, d)
        return np.stack([self.covars_[k][np.ix_(self.ret_idx, self.ret_idx)] * D * TRADING_DAYS
                         for k in range(self.n_states)])

    def regime_vols(self) -> np.ndarray:
        """(K, n_assets) annualized vol of each asset in each regime (for reporting)."""
        return np.sqrt(np.diagonal(self.return_covariances(), axis1=1, axis2=2))
