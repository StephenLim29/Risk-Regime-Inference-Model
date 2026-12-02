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


def posterior_covariances(R, gamma, ridge=1e-10):
    """(K, n, n) covariance of rows of R (T, n) under each state's weights gamma[:, k].

    A tiny ridge keeps a state with almost no posterior mass positive definite.
    """
    w = gamma / gamma.sum(axis=0, keepdims=True)           # (T, K), columns sum to 1
    mu = w.T @ R                                            # (K, n)
    covs = []
    for k in range(gamma.shape[1]):
        D = R - mu[k]
        covs.append((w[:, k, None] * D).T @ D + ridge * np.eye(R.shape[1]))
    return np.stack(covs)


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

    def fit(self, features: pd.DataFrame, returns: pd.DataFrame | None = None):
        """Fit on `features`. Where the regime return covariances come from:

        returns=None (Phase 3): features contain the returns ("*_ret" columns),
            and Sigma_k is the un-standardized return block of the emission
            covariance.
        returns given (Phase 4): features carry no returns (e.g. TS-TCC
            embeddings), so Sigma_k is the posterior-weighted covariance of the
            training-window log returns,
                Sigma_k = sum_t g_tk (r_t - m_k)(r_t - m_k)' / sum_t g_tk,
            with g_tk the smoothed posteriors on the training window. That is
            exactly the M-step formula EM uses for the Phase 3 emission block,
            so the two models produce the same kind of Sigma_k. Smoothing is fine
            here: parameters use only training data, all in the past of the test year.
        """
        self.columns = list(features.columns)
        self.ret_cols = [c for c in self.columns if c.endswith("_ret")]
        self.ret_idx = [self.columns.index(c) for c in self.ret_cols]

        X = features.to_numpy()
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        Z = (X - self.mean_) / self.std_

        best, best_ll = None, -np.inf
        for r in range(self.n_restarts):
            m = self._new_hmm(self.seed + r)
            m.fit(Z)
            ll = self._restart_score(m, Z)
            if np.isfinite(ll) and ll > best_ll:
                best, best_ll = m, ll
        if best is None:
            raise RuntimeError("every HMM restart failed")
        self.loglik_ = best_ll
        self.converged_ = best.monitor_.converged

        covars = np.asarray(best.covars_)
        if returns is None:
            ret_cov = None
            ret_var = covars[:, self.ret_idx, self.ret_idx].mean(axis=1)
        else:
            R = np.log1p(returns.loc[features.index]).to_numpy()
            ret_cov = posterior_covariances(R, best.predict_proba(Z)) * TRADING_DAYS
            ret_var = np.trace(ret_cov, axis1=1, axis2=2) / R.shape[1]

        # Canonical labels: sort states by average return variance (calm -> stress).
        order = np.argsort(ret_var)
        self.startprob_ = best.startprob_[order]
        self.transmat_ = best.transmat_[np.ix_(order, order)]
        self.means_ = best.means_[order]
        self.covars_ = covars[order]
        self.ret_cov_ = None if ret_cov is None else ret_cov[order]
        return self

    def _new_hmm(self, seed):
        """One EM restart's model. Subclasses swap in a different estimator here."""
        return GaussianHMM(n_components=self.n_states, covariance_type="full",
                           n_iter=self.n_iter, tol=self.tol, min_covar=self.min_covar,
                           random_state=seed)

    def _restart_score(self, m, Z):
        """Objective used to pick the best restart (log-likelihood for ML EM)."""
        return m.score(Z)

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
        daily frequency). If fit() was given returns, these are the
        posterior-weighted covariances computed there instead.
        """
        if self.ret_cov_ is not None:
            return self.ret_cov_
        d = self.std_[self.ret_idx]
        D = np.outer(d, d)
        return np.stack([self.covars_[k][np.ix_(self.ret_idx, self.ret_idx)] * D * TRADING_DAYS
                         for k in range(self.n_states)])

    def regime_vols(self) -> np.ndarray:
        """(K, n_assets) annualized vol of each asset in each regime (for reporting)."""
        return np.sqrt(np.diagonal(self.return_covariances(), axis1=1, axis2=2))


# --------------------------------------------------------------------------
# Dirichlet (MAP) prior on the transition matrix (diagnostics Part B1)
# --------------------------------------------------------------------------

def dirichlet_transmat_alpha(n_states, kappa, d_target):
    """Dirichlet concentration for each row of A, centred on a target regime duration.

        a_star   = 1 - 1/d_target                     (A_ii with expected duration d_target)
        alpha_ii = kappa * a_star + 1
        alpha_ij = kappa * (1 - a_star) / (K - 1) + 1   for j != i

    kappa is the prior's weight in pseudo-transitions per row; kappa = 0 gives
    alpha = 1 everywhere (a flat prior), so MAP = ML.
    """
    a_star = 1 - 1 / d_target
    alpha = np.full((n_states, n_states), kappa * (1 - a_star) / (n_states - 1) + 1)
    np.fill_diagonal(alpha, kappa * a_star + 1)
    return alpha


def map_transmat(trans_counts, alpha):
    """MAP M-step for A under a Dirichlet(alpha_i.) prior on each row:

        A_ij ∝ xi_ij + alpha_ij - 1,   xi_ij = expected number of i -> j transitions.

    With alpha = 1 this is the ML update A_ij = xi_ij / sum_j xi_ij. The clip at
    0 only matters for alpha < 1 (never the case for dirichlet_transmat_alpha).
    """
    A = np.maximum(trans_counts + alpha - 1, 0)
    return A / A.sum(axis=1, keepdims=True)


class MAPGaussianHMM(GaussianHMM):
    """GaussianHMM whose M-step for A is the Dirichlet-MAP update.

    Set `transmat_alpha` (K x K) after construction (hmmlearn estimators must
    declare every __init__ argument explicitly, so it isn't a constructor arg).
    Everything else (start probs, means, covariances) uses hmmlearn's ML M-step.
    The convergence monitor tracks log-likelihood + log-prior, the objective
    MAP-EM increases monotonically.
    """
    transmat_alpha = None

    def log_prior(self):
        """Log Dirichlet density of A, up to a constant: sum (alpha - 1) log A."""
        w = self.transmat_alpha - 1
        with np.errstate(divide="ignore"):
            logA = np.log(self.transmat_)
        return float(np.where(w == 0, 0.0, w * logA).sum())

    def _do_mstep(self, stats):
        super()._do_mstep(stats)
        if "t" in self.params:
            self.transmat_ = map_transmat(stats["trans"], self.transmat_alpha)

    def _compute_lower_bound(self, curr_logprob):
        return curr_logprob + self.log_prior()


class PriorRegimeHMM(RegimeHMM):
    """RegimeHMM fit by MAP-EM with a Dirichlet prior on each row of A.

    Restarts are ranked by log-likelihood + log-prior (the MAP objective);
    loglik_ then holds that log-posterior. The prior is the same for every
    state, so the calm -> stress relabelling after fitting leaves it unchanged.
    """

    def __init__(self, n_states=2, kappa=200.0, d_target=63, **kw):
        super().__init__(n_states, **kw)
        self.kappa = kappa
        self.d_target = d_target
        self.alpha = dirichlet_transmat_alpha(n_states, kappa, d_target)

    def _new_hmm(self, seed):
        m = MAPGaussianHMM(n_components=self.n_states, covariance_type="full",
                           n_iter=self.n_iter, tol=self.tol, min_covar=self.min_covar,
                           random_state=seed)
        m.transmat_alpha = self.alpha
        return m

    def _restart_score(self, m, Z):
        return m.score(Z) + m.log_prior()
