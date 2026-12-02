"""Diagnostics Part B tests: Dirichlet-MAP transition update and hybrid observations."""
import numpy as np
import pandas as pd
import pytest

from backtest import walk_forward_weights
from hmm_regime import (MAPGaussianHMM, PriorRegimeHMM, RegimeHMM, dirichlet_transmat_alpha,
                        make_features, map_transmat)
from test_hmm import regime_returns
from variants import HMMVariantERC, hybrid_features


@pytest.fixture(scope="module")
def data():
    returns, _ = regime_returns(end="2011-12-31")
    return returns, make_features(returns)


def test_alpha_matches_spec():
    K, kappa, d = 2, 200.0, 63
    a_star = 1 - 1 / d
    alpha = dirichlet_transmat_alpha(K, kappa, d)
    np.testing.assert_allclose(np.diag(alpha), kappa * a_star + 1)
    np.testing.assert_allclose(alpha[0, 1], kappa * (1 - a_star) / (K - 1) + 1)
    np.testing.assert_allclose(dirichlet_transmat_alpha(3, 0.0, d), 1.0)


def test_map_update_reduces_to_ml_when_kappa_zero():
    rng = np.random.default_rng(0)
    for K in (2, 3):
        counts = rng.gamma(2.0, 50.0, size=(K, K))
        ml = counts / counts.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(map_transmat(counts, dirichlet_transmat_alpha(K, 0.0, 63)), ml)


def test_map_fit_with_kappa_zero_equals_ml_fit(data):
    _, feats = data
    ml = RegimeHMM(2, n_restarts=2).fit(feats)
    map0 = PriorRegimeHMM(2, kappa=0.0, d_target=63, n_restarts=2).fit(feats)
    np.testing.assert_allclose(map0.transmat_, ml.transmat_)
    np.testing.assert_allclose(map0.means_, ml.means_)
    np.testing.assert_allclose(map0.covars_, ml.covars_)


def test_rows_of_A_sum_to_one(data):
    _, feats = data
    rng = np.random.default_rng(1)
    for d in (21, 63, 126):
        alpha = dirichlet_transmat_alpha(2, 200.0, d)
        A = map_transmat(rng.gamma(2.0, 10.0, size=(2, 2)), alpha)
        np.testing.assert_allclose(A.sum(axis=1), 1.0)
        fitted = PriorRegimeHMM(2, kappa=200.0, d_target=d, n_restarts=1).fit(feats)
        np.testing.assert_allclose(fitted.transmat_.sum(axis=1), 1.0)
        assert (fitted.transmat_ > 0).all()


def test_prior_pulls_toward_target(data):
    """A huge kappa makes the prior dominate the counts: A_ii -> a_star."""
    _, feats = data
    for d in (21, 126):
        fitted = PriorRegimeHMM(2, kappa=1e7, d_target=d, n_restarts=1).fit(feats)
        np.testing.assert_allclose(np.diag(fitted.transmat_), 1 - 1 / d, atol=1e-3)


def test_map_em_objective_is_monotone(data):
    """MAP-EM never decreases log-likelihood + log-prior (what the monitor tracks)."""
    _, feats = data
    Z = ((feats - feats.mean()) / feats.std(ddof=0)).to_numpy()
    m = MAPGaussianHMM(n_components=2, covariance_type="full", n_iter=30, tol=-np.inf,
                       random_state=0)
    m.transmat_alpha = dirichlet_transmat_alpha(2, 200.0, 21)
    m.fit(Z)
    hist = np.array(m.monitor_.history)
    assert (np.diff(hist) > -1e-6 * np.abs(hist[1:])).all()


class FakeEncoder:
    """Causal stand-in for the frozen TS-TCC encoder (20-day rolling stats)."""

    def transform(self, returns):
        r = np.log1p(returns)
        emb = pd.concat([r["SPY"].rolling(20).mean(), r["TLT"].rolling(20).mean(),
                         r["SPY"].rolling(20).std(), r["GLD"].rolling(20).std()], axis=1)
        emb.columns = [f"e{i}" for i in range(4)]
        return emb.dropna()


def test_hybrid_standardization_uses_only_training_data():
    returns, _ = regime_returns(seed=4)
    enc = FakeEncoder()
    observe = lambda r: hybrid_features(enc.transform(r), r)
    train = returns.loc[:"2010-12-31"]

    strat = HMMVariantERC("HY", observe, returns_cov=False, n_restarts=1)
    strat.fit(train)
    obs_train = observe(train)
    assert list(obs_train.columns) == ["e0", "e1", "e2", "e3"] + [f"{t}_ret" for t in returns.columns]
    np.testing.assert_allclose(strat.model.mean_, obs_train.mean().to_numpy())
    np.testing.assert_allclose(strat.model.std_, obs_train.std(ddof=0).to_numpy())

    # Data after the training window never reaches the scaler or the parameters...
    shocked = returns.copy()
    shocked.loc["2011-01-01":] *= 20
    strat2 = HMMVariantERC("HY", observe, returns_cov=False, n_restarts=1)
    strat2.fit(shocked.loc[:"2010-12-31"])
    np.testing.assert_array_equal(strat2.model.mean_, strat.model.mean_)
    np.testing.assert_array_equal(strat2.model.std_, strat.model.std_)
    # ...and later observations are standardized with the training statistics.
    full_obs = observe(returns)
    np.testing.assert_allclose(strat.model._standardize(full_obs),
                               (full_obs.to_numpy() - obs_train.mean().to_numpy())
                               / obs_train.std(ddof=0).to_numpy())


def test_hybrid_walk_forward_is_causal():
    returns, _ = regime_returns(seed=5)
    enc = FakeEncoder()
    observe = lambda r: hybrid_features(enc.transform(r), r)
    folds = []
    for y in (2011, 2012):
        prev, cur = returns.loc[str(y - 1)].index, returns.loc[str(y)].index
        folds.append(dict(year=y, train_start=returns.index[0], train_end=prev[-1],
                          test_start=cur[0], test_end=cur[-1]))
    rebal = pd.DatetimeIndex(returns.groupby(returns.index.to_period("M")).tail(1).index)
    make = lambda: HMMVariantERC("HY-D63", observe, returns_cov=False, d_target=63, n_restarts=1)
    base = walk_forward_weights(make(), returns, folds, rebal)
    np.testing.assert_allclose(base.sum(axis=1), 1.0)
    cutoff = pd.Timestamp("2011-06-30")
    shocked = returns.copy()
    shocked.loc[shocked.index > cutoff, "USO"] *= 5   # stays > -100%, so log returns exist
    assert (shocked > -1).all().all()
    after = walk_forward_weights(make(), shocked, folds, rebal)
    np.testing.assert_allclose(after.loc[:cutoff], base.loc[:cutoff], atol=1e-10)
