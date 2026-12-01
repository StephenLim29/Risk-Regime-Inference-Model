"""Phase 3 tests: forward filter correctness, causality, and canonical state order."""
import numpy as np
import pandas as pd
import pytest
from hmmlearn.hmm import GaussianHMM
from scipy.stats import multivariate_normal

from backtest import walk_forward_weights
from erc import risk_contributions
from hmm_regime import RegimeHMM, forward_filter, make_features
from strategies import HMMRegimeERC

TICKERS = ["GLD", "HYG", "SPY", "TLT", "USO"]
CALM_VOL, STRESS_VOL = 0.006, 0.025


def regime_returns(seed=0, start="2008-01-01", end="2013-12-31", block=120):
    """Daily returns alternating calm / stressed blocks of `block` days."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    stressed = (np.arange(len(idx)) // block) % 2 == 1
    vol = np.where(stressed, STRESS_VOL, CALM_VOL)[:, None]
    returns = pd.DataFrame(rng.normal(0, 1, (len(idx), 5)) * vol, index=idx, columns=TICKERS)
    return returns, pd.Series(stressed, index=idx)


@pytest.fixture(scope="module")
def fitted():
    returns, stressed = regime_returns()
    feats = make_features(returns)
    model = RegimeHMM(n_states=2, n_restarts=2).fit(feats)
    return model, feats, stressed


def test_forward_filter_matches_hmmlearn_on_last_day():
    """At t = T, filtered and smoothed posteriors coincide; before T they differ."""
    rng = np.random.default_rng(1)
    X = np.concatenate([rng.normal(0, 1, (200, 2)), rng.normal(3, 2, (200, 2)),
                        rng.normal(0, 1, (200, 2))])
    m = GaussianHMM(n_components=2, covariance_type="full", random_state=0).fit(X)
    smoothed = m.predict_proba(X)
    log_b = np.column_stack([
        multivariate_normal.logpdf(X, m.means_[k], m.covars_[k])
        for k in range(2)])
    filtered = forward_filter(log_b, m.startprob_, m.transmat_)

    np.testing.assert_allclose(filtered.sum(axis=1), 1.0)
    np.testing.assert_allclose(filtered[-1], smoothed[-1], atol=1e-8)
    assert np.abs(filtered[:-1] - smoothed[:-1]).max() > 1e-3


def test_filtered_proba_ignores_future_data(fitted):
    model, feats, _ = fitted
    full = model.filtered_proba(feats)
    t = 700
    prefix = model.filtered_proba(feats.iloc[:t])
    pd.testing.assert_frame_equal(prefix, full.iloc[:t])

    shocked = feats.copy()
    shocked.iloc[t:] *= 5
    pd.testing.assert_frame_equal(model.filtered_proba(shocked).iloc[:t], full.iloc[:t])


def test_states_sorted_calm_to_stress_and_recover_regimes(fitted):
    model, feats, stressed = fitted
    vols = model.regime_vols().mean(axis=1)
    assert vols[0] < vols[1]
    np.testing.assert_allclose(vols, np.array([CALM_VOL, STRESS_VOL]) * np.sqrt(252), rtol=0.25)

    p_stress = model.filtered_proba(feats)["p1"]
    hit = ((p_stress > 0.5) == stressed.loc[p_stress.index]).mean()
    assert hit > 0.85


def test_hmm_erc_weights_are_valid_and_causal():
    returns, _ = regime_returns(seed=2)
    folds = []
    for y in (2011, 2012):
        prev, cur = returns.loc[str(y - 1)].index, returns.loc[str(y)].index
        folds.append(dict(year=y, train_start=returns.index[0], train_end=prev[-1],
                          test_start=cur[0], test_end=cur[-1]))
    rebal = pd.DatetimeIndex(returns.groupby(returns.index.to_period("M")).tail(1).index)

    base = walk_forward_weights(HMMRegimeERC(n_states=2, n_restarts=1), returns, folds, rebal)
    assert (base.to_numpy() > 0).all()
    np.testing.assert_allclose(base.sum(axis=1), 1.0)

    cutoff = pd.Timestamp("2011-06-30")
    shocked = returns.copy()
    shocked.loc[shocked.index > cutoff, "USO"] *= 25
    after = walk_forward_weights(HMMRegimeERC(n_states=2, n_restarts=1), shocked, folds, rebal)
    pd.testing.assert_frame_equal(base.loc[:cutoff], after.loc[:cutoff])


def test_mixture_covariance_gives_equal_risk(fitted):
    model, feats, _ = fitted
    strat = HMMRegimeERC(n_states=2)
    strat.model = model
    returns, _ = regime_returns()
    cov = strat.covariance(returns.iloc[:500])
    w = strat.weights(returns.iloc[:500]).to_numpy()
    rc = risk_contributions(w, cov)
    np.testing.assert_allclose(rc / rc.sum(), 0.2, atol=1e-8)
