"""Causality tests for the walk-forward splitter and the strategy harness."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from backtest import walk_forward_weights
from splitter import calendar, get_folds
from strategies import RiskParity, StaticWeights

TICKERS = ["GLD", "HYG", "SPY", "TLT", "USO"]


@pytest.fixture
def con():
    con = duckdb.connect(":memory:")
    dates = pd.bdate_range("2007-06-01", "2013-06-28")
    df = pd.DataFrame([(t, d, 0.001, 0.1) for d in dates for t in TICKERS],
                      columns=["ticker", "date", "log_ret", "rv30"])
    con.register("df", df)
    con.execute("CREATE TABLE features_sql AS "
                "SELECT ticker, date::DATE AS date, log_ret, rv30 FROM df")
    calendar(con)
    return con


def test_folds_expand_and_are_causal(con):
    folds = get_folds(con, first_test_year=2010)
    assert [f["year"] for f in folds] == [2010, 2011, 2012, 2013]
    for f in folds:
        assert f["train_end"] < f["test_start"]
        assert f["train_start"] == folds[0]["train_start"]


def fake_returns(seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2008-01-01", "2013-12-31")
    return pd.DataFrame(rng.normal(0, 0.01, (len(idx), 5)), index=idx, columns=TICKERS)


def fake_folds(returns):
    folds = []
    for y in range(2010, 2014):
        prev, cur = returns.loc[str(y - 1)].index, returns.loc[str(y)].index
        folds.append(dict(year=y, train_start=returns.index[0], train_end=prev[-1],
                          test_start=cur[0], test_end=cur[-1]))
    return folds


def month_ends(returns):
    return pd.DatetimeIndex(returns.groupby(returns.index.to_period("M")).tail(1).index)


def test_risk_parity_weights_do_not_see_the_future():
    """Corrupting returns after date T must not change any weight decided on or before T."""
    returns = fake_returns()
    folds, rebal = fake_folds(returns), month_ends(returns)
    base = walk_forward_weights(RiskParity(), returns, folds, rebal)

    cutoff = pd.Timestamp("2011-06-30")
    shocked = returns.copy()
    shocked.loc[shocked.index > cutoff, "USO"] *= 25
    after = walk_forward_weights(RiskParity(), shocked, folds, rebal)

    pd.testing.assert_frame_equal(base.loc[:cutoff], after.loc[:cutoff])
    assert not np.allclose(base.loc[cutoff:].iloc[1:], after.loc[cutoff:].iloc[1:])


def test_rebalance_dates_cover_each_test_year_once():
    returns = fake_returns()
    folds, rebal = fake_folds(returns), month_ends(returns)
    w = walk_forward_weights(StaticWeights("x", {"SPY": 1.0}), returns, folds, rebal)
    assert w.index[0] == folds[0]["train_end"]
    assert w.index[-1] < folds[-1]["test_end"]
    assert w.index.is_unique and len(w) == 12 * len(folds)
