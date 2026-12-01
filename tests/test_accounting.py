import numpy as np
import pandas as pd
import pytest

from account_simulator import simulate

DATES = pd.bdate_range("2020-01-01", periods=6)


def frame(rows, index=DATES, cols=("A", "B")):
    return pd.DataFrame(rows, index=index, columns=list(cols), dtype=float)


def test_buy_and_hold_matches_asset_growth():
    rets = frame([[0, 0], [0.10, -0.05], [0.02, 0.01], [-0.03, 0.04], [0, 0], [0.01, 0.01]])
    w = frame([[0.5, 0.5]], index=DATES[:1])
    out = simulate(w, rets, cost_bps=0)
    growth = (1 + rets.iloc[1:]).prod()
    assert np.isclose(out["nav"].iloc[-1], 0.5 * growth["A"] + 0.5 * growth["B"])
    assert out["turnover"].iloc[1:].sum() == 0


def test_turnover_uses_drifted_weights_and_charges_cost():
    rets = frame([[0, 0], [0.10, -0.10], [0, 0], [0, 0], [0, 0], [0, 0]])
    w = frame([[0.5, 0.5], [0.5, 0.5]], index=DATES[[0, 1]])
    out = simulate(w, rets, cost_bps=10)

    # Day 0: buy in from cash -> turnover 1.
    assert np.isclose(out["turnover"].iloc[0], 1.0)
    # Day 1: gross return 0; weights drift to 0.55/0.45; trade back to 0.5/0.5.
    assert np.isclose(out["gross_return"].iloc[1], 0.0)
    assert np.isclose(out["turnover"].iloc[1], 0.10)
    assert np.isclose(out["cost"].iloc[1], 0.10 * 10 / 10_000)
    expected_nav = (1 - 1.0 * 0.001) * (1 - 0.10 * 0.001)
    assert np.isclose(out["nav"].iloc[-1], expected_nav)


def test_weights_apply_from_next_day():
    # A huge return on the rebalance day itself must not be earned.
    rets = frame([[0.50, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]])
    w = frame([[1.0, 0.0]], index=DATES[:1])
    out = simulate(w, rets, cost_bps=0)
    assert np.isclose(out["nav"].iloc[-1], 1.0)


def test_net_return_compounds_to_nav():
    rng = np.random.default_rng(0)
    rets = frame(rng.normal(0, 0.01, size=(6, 2)))
    w = frame([[0.6, 0.4], [0.3, 0.7], [0.5, 0.5]], index=DATES[[0, 2, 4]])
    out = simulate(w, rets, cost_bps=7)
    assert np.isclose((1 + out["net_return"]).prod(), out["nav"].iloc[-1])


def test_rejects_invalid_weights():
    rets = frame(np.zeros((6, 2)))
    with pytest.raises(ValueError):
        simulate(frame([[0.6, 0.6]], index=DATES[:1]), rets)     # sums to 1.2
    with pytest.raises(ValueError):
        simulate(frame([[1.5, -0.5]], index=DATES[:1]), rets)    # short
