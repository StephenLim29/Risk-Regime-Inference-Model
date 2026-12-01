import numpy as np
import pandas as pd

import metrics


def test_max_drawdown_counts_from_starting_capital():
    nav = pd.Series([1.0, 1.2, 0.9, 1.1, 0.6, 1.5])
    assert np.isclose(metrics.max_drawdown(nav), 0.6 / 1.2 - 1)
    assert np.isclose(metrics.max_drawdown(pd.Series([0.9, 0.8])), -0.2)


def test_cagr_and_calmar():
    nav = pd.Series(np.linspace(1.0, 2.0, 253))  # exactly one year of returns
    assert np.isclose(metrics.cagr(nav), 1.0)
    assert np.isnan(metrics.calmar(nav))          # no drawdown -> undefined


def test_sharpe_annualizes():
    r = pd.Series([0.01, -0.01] * 126 + [0.002])
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert np.isclose(metrics.sharpe(r), expected)
