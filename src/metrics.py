"""Performance metrics computed from the daily output of account_simulator.simulate.

Sharpe uses a zero risk-free rate (returns are not in excess of T-bills), so it is
best read as a return/risk ratio for comparing strategies against each other.
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def drawdown(nav: pd.Series) -> pd.Series:
    """Fractional distance below the running peak (0 at a new high, negative otherwise).
    The peak includes the starting capital of 1."""
    peak = np.maximum(nav.cummax(), 1.0)
    return nav / peak - 1.0


def max_drawdown(nav: pd.Series) -> float:
    return float(drawdown(nav).min())


def cagr(nav: pd.Series) -> float:
    years = (len(nav) - 1) / TRADING_DAYS
    return float(nav.iloc[-1] ** (1.0 / years) - 1.0)


def annualized_vol(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe(returns: pd.Series) -> float:
    vol = returns.std(ddof=1)
    return float(returns.mean() / vol * np.sqrt(TRADING_DAYS)) if vol > 0 else np.nan


def calmar(nav: pd.Series) -> float:
    mdd = max_drawdown(nav)
    return cagr(nav) / abs(mdd) if mdd < 0 else np.nan


def annual_turnover(turnover: pd.Series) -> float:
    """Average yearly sum of |w_t - w_t^-|, excluding the initial buy-in from cash."""
    years = (len(turnover) - 1) / TRADING_DAYS
    return float(turnover.iloc[1:].sum() / years)


def summarize(daily: pd.DataFrame) -> dict:
    r, nav = daily["net_return"].iloc[1:], daily["nav"]
    return {
        "cagr": cagr(nav),
        "ann_vol": annualized_vol(r),
        "sharpe": sharpe(r),
        "max_drawdown": max_drawdown(nav),
        "calmar": calmar(nav),
        "annual_turnover": annual_turnover(daily["turnover"]),
        "total_cost": float(daily["cost"].sum()),
    }
