"""Portfolio accounting: target weights -> daily returns, turnover, costs, NAV.

Timing convention (strictly causal)
-----------------------------------
* A target weight dated t is decided at the close of day t using data <= t.
* It earns returns from day t+1 onward.
* Between rebalances the weights drift with prices:
      w_{i,t} = w_{i,t-1} (1 + r_{i,t}) / (1 + r_{p,t})
* On a rebalance date we trade from the drifted weights w_{t^-} to the target w_t:
      turnover_t = sum_i |w_{i,t} - w_{i,t^-}|
      cost_t     = c * turnover_t          (c = cost_bps / 10_000)
  and the cost is taken out of NAV at that close.
* The portfolio starts in cash (NAV = 1), so the first rebalance has turnover 1
  and pays the cost of buying in.

Weights must be long-only, fully invested (sum to 1), with no cash or leverage.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "regime.duckdb"

DEFAULT_COST_BPS = 5.0


def create_rebalance_view(con):
    """Last trading day of each month in the calendar."""
    con.execute("""
        CREATE OR REPLACE VIEW rebalance AS
            SELECT MAX(date) AS date
            FROM calendar
            GROUP BY DATE_TRUNC('month', date)
            ORDER BY date
    """)


def load_simple_returns(con) -> pd.DataFrame:
    """Wide (date x ticker) daily simple returns P_t / P_{t-1} - 1 on the calendar dates."""
    df = con.sql("""
        WITH r AS (
            SELECT ticker, date,
                   adj_close / LAG(adj_close) OVER (PARTITION BY ticker ORDER BY date) - 1
                       AS simple_ret
            FROM prices
        )
        SELECT r.date, r.ticker, r.simple_ret
        FROM r
        JOIN calendar USING (date)
        ORDER BY r.date, r.ticker
    """).df()
    wide = df.pivot(index="date", columns="ticker", values="simple_ret")
    wide.index = pd.to_datetime(wide.index)
    wide.columns.name = None
    assert not wide.isna().any().any(), "NaN in simple returns"
    return wide


def save_target_weights(con, strategy, weights: pd.DataFrame):
    """Replace one strategy's rows in the long-format target_weights table."""
    con.execute("""
        CREATE TABLE IF NOT EXISTS target_weights (
            strategy VARCHAR,
            date     DATE,
            ticker   VARCHAR,
            weight   DOUBLE,
            PRIMARY KEY (strategy, date, ticker)
        )
    """)
    long = (weights.rename_axis("date").reset_index()
            .melt(id_vars="date", var_name="ticker", value_name="weight"))
    long.insert(0, "strategy", strategy)
    con.execute("DELETE FROM target_weights WHERE strategy = ?", [strategy])
    con.register("tw_new", long)
    con.execute("INSERT INTO target_weights SELECT strategy, date::DATE, ticker, weight FROM tw_new")
    con.unregister("tw_new")


def load_target_weights(con, strategy) -> pd.DataFrame:
    df = con.execute("""
        SELECT date, ticker, weight FROM target_weights
        WHERE strategy = ? ORDER BY date, ticker
    """, [strategy]).df()
    wide = df.pivot(index="date", columns="ticker", values="weight")
    wide.index = pd.to_datetime(wide.index)
    wide.columns.name = None
    return wide


def validate_weights(weights: pd.DataFrame, tol=1e-9):
    w = weights.to_numpy()
    if np.isnan(w).any():
        raise ValueError("NaN in target weights")
    if (w < -tol).any():
        raise ValueError("negative target weights (long-only harness)")
    bad = np.abs(w.sum(axis=1) - 1.0) > tol
    if bad.any():
        raise ValueError(f"weights do not sum to 1 on {weights.index[bad][:5].tolist()}")


def simulate(target_weights: pd.DataFrame, returns: pd.DataFrame,
             cost_bps=DEFAULT_COST_BPS) -> pd.DataFrame:
    """Run the accounting from the first rebalance date to the end of `returns`.

    target_weights: (rebalance dates x tickers) weights decided at each date's close.
    returns:        (dates x tickers) daily simple returns.
    Returns a daily frame with gross_return, turnover, cost, net_return, nav.
    """
    validate_weights(target_weights)
    missing = target_weights.index.difference(returns.index)
    if len(missing):
        raise ValueError(f"rebalance dates not in return calendar: {missing[:5].tolist()}")

    tickers = list(returns.columns)
    targets = target_weights.reindex(columns=tickers, fill_value=0.0)
    c = cost_bps / 10_000.0

    days = returns.loc[targets.index[0]:]
    R = days.to_numpy()
    is_rebal = days.index.isin(targets.index)
    target_rows = iter(targets.to_numpy())

    n = len(days)
    gross = np.zeros(n)
    turnover = np.zeros(n)
    cost = np.zeros(n)
    nav = np.zeros(n)

    w = np.zeros(len(tickers))      # start in cash
    v = 1.0
    for t in range(n):
        if t > 0:                   # earn day t's return on yesterday's closing weights
            gross[t] = w @ R[t]
            w = w * (1.0 + R[t]) / (1.0 + gross[t])
            v *= 1.0 + gross[t]
        if is_rebal[t]:             # trade to target at day t's close
            target = next(target_rows)
            turnover[t] = np.abs(target - w).sum()
            cost[t] = c * turnover[t]
            v *= 1.0 - cost[t]
            w = target
        nav[t] = v

    out = pd.DataFrame({
        "gross_return": gross,
        "turnover": turnover,
        "cost": cost,
        "net_return": (1.0 + gross) * (1.0 - cost) - 1.0,
        "nav": nav,
    }, index=days.index)
    out.index.name = "date"
    return out


if __name__ == "__main__":
    con = duckdb.connect(str(DB_PATH), read_only=True)
    rets = load_simple_returns(con)
    print(rets.describe().T)
