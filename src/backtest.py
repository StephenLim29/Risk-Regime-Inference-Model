"""Walk-forward backtest harness: Phase 2 benchmarks + Phase 3 HMM-ERC.

Run from anywhere (after importdata.py and buildb.py):
    python src/backtest.py

For each strategy and each walk-forward fold:
    1. strategy.fit(returns over the fold's expanding train window)
    2. at every month-end rebalance date t in [train_end, test_end):
           weights_t = strategy.weights(returns up to and including t)
These weights cover returns from train_end + 1 through test_end, the fold's
test year. The test_end rebalance belongs to the next fold, which can refit
on the year that just finished.

Outputs:
    DuckDB  target_weights    long-format weights per strategy / rebalance date
    DuckDB  backtest_daily    daily gross/net returns, turnover, cost, NAV (per cost level)
    DuckDB  backtest_metrics  summary metrics (per cost level)
    DuckDB  hmm_regimes       out-of-sample filtered regime probabilities (Phase 3)
    results/benchmarks.png, results/benchmarks_metrics.csv   (Phase 2 strategies only)
    results/phase3_hmm.png, results/phase3_regimes.png, results/phase3_metrics.csv
"""
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import metrics
from account_simulator import (create_rebalance_view, load_simple_returns,
                               save_target_weights, simulate)
from splitter import calendar, get_folds
from hmm_regime import make_features
from strategies import HMMRegimeERC, benchmark_strategies, hmm_strategies

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "regime.duckdb"
RESULTS_DIR = ROOT / "results"

FIRST_TEST_YEAR = 2011
COST_LEVELS_BPS = [5.0, 10.0]
PLOT_COST_BPS = 5.0


def rebalance_dates(con) -> pd.DatetimeIndex:
    dates = con.sql("SELECT date FROM rebalance ORDER BY date").df()["date"]
    return pd.DatetimeIndex(pd.to_datetime(dates))


def walk_forward_weights(strategy, returns, folds, rebal) -> pd.DataFrame:
    """Target weights for every rebalance date, fit fold by fold. Strictly causal."""
    rows = {}
    for fold in folds:
        train_start, train_end, test_end = (pd.Timestamp(fold[k])
                                            for k in ("train_start", "train_end", "test_end"))
        strategy.fit(returns.loc[train_start:train_end])

        for t in rebal[(rebal >= train_end) & (rebal < test_end)]:
            history = returns.loc[:t]
            assert history.index[-1] == t, f"history must end on the rebalance date {t}"
            w = strategy.weights(history)
            assert list(w.index) == list(returns.columns), f"{strategy.name}: bad weight index"
            rows[t] = w

    weights = pd.DataFrame(rows).T.sort_index()
    weights.index.name = "date"
    return weights


def regime_timeline(strategy, returns, folds) -> pd.DataFrame:
    """Daily filtered regime probabilities for each test year, from that fold's model.

    Uses the models cached during walk_forward_weights (no refit). Each day in
    (train_end, test_end] is scored by the model trained through train_end, and
    the forward filter only looks at data up to that day.
    """
    feats = make_features(returns)
    frames = []
    for fold in folds:
        train_end, test_end = pd.Timestamp(fold["train_end"]), pd.Timestamp(fold["test_end"])
        proba = strategy.models[train_end].filtered_proba(feats.loc[:test_end])
        frames.append(proba.loc[proba.index > train_end].assign(fold=fold["year"]))
    out = pd.concat(frames)
    out.index.name = "date"
    return out


def run(con):
    calendar(con)
    create_rebalance_view(con)
    returns = load_simple_returns(con)
    folds = get_folds(con, FIRST_TEST_YEAR)
    rebal = rebalance_dates(con)
    print(f"{len(folds)} folds: test years {folds[0]['year']}-{folds[-1]['year']}, "
          f"{returns.shape[1]} assets, {len(returns):,} days")

    daily_frames, metric_rows = [], []
    regimes = []
    for strategy in benchmark_strategies() + hmm_strategies():
        weights = walk_forward_weights(strategy, returns, folds, rebal)
        save_target_weights(con, strategy.name, weights)
        if isinstance(strategy, HMMRegimeERC):
            tl = regime_timeline(strategy, returns, folds)
            tl = tl.reset_index().melt(id_vars=["date", "fold"], var_name="state",
                                       value_name="prob")
            regimes.append(tl.assign(strategy=strategy.name, n_states=strategy.n_states))
        for cost_bps in COST_LEVELS_BPS:
            daily = simulate(weights, returns, cost_bps)
            daily_frames.append(daily.assign(strategy=strategy.name, cost_bps=cost_bps))
            metric_rows.append({"strategy": strategy.name, "cost_bps": cost_bps,
                                "start": daily.index[0].date(), "end": daily.index[-1].date(),
                                **metrics.summarize(daily)})

    daily_all = pd.concat(daily_frames).reset_index()
    table = pd.DataFrame(metric_rows)
    con.register("daily_all", daily_all)
    con.register("metric_tbl", table)
    con.execute("CREATE OR REPLACE TABLE backtest_daily AS SELECT * FROM daily_all")
    con.execute("CREATE OR REPLACE TABLE backtest_metrics AS SELECT * FROM metric_tbl")
    con.unregister("daily_all")
    con.unregister("metric_tbl")
    regime_all = pd.concat(regimes, ignore_index=True)
    con.register("regime_all", regime_all)
    con.execute("CREATE OR REPLACE TABLE hmm_regimes AS SELECT * FROM regime_all")
    con.unregister("regime_all")
    return daily_all, table, regime_all


# Categorical slots 1-5 (blue, orange, aqua, yellow, magenta) from the dataviz reference
# palette, in fixed order. Colour follows the strategy across every chart.
COLORS = {"60_40": "#2a78d6", "risk_parity": "#eb6834", "equal_weight": "#1baf7a",
          "hmm_erc_k3": "#eda100", "hmm_erc_k2": "#e87ba4"}
LABELS = {"60_40": "60/40 SPY/TLT", "risk_parity": "Risk parity (ERC, 252d cov)",
          "equal_weight": "Equal weight", "hmm_erc_k3": "HMM-ERC, 3 regimes",
          "hmm_erc_k2": "HMM-ERC, 2 regimes"}
BENCHMARKS = ["60_40", "risk_parity", "equal_weight"]
PHASE3 = ["hmm_erc_k3", "hmm_erc_k2", "risk_parity", "60_40", "equal_weight"]
# Sequential blue ramp (steps 250 / 450 / 650): regimes are ordered calm -> stress.
REGIME_COLORS = {2: ["#86b6ef", "#104281"], 3: ["#86b6ef", "#2a78d6", "#104281"]}
REGIME_NAMES = {2: ["Calm", "Stress"], 3: ["Calm", "Middle", "Stress"]}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def plot(daily_all, table, path, order=BENCHMARKS, title="Phase 2 benchmarks"):
    d = daily_all[(daily_all["cost_bps"] == PLOT_COST_BPS) & daily_all["strategy"].isin(order)]

    fig, (ax_nav, ax_dd) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True,
                                        gridspec_kw={"height_ratios": [3, 1.6]},
                                        facecolor=SURFACE)
    for ax in (ax_nav, ax_dd):
        style(ax)

    ends = {}
    for name in order:
        s = d[d["strategy"] == name].set_index("date")
        row = table[(table["strategy"] == name) & (table["cost_bps"] == PLOT_COST_BPS)].iloc[0]
        label = f"{LABELS[name]}  (Sharpe {row['sharpe']:.2f}, MaxDD {row['max_drawdown']:.0%})"
        ax_nav.plot(s.index, s["nav"], color=COLORS[name], linewidth=1.6, label=label)
        ax_dd.plot(s.index, metrics.drawdown(s["nav"]) * 100, color=COLORS[name], linewidth=1.3)
        ends[name] = (s.index[-1], s["nav"].iloc[-1])

    # End-of-line value labels, nudged apart when they would collide (log space).
    placed = []
    for name, (x, y) in sorted(ends.items(), key=lambda kv: kv[1][1]):
        ly = y
        if placed and np.log(ly) - np.log(placed[-1]) < 0.05:
            ly = placed[-1] * np.exp(0.05)
        placed.append(ly)
        ax_nav.annotate(f"{y:.2f}", (x, ly), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)

    ax_nav.set_yscale("log")
    nav_max = d["nav"].max()
    ticks = [t for t in [0.75, 1, 1.5, 2, 3, 4, 6, 8] if t <= nav_max * 1.1]
    ax_nav.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax_nav.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_nav.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_nav.set_ylabel("Growth of $1 (log scale)", color=INK_2, fontsize=9)
    ax_dd.set_ylabel("Drawdown (%)", color=INK_2, fontsize=9)
    ax_nav.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    ax_nav.set_title(f"{title}: monthly rebalance, {PLOT_COST_BPS:.0f} bps costs, "
                     f"walk-forward from {d['date'].min():%Y-%m-%d}",
                     loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_regimes(regime_all, returns, path, strategy="hmm_erc_k3"):
    """Stacked out-of-sample filtered regime probabilities, with SPY drawdown for context."""
    r = regime_all[regime_all["strategy"] == strategy]
    k = int(r["n_states"].iloc[0])
    p = r.pivot(index="date", columns="state", values="prob").sort_index()
    p.index = pd.to_datetime(p.index)

    spy_dd = metrics.drawdown((1 + returns["SPY"].loc[p.index[0]:]).cumprod()) * 100
    fig, (ax_dd, ax_p) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                      gridspec_kw={"height_ratios": [1.2, 2]},
                                      facecolor=SURFACE)
    for ax in (ax_dd, ax_p):
        style(ax)
    ax_dd.plot(spy_dd.index, spy_dd, color=INK_2, linewidth=1.0)
    ax_dd.set_ylabel("SPY drawdown (%)", color=INK_2, fontsize=9)

    ax_p.stackplot(p.index, *[p[f"p{i}"] for i in range(k)], colors=REGIME_COLORS[k],
                   labels=REGIME_NAMES[k], linewidth=0)
    ax_p.set_ylim(0, 1)
    ax_p.set_ylabel("Filtered P(regime)", color=INK_2, fontsize=9)
    ax_p.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left",
                ncol=k, bbox_to_anchor=(0, 1.0))
    ax_dd.set_title(f"{LABELS[strategy]}: out-of-sample filtered regime probabilities "
                    f"(refit annually, states ordered by volatility)",
                    loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def format_table(table):
    fmt = table.copy()
    for col in ["cagr", "ann_vol", "max_drawdown", "total_cost"]:
        fmt[col] = fmt[col].map("{:.2%}".format)
    for col in ["sharpe", "calmar", "annual_turnover"]:
        fmt[col] = fmt[col].map("{:.2f}".format)
    return fmt.to_string(index=False)


if __name__ == "__main__":
    con = duckdb.connect(str(DB_PATH))
    daily_all, table, regime_all = run(con)
    returns = load_simple_returns(con)
    con.close()

    RESULTS_DIR.mkdir(exist_ok=True)
    bench = table[table["strategy"].isin(BENCHMARKS)]
    bench.to_csv(RESULTS_DIR / "benchmarks_metrics.csv", index=False)
    table.to_csv(RESULTS_DIR / "phase3_metrics.csv", index=False)
    plot(daily_all, bench, RESULTS_DIR / "benchmarks.png")
    plot(daily_all, table, RESULTS_DIR / "phase3_hmm.png", order=PHASE3,
         title="Phase 3: HMM-ERC vs benchmarks")
    plot_regimes(regime_all, returns, RESULTS_DIR / "phase3_regimes.png")

    print(format_table(table))
    print(f"saved plots and metrics to {RESULTS_DIR}")
