"""Diagnostics: why do the Phase 4 TS-TCC embeddings underperform Phase 3?

Read-only with respect to the pipeline: imports the existing strategies, harness
and models unchanged and never writes to DuckDB.

Models compared throughout:
    P3      hmm_erc_k2            Phase 3 HMM-ERC, K=2, raw 10-dim features
    TC      tstcc_erc_k2          TS-TCC K=2, encoder retrained each fold
    TC-FZ   tstcc_erc_k2_frozen   TS-TCC K=2, encoder frozen after fold 1

Model cache
-----------
The backtest does not persist fitted HMMs or embeddings. On first use this
script runs those three strategies once through the unchanged walk-forward
harness (same classes, seeds and config as src/backtest.py) and saves to
data/model_cache/diagnostics_cache.pkl:
    - every fold's fitted RegimeHMM, per model
    - every fold's encoder (state dict as numpy, scaler stats, config, loss history)
    - every fold's embeddings over all dates up to that fold's test end
    - the walk-forward target weights
It then checks the rebuilt weights and filtered posteriors against the
backtest's saved DuckDB tables (target_weights, hmm_regimes). Later runs only
load the cache and never retrain.

Part A (confirmatory) and Part B (fix experiments: Dirichlet prior on A, hybrid
observations; see src/variants.py) follow the original seven diagnostics. Part B
variants are fit once (HMM refits only, frozen fold-1 encoder) and cached at
data/model_cache/variants_cache.pkl.

Usage:
    python src/diagnostics.py                 # build caches if missing, then all diagnostics
    python src/diagnostics.py --build-cache   # only build the cache

Outputs: reports/diagnostics/ (CSV per table, PNG figures, summary.md) and
results/diagnostics.html (every table and figure on one self-contained page).
"""
import pickle
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "regime.duckdb"
CACHE_PATH = ROOT / "data" / "model_cache" / "diagnostics_cache.pkl"
OUT_DIR = ROOT / "reports" / "diagnostics"
RESULTS_DIR = ROOT / "results"
FIRST_TEST_YEAR = 2011

MODELS = {"P3": "hmm_erc_k2", "TC": "tstcc_erc_k2", "TC-FZ": "tstcc_erc_k2_frozen"}
TSTCC_MODELS = ["TC", "TC-FZ"]


# ------------------------------------------------------------------------ data

def load_inputs():
    """Returns, folds, rebalance dates and the backtest's saved tables (read-only)."""
    from account_simulator import load_simple_returns
    from splitter import get_folds

    con = duckdb.connect(str(DB_PATH), read_only=True)
    returns = load_simple_returns(con)
    folds = get_folds(con, FIRST_TEST_YEAR)
    rebal = pd.DatetimeIndex(pd.to_datetime(
        con.sql("SELECT date FROM rebalance ORDER BY date").df()["date"]))
    daily = con.sql("SELECT * FROM backtest_daily").df()
    daily["date"] = pd.to_datetime(daily["date"])
    regimes = con.sql("SELECT * FROM hmm_regimes").df()
    regimes["date"] = pd.to_datetime(regimes["date"])
    saved_weights = con.sql("SELECT * FROM target_weights").df()
    saved_weights["date"] = pd.to_datetime(saved_weights["date"])
    con.close()
    for f in folds:
        for k in ("train_start", "train_end", "test_start", "test_end"):
            f[k] = pd.Timestamp(f[k])
    return returns, folds, rebal, daily, regimes, saved_weights


# ----------------------------------------------------------------------- cache

def build_cache(returns, folds, rebal):
    """One normal walk-forward run of the three models; persist HMMs, encoders, embeddings."""
    from backtest import walk_forward_weights
    from strategies import HMMRegimeERC, TSTCCRegimeERC

    encoder_cache = {}
    strategies = {
        "P3": HMMRegimeERC(n_states=2),
        "TC": TSTCCRegimeERC(2, encoder_cache=encoder_cache),
        "TC-FZ": TSTCCRegimeERC(2, retrain="freeze_after_first", encoder_cache=encoder_cache),
    }
    cache = {"weights": {}, "hmms": {}, "encoders": {}, "embeddings": {}}
    for label, strat in strategies.items():
        assert strat.name == MODELS[label]
        t0 = time.perf_counter()
        cache["weights"][label] = walk_forward_weights(strat, returns, folds, rebal)
        cache["hmms"][label] = dict(strat.models)
        print(f"  {label} ({strat.name}): {time.perf_counter() - t0:.0f}s")

    for label in TSTCC_MODELS:
        strat = strategies[label]
        cache["encoders"][label], cache["embeddings"][label] = {}, {}
        for f in folds:
            enc = strat.encoders[f["train_end"]]
            cache["encoders"][label][f["train_end"]] = {
                "state_dict": {k: v.detach().numpy().copy()
                               for k, v in enc.model.state_dict().items()},
                "mean": enc.mean_, "std": enc.std_, "columns": enc.columns,
                "cfg": asdict(enc.cfg), "seed": enc.seed, "history": enc.history_,
                "trained_through": enc.train_embedding_.index[-1],
            }
            cache["embeddings"][label][f["train_end"]] = enc.transform(
                returns.loc[:f["test_end"]])
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "wb") as fh:
        pickle.dump(cache, fh)
    return cache


def load_cache(returns, folds, rebal):
    if CACHE_PATH.exists():
        with open(CACHE_PATH, "rb") as fh:
            return pickle.load(fh)
    print(f"no model cache at {CACHE_PATH}; running the three models once (~20 min)")
    return build_cache(returns, folds, rebal)


def observations(label, cache, returns, fold, through):
    """The HMM's input series for `label` in `fold`, over all dates <= `through`.

    P3: raw features from make_features (same call HMMRegimeERC makes).
    TC / TC-FZ: the cached embeddings from that fold's encoder.
    """
    from hmm_regime import make_features
    if label == "P3":
        return make_features(returns.loc[fold["train_start"]:through])
    return cache["embeddings"][label][fold["train_end"]].loc[:through]


@dataclass
class View:
    """What the diagnostics need from any model: its per-fold HMMs and its HMM inputs."""
    label: str
    name: str
    hmms: dict            # train_end -> fitted RegimeHMM (states ordered calm -> stress)
    observe: object       # (fold, through) -> observation DataFrame over dates <= through


def existing_views(cache, returns):
    return {label: View(label, name, cache["hmms"][label],
                        lambda f, t, label=label: observations(label, cache, returns, f, t))
            for label, name in MODELS.items()}


def oos_posteriors(view, folds):
    """Out-of-sample filtered gamma for every test day, from that fold's HMM (as the backtest)."""
    frames = []
    for f in folds:
        g = view.hmms[f["train_end"]].filtered_proba(view.observe(f, f["test_end"]))
        frames.append(g.loc[g.index > f["train_end"]].assign(fold=f["year"]))
    return pd.concat(frames)


def oos_labels(view, folds):
    """Daily label = argmax of the filtered gamma (the posterior the strategy uses)."""
    g = oos_posteriors(view, folds)
    return pd.Series(g[["p0", "p1"]].to_numpy().argmax(axis=1), index=g.index)


# ---------------------------------------------------------------- stats helpers

def nw_lag(T):
    """Newey-West (1994) automatic bandwidth rule floor(4 (T/100)^(2/9))."""
    return int(np.floor(4 * (T / 100) ** (2 / 9)))


def hac_cov(X, L):
    """Bartlett-kernel (Newey-West) long-run covariance of the rows of X (T, p)."""
    X = np.asarray(X, float)
    X = X - X.mean(axis=0)
    T = len(X)
    S = X.T @ X / T
    for lag in range(1, L + 1):
        G = X[lag:].T @ X[:-lag] / T
        S += (1 - lag / (L + 1)) * (G + G.T)
    return S


def nw_mean_test(d):
    from scipy.stats import norm
    T, L = len(d), nw_lag(len(d))
    se = np.sqrt(hac_cov(d[:, None], L)[0, 0] / T)
    t = d.mean() / se
    return {"nw_lag": L, "nw_t": t, "nw_p": 2 * norm.sf(abs(t))}


def lw_sharpe_test(r1, r2):
    """Ledoit & Wolf (2008) HAC test of SR1 - SR2 (their Section 3.1, delta method).

    u = (E r1, E r2, E r1^2, E r2^2), SR_i = mu_i / sqrt(gamma_i - mu_i^2).
    Psi is the Bartlett-kernel HAC covariance of (r1, r2, r1^2, r2^2), with the
    Newey-West bandwidth; no prewhitening, and not the paper's studentized
    bootstrap. Sharpe ratios are daily here; annualize by sqrt(252).
    """
    from scipy.stats import norm
    T, L = len(r1), nw_lag(len(r1))
    Y = np.column_stack([r1, r2, r1 ** 2, r2 ** 2])
    a, b, c, d = Y.mean(axis=0)
    s1, s2 = c - a * a, d - b * b
    grad = np.array([c / s1 ** 1.5, -d / s2 ** 1.5, -a / (2 * s1 ** 1.5), b / (2 * s2 ** 1.5)])
    se = np.sqrt(grad @ hac_cov(Y, L) @ grad / T)
    diff = a / np.sqrt(s1) - b / np.sqrt(s2)
    return {"lw_sr_diff_ann": diff * np.sqrt(252), "lw_se_ann": se * np.sqrt(252),
            "lw_t": diff / se, "lw_p": 2 * norm.sf(abs(diff / se))}


def acf(x, lags):
    x = np.asarray(x, float) - np.mean(x)
    den = (x * x).sum()
    return {lag: (x[lag:] * x[:-lag]).sum() / den for lag in lags}


def ess(n, rho1):
    return n * (1 - rho1) / (1 + rho1)


def viterbi(log_b, startprob, transmat):
    T, K = log_b.shape
    with np.errstate(divide="ignore"):            # zero probabilities -> -inf, as intended
        logA, log_pi = np.log(transmat), np.log(startprob)
    delta = log_pi + log_b[0]
    back = np.zeros((T, K), dtype=int)
    for t in range(1, T):
        scores = delta[:, None] + logA
        back[t] = scores.argmax(axis=0)
        delta = scores.max(axis=0) + log_b[t]
    path = np.empty(T, dtype=int)
    path[-1] = delta.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def eff_rank(eig):
    p = np.clip(eig, 0, None)
    p = p[p > 0] / p.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


# ------------------------------------------------------------ 0. provenance

def check_cache(cache, views, saved_weights, regimes, folds):
    rows = []
    for label, name in MODELS.items():
        w_saved = saved_weights[saved_weights["strategy"] == name].pivot(
            index="date", columns="ticker", values="weight")
        w_cache = cache["weights"][label]
        w_cache.index = pd.to_datetime(w_cache.index)
        w_diff = (w_cache[w_saved.columns] - w_saved.loc[w_cache.index]).abs().to_numpy().max()
        g_saved = regimes[regimes["strategy"] == name].pivot(index="date", columns="state",
                                                            values="prob")
        g_cache = oos_posteriors(views[label], folds)[["p0", "p1"]]
        g_diff = (g_cache - g_saved.loc[g_cache.index, ["p0", "p1"]]).abs().to_numpy().max()
        rows.append({"model": label, "strategy": name, "rebalances": len(w_cache),
                     "max_abs_weight_diff": w_diff, "oos_days": len(g_cache),
                     "max_abs_gamma_diff": g_diff})
    return pd.DataFrame(rows)


# ------------------------------------------------------- 1. is the gap real?

def sharpe_gap(daily):
    pairs = [("P3", "TC"), ("P3", "TC-FZ"), ("P3", "RP")]
    names = {**MODELS, "RP": "risk_parity"}
    rows = []
    for cost in sorted(daily["cost_bps"].unique()):
        d = daily[daily["cost_bps"] == cost].pivot(index="date", columns="strategy",
                                                   values="net_return")
        for a, b in pairs:
            x = d[[names[a], names[b]]].dropna()
            r1, r2 = x[names[a]].to_numpy(), x[names[b]].to_numpy()
            diff = r1 - r2
            sr = lambda r: r.mean() / r.std(ddof=1) * np.sqrt(252)
            rows.append({"comparison": f"{a} - {b}", "cost_bps": cost, "n_days": len(diff),
                         "mean_diff_bp_day": diff.mean() * 1e4,
                         "mean_diff_ann": diff.mean() * 252,
                         **nw_mean_test(diff),
                         "sr_a": sr(r1), "sr_b": sr(r2),
                         **lw_sharpe_test(r1, r2)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------- 2. drawdowns

def drawdowns(daily, cost=5.0):
    names = {**MODELS, "RP": "risk_parity"}
    rows = []
    for label, name in names.items():
        nav = daily[(daily["strategy"] == name) & (daily["cost_bps"] == cost)].set_index(
            "date")["nav"].sort_index()
        dd = nav / nav.cummax() - 1
        trough = dd.idxmin()
        peak = nav.loc[:trough].idxmax()
        rec = nav.loc[trough:][nav.loc[trough:] >= nav.loc[peak]]
        recovery = rec.index[0] if len(rec) else pd.NaT
        pos = {d: i for i, d in enumerate(nav.index)}
        rows.append({"model": label, "max_dd": dd.min(), "peak": peak.date(),
                     "trough": trough.date(),
                     "recovery": recovery.date() if pd.notna(recovery) else "not recovered",
                     "peak_to_trough_days": pos[trough] - pos[peak],
                     "trough_to_recovery_days": (pos[recovery] - pos[trough])
                     if pd.notna(recovery) else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------- 3. transitions

def transitions(cache, folds):
    rows = []
    for f in folds:
        for label in MODELS:
            A = cache["hmms"][label][f["train_end"]].transmat_
            for k, regime in enumerate(["calm", "stress"]):
                rows.append({"fold": f["year"], "model": label, "regime": regime,
                             "A_ii": A[k, k], "exp_duration_days": 1 / (1 - A[k, k])})
    return pd.DataFrame(rows)


# ---------------------------------------------------- 4. autocorrelation

def autocorrelation(cache, returns, folds, lags=(1, 5, 21)):
    """ACF of each HMM input on each fold's training window, and within-regime ACF."""
    uncond, within = [], []
    for f in folds:
        for label in MODELS:
            obs = observations(label, cache, returns, f, f["train_end"])
            hmm = cache["hmms"][label][f["train_end"]]
            n = len(obs)
            for col in obs.columns:
                r = acf(obs[col].to_numpy(), lags)
                uncond.append({"fold": f["year"], "model": label, "obs": col, "n": n,
                               **{f"acf{lag}": r[lag] for lag in lags},
                               "ess": ess(n, r[1]), "ess_frac": ess(n, r[1]) / n})

            Z = hmm._standardize(obs)
            path = viterbi(hmm.log_emission(obs), hmm.startprob_, hmm.transmat_)
            for k, regime in enumerate(["calm", "stress"]):
                mask = path == k
                n_k = int(mask.sum())
                if n_k < 2:
                    continue
                E = Z - hmm.means_[k]
                den = (E[mask] ** 2).mean(axis=0)
                rho = {}
                for lag in (1, 5):
                    both = mask[lag:] & mask[:-lag]
                    rho[lag] = ((E[lag:][both] * E[:-lag][both]).mean(axis=0) / den
                                if both.any() else np.full(E.shape[1], np.nan))
                for j, col in enumerate(obs.columns):
                    within.append({"fold": f["year"], "model": label, "regime": regime,
                                   "obs": col, "n_k": n_k,
                                   "acf1": rho[1][j], "acf5": rho[5][j],
                                   "ess_k": ess(n_k, rho[1][j]),
                                   "ess_frac": ess(n_k, rho[1][j]) / n_k})
    return pd.DataFrame(uncond), pd.DataFrame(within)


# ---------------------------------------------------- 5. embedding health

def embedding_health(cache, folds):
    rows = []
    for f in folds:
        for label in TSTCC_MODELS:
            emb = cache["embeddings"][label][f["train_end"]]
            train = emb.loc[:f["train_end"]].to_numpy()
            test = emb.loc[emb.index > f["train_end"]].to_numpy()
            eig = np.sort(np.linalg.eigvalsh(np.cov(train.T)))[::-1]
            eig_test = np.sort(np.linalg.eigvalsh(np.cov(test.T)))[::-1]
            rows.append({"fold": f["year"], "model": label, "n_train": len(train),
                         **{f"eig{i + 1}": v for i, v in enumerate(eig)},
                         "eff_rank_train": eff_rank(eig),
                         "eig1_share": eig[0] / eig.sum(),
                         "eff_rank_test": eff_rank(eig_test)})
    return pd.DataFrame(rows)


# --------------------------------------------------------- 6. switch lag

EPISODES = [("2020", "2020-01-01", "2020-04-30", 2020), ("2022", "2022-01-01", "2022-06-30", 2022)]
RV_PCTL = 0.90


def switch_lag(views, returns, folds):
    """Per model and episode: SPY rv30, Mahalanobis distance to each regime, filtered gamma.

    Stress = regime 1 (higher average return variance; canonical order).
    gamma_cross: first day in the episode with gamma_stress > 0.5 whose previous
        trading day (possibly before the episode) had gamma_stress <= 0.5.
    rv_onset: first day in the episode with SPY rv30 above the 90th percentile of
        SPY rv30 over that fold's training window.
    rv_peak: day of maximum SPY rv30 in the episode.
    Lags are in trading days (positive = gamma crosses after the rv event).
    """
    from hmm_regime import make_features
    by_year = {f["year"]: f for f in folds}
    spy_rv = np.exp(make_features(returns)["SPY_logrv"])
    pos = {d: i for i, d in enumerate(spy_rv.index)}
    series, rows = {}, []
    for ep, start, end, year in EPISODES:
        f = by_year[year]
        thresh = spy_rv.loc[:f["train_end"]].quantile(RV_PCTL)
        rv = spy_rv.loc[start:end]
        onset = rv.index[rv > thresh][0] if (rv > thresh).any() else pd.NaT
        peak = rv.idxmax()
        for label, view in views.items():
            hmm = view.hmms[f["train_end"]]
            obs = view.observe(f, f["test_end"])
            gamma = hmm.filtered_proba(obs)["p1"]
            Z = hmm._standardize(obs)
            maha = pd.DataFrame({
                regime: np.sqrt(np.einsum("ti,ij,tj->t", Z - hmm.means_[k],
                                          np.linalg.inv(hmm.covars_[k]), Z - hmm.means_[k]))
                for k, regime in enumerate(["calm", "stress"])}, index=obs.index)
            prev = gamma.shift(1)
            g_ep = gamma.loc[start:end]
            ups = g_ep.index[(g_ep > 0.5) & (prev.loc[g_ep.index] <= 0.5)]
            cross = ups[0] if len(ups) else pd.NaT
            lag = lambda a, b: pos[a] - pos[b] if pd.notna(a) and pd.notna(b) else np.nan
            rows.append({"episode": ep, "model": label, "fold": year,
                         "gamma_stress_at_start": g_ep.iloc[0],
                         "gamma_cross": cross.date() if pd.notna(cross) else "none",
                         "rv_threshold": thresh,
                         "rv_onset": onset.date() if pd.notna(onset) else "none",
                         "rv_peak": peak.date(), "rv_peak_value": rv.max(),
                         "lag_vs_onset_days": lag(cross, onset),
                         "lag_vs_peak_days": lag(cross, peak),
                         "stress_days_in_episode": int((g_ep > 0.5).sum()),
                         "episode_days": len(g_ep)})
            series[(ep, label)] = {"rv": rv, "maha": maha.loc[start:end], "gamma": g_ep,
                                   "cross": cross, "onset": onset, "thresh": thresh}
    return pd.DataFrame(rows), series


def plot_switch_lag(series, view, path):
    label = view.label
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from backtest import INK, INK_2, SURFACE, style

    calm_c, stress_c = "#86b6ef", "#104281"
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex="col", facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [1, 1.3, 1]}, layout="constrained")
    for j, (ep, *_rest) in enumerate(EPISODES):
        s = series[(ep, label)]
        ax_rv, ax_m, ax_g = axes[:, j]
        for ax in (ax_rv, ax_m, ax_g):
            style(ax)
            if pd.notna(s["onset"]):
                ax.axvline(s["onset"], color=INK_2, linestyle=":", linewidth=1)
            if pd.notna(s["cross"]):
                ax.axvline(s["cross"], color=stress_c, linestyle="--", linewidth=1)
        ax_rv.plot(s["rv"].index, s["rv"] * 100, color=INK, linewidth=1.5, label="SPY rv30")
        ax_rv.axhline(s["thresh"] * 100, color=INK_2, linewidth=0.8, linestyle="-.",
                      label=f"train p{int(RV_PCTL * 100)} ({s['thresh']:.0%})")
        ax_m.plot(s["maha"].index, s["maha"]["calm"], color=calm_c, linewidth=1.8,
                  label="to calm mean")
        ax_m.plot(s["maha"].index, s["maha"]["stress"], color=stress_c, linewidth=1.8,
                  label="to stress mean")
        ax_m.set_yscale("log")
        ax_m.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax_m.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}" if f"{v:g}".lstrip("0.")[:1] in "235" else ""))
        ax_g.plot(s["gamma"].index, s["gamma"], color=stress_c, linewidth=1.8,
                  label="filtered P(stress)")
        ax_g.axhline(0.5, color=INK_2, linewidth=0.8, linestyle="--")
        ax_g.set_ylim(-0.03, 1.03)
        ax_rv.set_title(f"{ep}", loc="left", color=INK, fontsize=10)
        if j == 0:
            ax_rv.set_ylabel("(a) SPY rv30 (%)", color=INK_2, fontsize=9)
            ax_m.set_ylabel("(b) Mahalanobis distance", color=INK_2, fontsize=9)
            ax_g.set_ylabel("(c) gamma_t (stress)", color=INK_2, fontsize=9)
        for ax in (ax_rv, ax_m, ax_g):
            ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right",
                      bbox_to_anchor=(1, 1), ncol=2, borderaxespad=0.2)
        ax_g.tick_params(axis="x", labelrotation=30)
    title = view.label if view.name == view.label else f"{view.label} ({view.name})"
    fig.suptitle(f"Switch-lag decomposition: {title}.  "
                 f"Dotted: rv30 onset.  Dashed: gamma_stress crosses 0.5.",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ------------------------------------------------------- 7. agreement

def agreement(views, folds):
    """Daily OOS labels = argmax of filtered gamma (the posterior the strategy uses)."""
    lab = pd.DataFrame({m: oos_labels(views[m], folds) for m in MODELS})
    lab["year"] = lab.index.year

    agree_rows = []
    for other in TSTCC_MODELS:
        for year, g in list(lab.groupby("year")) + [("all", lab)]:
            canon = (g["P3"] == g[other]).mean()
            if year == "all":
                matched_hits = sum(max((h["P3"] == h[other]).sum(), (h["P3"] != h[other]).sum())
                                   for _, h in lab.groupby("year"))
                matched, perm = matched_hits / len(lab), "per fold"
            else:
                swap = (g["P3"] != g[other]).mean()
                matched, perm = max(canon, swap), ("identity" if canon >= swap else "swap")
            agree_rows.append({"pair": f"P3 vs {other}", "year": year, "days": len(g),
                               "agree_canonical": canon, "agree_matched": matched,
                               "matching": perm})

    switch_rows = []
    for year, g in lab.groupby("year"):
        row = {"year": year, "days": len(g)}
        for m in MODELS:
            row[f"switches_{m}"] = int((g[m].diff().fillna(0) != 0).sum())
            row[f"stress_frac_{m}"] = g[m].mean()
        switch_rows.append(row)
    sw = pd.DataFrame(switch_rows)
    mean = {"year": "mean", "days": sw["days"].mean(),
            **{c: sw[c].mean() for c in sw.columns if c.startswith(("switches", "stress"))}}
    return pd.DataFrame(agree_rows), pd.concat([sw, pd.DataFrame([mean])], ignore_index=True)


# =========================================================== PART A: confirmatory

COSTS = (5.0, 10.0)
NAMES = {**MODELS, "RP": "risk_parity"}


def halfyear_diff(daily):
    """A1. Annualized mean daily net-return difference, per calendar half-year 2011-2026."""
    cols = {}
    for cost in COSTS:
        d = daily[daily["cost_bps"] == cost].pivot(index="date", columns="strategy",
                                                   values="net_return")
        d = d[d.index.year >= 2011]
        for other in TSTCC_MODELS:
            cols[f"P3-{other} {cost:g}bp"] = d[NAMES["P3"]] - d[NAMES[other]]
    diff = pd.DataFrame(cols).dropna()
    key = diff.index.year.astype(str) + np.where(diff.index.month <= 6, "H1", "H2")
    out = (diff.groupby(key).mean() * 252)
    out.insert(0, "days", diff.groupby(key).size())
    return out.rename_axis("period").reset_index()


def plot_halfyear(hy, path, cost=5.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from backtest import COLORS, GRID, INK, INK_2, SURFACE, style

    green = COLORS["tstcc_erc_k2"]
    x = np.arange(len(hy))
    w = 0.38
    fig, ax = plt.subplots(figsize=(12, 4.8), facecolor=SURFACE, layout="constrained")
    style(ax)
    ax.bar(x - w / 2 - 0.01, hy[f"P3-TC {cost:g}bp"] * 100, w, color=green,
           label="P3 − TC (encoder retrained each fold)")
    ax.bar(x + w / 2 + 0.01, hy[f"P3-TC-FZ {cost:g}bp"] * 100, w, facecolor=SURFACE,
           edgecolor=green, hatch="////", linewidth=1.0,
           label="P3 − TC-FZ (encoder frozen after fold 1)")
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(x, hy["period"], rotation=60, fontsize=8)
    ax.set_xlim(-0.6, len(hy) - 0.4)
    ax.set_ylabel("Annualized return difference (%)", color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left",
              bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title(f"A1. P3 minus TS-TCC net return by half-year ({cost:g} bps), annualized",
                 loc="left", color=INK, fontsize=11, pad=26)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def held_weights(targets, returns):
    """Start-of-day weights actually held: target set at a rebalance close, then drifting
    with returns until the next rebalance (account_simulator's convention)."""
    targets = targets[returns.columns]
    days = returns.index[returns.index > targets.index[0]]
    R = returns.loc[days].to_numpy()
    tset = {d: v for d, v in zip(targets.index, targets.to_numpy())}
    w = tset[targets.index[0]].copy()
    out = np.empty_like(R)
    for i, d in enumerate(days):
        out[i] = w
        g = w * (1 + R[i])
        w = g / g.sum()
        if d in tset:
            w = tset[d].copy()
    return pd.DataFrame(out, index=days, columns=returns.columns)


def allocations_2022(saved_weights, returns):
    """A2. Average start-of-day held weight of each asset over 2022 trading days."""
    rows = []
    for label, name in NAMES.items():
        tw = saved_weights[saved_weights["strategy"] == name].pivot(
            index="date", columns="ticker", values="weight")
        hw = held_weights(tw, returns)
        rows.append({"model": label, **hw.loc["2022"].mean().to_dict()})
    return pd.DataFrame(rows)


def spy_tlt_corr_2022(cache, returns, folds):
    """A2. SPY-TLT correlation implied by each regime's return covariance (2022 fold) vs realized."""
    f = {x["year"]: x for x in folds}[2022]
    cols = list(returns.columns)
    i, j = cols.index("SPY"), cols.index("TLT")
    realized = np.log1p(returns.loc["2022"])[["SPY", "TLT"]].corr().iloc[0, 1]
    rows = []
    for label in MODELS:
        S = cache["hmms"][label][f["train_end"]].return_covariances()
        corr = [S[k, i, j] / np.sqrt(S[k, i, i] * S[k, j, j]) for k in range(len(S))]
        rows.append({"model": label, "fold": 2022, "calm_implied": corr[0],
                     "stress_implied": corr[1], "realized_2022": realized})
    return pd.DataFrame(rows)


def exit_lag(views, returns, folds):
    """A3. rv_exit: first day after the episode's rv30 peak with SPY rv30 below the fold's
    training p90 (searched through the end of the fold's test year).
    gamma_exit: first day on or after rv_exit with gamma_stress < 0.5 (same test year).
    below_since: if gamma_stress is already < 0.5 on rv_exit, the first day of that
    sub-0.5 spell. Lag = trading days from rv_exit to gamma_exit."""
    from hmm_regime import make_features
    by_year = {f["year"]: f for f in folds}
    spy_rv = np.exp(make_features(returns)["SPY_logrv"])
    pos = {d: i for i, d in enumerate(spy_rv.index)}
    rows = []
    for ep, start, end, year in EPISODES:
        f = by_year[year]
        thresh = spy_rv.loc[:f["train_end"]].quantile(RV_PCTL)
        peak = spy_rv.loc[start:end].idxmax()
        after = spy_rv.loc[peak:f["test_end"]]
        below = after.index[after < thresh]
        rv_exit = below[0] if len(below) else pd.NaT
        for label, view in views.items():
            gamma = view.hmms[f["train_end"]].filtered_proba(view.observe(f, f["test_end"]))["p1"]
            gamma = gamma.loc[gamma.index > f["train_end"]]
            g_exit, g_at, since = pd.NaT, np.nan, pd.NaT
            if pd.notna(rv_exit):
                g_at = gamma.loc[rv_exit]
                gx = gamma.loc[rv_exit:].index[gamma.loc[rv_exit:] < 0.5]
                g_exit = gx[0] if len(gx) else pd.NaT
                if g_at < 0.5:
                    hist = gamma.loc[:rv_exit]
                    above = hist.index[hist >= 0.5]
                    since = (hist.index[hist.index.get_loc(above[-1]) + 1] if len(above)
                             else hist.index[0])
            fmt = lambda d: d.date() if pd.notna(d) else "none"
            rows.append({"episode": ep, "model": label, "fold": year, "rv_threshold": thresh,
                         "rv_peak": peak.date(), "rv_exit": fmt(rv_exit),
                         "gamma_at_rv_exit": g_at, "gamma_exit": fmt(g_exit),
                         "lag_days": (pos[g_exit] - pos[rv_exit])
                         if pd.notna(g_exit) and pd.notna(rv_exit) else np.nan,
                         "below_0.5_since": fmt(since)})
    return pd.DataFrame(rows)


# ============================================================ PART B: fix experiments

VARIANTS_PATH = ROOT / "data" / "model_cache" / "variants_cache.pkl"
VARIANT_DEFS = pd.DataFrame([
    ("P3-D21", "raw 10-dim features", "MAP, kappa=200, d_target=21", "emission return block"),
    ("P3-D63", "raw 10-dim features", "MAP, kappa=200, d_target=63", "emission return block"),
    ("P3-D126", "raw 10-dim features", "MAP, kappa=200, d_target=126", "emission return block"),
    ("FZ-D21", "4-D frozen embedding", "MAP, kappa=200, d_target=21", "posterior-weighted returns"),
    ("FZ-D63", "4-D frozen embedding", "MAP, kappa=200, d_target=63", "posterior-weighted returns"),
    ("FZ-D126", "4-D frozen embedding", "MAP, kappa=200, d_target=126", "posterior-weighted returns"),
    ("HY", "[4-D frozen embedding, 5 log returns]", "ML", "emission return block"),
    ("HY-D63", "[4-D frozen embedding, 5 log returns]", "MAP, kappa=200, d_target=63",
     "emission return block"),
], columns=["variant", "observations (z-scored on train)", "A estimate", "Sigma_k"])


def load_variants(cache, returns, folds, rebal):
    """Fit the Part B variants once (HMM refits only; frozen fold-1 encoder from the cache)."""
    from backtest import walk_forward_weights
    from variants import build_variants, load_encoder
    encoder = load_encoder(cache["encoders"]["TC-FZ"][folds[0]["train_end"]])
    strats = build_variants(encoder, include_checks=True)
    if VARIANTS_PATH.exists():
        with open(VARIANTS_PATH, "rb") as fh:
            stored = pickle.load(fh)
    else:
        print(f"no variants cache at {VARIANTS_PATH}; fitting {len(strats)} variants (HMMs only)")
        stored = {}
        for s in strats:
            t0 = time.perf_counter()
            stored[s.name] = {"weights": walk_forward_weights(s, returns, folds, rebal),
                              "hmms": dict(s.models)}
            print(f"  {s.name}: {time.perf_counter() - t0:.0f}s")
        with open(VARIANTS_PATH, "wb") as fh:
            pickle.dump(stored, fh)
    views = {s.name: View(s.name, s.name, stored[s.name]["hmms"],
                          lambda f, t, s=s: s.observe(returns.loc[f["train_start"]:t]))
             for s in strats}
    weights = {name: v["weights"] for name, v in stored.items()}
    return views, weights


def check_variants(vweights, saved_weights):
    """ML rebuilds through the variant class must reproduce the saved P3 / TC-FZ weights."""
    rows = []
    for chk, label in [("CHK-P3", "P3"), ("CHK-FZ", "TC-FZ")]:
        w_saved = saved_weights[saved_weights["strategy"] == NAMES[label]].pivot(
            index="date", columns="ticker", values="weight")
        w = vweights[chk]
        w.index = pd.to_datetime(w.index)
        rows.append({"rebuild": chk, "reference": NAMES[label],
                     "max_abs_weight_diff": (w[w_saved.columns] - w_saved.loc[w.index]
                                             ).abs().to_numpy().max()})
    return pd.DataFrame(rows)


def variant_table(daily, views, vweights, returns, folds, labels):
    """B. Performance, regime behaviour and LW tests for existing models + new variants."""
    import metrics
    from account_simulator import simulate
    perf, net = {}, {}
    for cost in COSTS:
        for label in labels:
            if label in NAMES:
                d = daily[(daily["strategy"] == NAMES[label]) & (daily["cost_bps"] == cost)]
                d = d.set_index("date").sort_index()
            else:
                d = simulate(vweights[label], returns, cost)
            perf[(label, cost)] = metrics.summarize(d)
            net[(label, cost)] = d["net_return"]

    regime = {}
    for label in labels:
        if label == "RP":
            regime[label] = {"switches_per_yr": np.nan, "stress_frac": np.nan,
                             "mean_A_stress": np.nan}
            continue
        lab = oos_labels(views[label], folds)
        per_year = lab.groupby(lab.index.year).apply(lambda g: int((g.diff().fillna(0) != 0).sum()))
        regime[label] = {"switches_per_yr": per_year.mean(), "stress_frac": lab.mean(),
                         "mean_A_stress": np.mean([views[label].hmms[f["train_end"]].transmat_[-1, -1]
                                                   for f in folds])}

    rows = []
    for cost in COSTS:
        for label in labels:
            r = net[(label, cost)]
            lw = {}
            for ref in ("P3", "RP"):
                if label == ref:
                    lw[f"lw_p_vs_{ref}"] = np.nan
                    continue
                x = pd.concat([r, net[(ref, cost)]], axis=1, join="inner").to_numpy()
                lw[f"lw_p_vs_{ref}"] = lw_sharpe_test(x[:, 0], x[:, 1])["lw_p"]
            p = perf[(label, cost)]
            rows.append({"model": label, "cost_bps": cost, "sharpe": p["sharpe"],
                         "max_dd": p["max_drawdown"], "turnover": p["annual_turnover"],
                         **regime[label], **lw})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- report

class Table:
    """A DataFrame with per-column format strings, rendered as Markdown or HTML."""

    def __init__(self, df, fmt=None, figures=()):
        fmt = fmt or {}
        self.cols = [str(c) for c in df.columns]
        self.rows = []
        for _, r in df.iterrows():
            cells = []
            for c in df.columns:
                v = r[c]
                if c in fmt and not (isinstance(v, float) and np.isnan(v)):
                    cells.append(fmt[c].format(v))
                elif isinstance(v, (float, np.floating)):
                    cells.append("" if np.isnan(v) else f"{v:.4g}")
                else:
                    cells.append(str(v))
            self.rows.append(cells)
        self.figures = list(figures)

    def markdown(self):
        out = ["| " + " | ".join(self.cols) + " |", "|" + "---|" * len(self.cols)]
        out += ["| " + " | ".join(r) + " |" for r in self.rows]
        return "\n".join(out)

    def html(self):
        from html import escape

        def numeric(s):
            return s.replace(".", "", 1).replace("-", "", 1).replace("%", "").replace(
                "e", "", 1).replace("+", "").isdigit()

        head = "".join(f"<th>{escape(c)}</th>" for c in self.cols)
        body = "".join(
            "<tr>" + "".join(f'<td class="{"num" if numeric(v) else ""}">{escape(v)}</td>'
                             for v in r) + "</tr>"
            for r in self.rows)
        return (f'<div class="tbl"><table><thead><tr>{head}</tr></thead>'
                f"<tbody>{body}</tbody></table></div>")


md_table = Table


def transitions_wide(tr):
    tr = tr.copy()
    tr["cell"] = tr.apply(lambda r: f"{r['A_ii']:.4f} ({r['exp_duration_days']:.0f}d)", axis=1)
    w = tr.pivot(index="fold", columns=["model", "regime"], values="cell")
    w = w[[(m, r) for m in MODELS for r in ("calm", "stress")]]
    w.columns = [f"{m} {r}" for m, r in w.columns]
    return w.reset_index()


def write_summary(sections, path):
    lines = ["# Phase 4 diagnostics: P3 vs TS-TCC", "",
             "Models: **P3** = hmm_erc_k2 (raw features), **TC** = tstcc_erc_k2 (encoder "
             "retrained each fold), **TC-FZ** = tstcc_erc_k2_frozen (encoder frozen after fold 1), "
             "**RP** = risk_parity. Regime 0 = calm, 1 = stress (canonical variance order). "
             "Folds are labelled by test year. Generated by `src/diagnostics.py`; every table "
             "is also saved as CSV in this folder.", ""]
    for title, notes, body in sections:
        lines += [f"## {title}", ""]
        if notes:
            lines += [notes, ""]
        lines += [body.markdown(), ""]
        lines += [f"![{fig.name}]({fig.name})" for fig in body.figures]
        if body.figures:
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


INTRO = ("<b>P3</b> = hmm_erc_k2 (raw features) &middot; <b>TC</b> = tstcc_erc_k2 (encoder "
         "retrained each fold) &middot; <b>TC-FZ</b> = tstcc_erc_k2_frozen (encoder frozen after "
         "fold 1) &middot; <b>RP</b> = risk_parity. Regime 0 = calm, 1 = stress (canonical "
         "variance order). Folds are labelled by test year.")

CSS = """
:root { --ink:#0b0b0b; --ink2:#52514e; --grid:#e4e3df; --surface:#fcfcfb; --band:#f3f2ee;
        --accent:#2a78d6; }
@media (prefers-color-scheme: dark) {
  :root { --ink:#efefef; --ink2:#9c9c9c; --grid:#333; --surface:#191919; --band:#222;
          --accent:#338ced; }
  img { background:#fcfcfb; border-radius:6px; }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--surface); color:var(--ink);
       font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
.wrap { display:grid; grid-template-columns:220px minmax(0,1fr); gap:40px;
        max-width:1500px; margin:0 auto; padding:32px 28px 80px; }
nav { position:sticky; top:24px; align-self:start; font-size:13px; }
nav a { display:block; color:var(--ink2); text-decoration:none; padding:4px 0 4px 10px;
        border-left:2px solid var(--grid); }
nav a:hover { color:var(--ink); border-left-color:var(--accent); }
h1 { font-size:22px; margin:0 0 6px; letter-spacing:-0.01em; }
.meta { color:var(--ink2); font-size:13px; margin:0 0 28px; max-width:80ch; }
section { margin:0 0 44px; scroll-margin-top:20px; }
h2 { font-size:16px; margin:0 0 6px; padding-top:16px; border-top:1px solid var(--grid); }
.notes { color:var(--ink2); font-size:13px; margin:0 0 12px; max-width:95ch; }
.tbl { overflow-x:auto; border:1px solid var(--grid); border-radius:8px; }
table { border-collapse:collapse; width:100%; font-size:12.5px; }
th { position:sticky; top:0; background:var(--band); text-align:left; font-weight:600;
     color:var(--ink2); padding:7px 10px; border-bottom:1px solid var(--grid); white-space:nowrap; }
td { padding:5px 10px; border-bottom:1px solid var(--grid); white-space:nowrap; }
td.num { text-align:right; font-variant-numeric:tabular-nums; }
tbody tr:last-child td { border-bottom:none; }
tbody tr:hover td { background:var(--band); }
figure { margin:16px 0 0; }
figure img { width:100%; max-width:1200px; display:block; }
figcaption { color:var(--ink2); font-size:12px; margin-top:4px; }
@media (max-width:900px) { .wrap { grid-template-columns:1fr; } nav { display:none; } }
"""


def write_html(sections, path, generated):
    """Self-contained page: every diagnostics table, with figures embedded as base64."""
    import base64
    from html import escape
    toc, parts = [], []
    for i, (title, notes, body) in enumerate(sections):
        anchor = f"s{i}"
        toc.append(f'<a href="#{anchor}">{escape(title)}</a>')
        figs = "".join(
            f'<figure><img alt="{escape(fig.stem)}" src="data:image/png;base64,'
            f'{base64.b64encode(fig.read_bytes()).decode()}">'
            f"<figcaption>{escape(fig.name)}</figcaption></figure>"
            for fig in body.figures)
        notes_html = f'<p class="notes">{escape(notes)}</p>' if notes else ""
        parts.append(f'<section id="{anchor}"><h2>{escape(title)}</h2>{notes_html}'
                     f"{body.html()}{figs}</section>")
    path.write_text(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Phase 4 diagnostics</title><style>{CSS}</style></head><body>"
        f"<div class='wrap'><nav>{''.join(toc)}</nav><main>"
        "<h1>Phase 4 diagnostics: P3 vs TS-TCC</h1>"
        f"<p class='meta'>{INTRO} Generated {escape(generated)} by "
        "<code>src/diagnostics.py</code>; CSVs in <code>reports/diagnostics/</code>.</p>"
        f"{''.join(parts)}</main></div></body></html>",
        encoding="utf-8")


def main():
    returns, folds, rebal, daily, regimes, saved_weights = load_inputs()
    cache = load_cache(returns, folds, rebal)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save = lambda df, name: df.to_csv(OUT_DIR / f"{name}.csv", index=False)
    sections = []
    views = existing_views(cache, returns)

    prov = check_cache(cache, views, saved_weights, regimes, folds)
    save(prov, "0_cache_check")
    sections.append(("0. Cache check",
                     f"Cache: `{CACHE_PATH.relative_to(ROOT)}`. Weights and out-of-sample filtered "
                     "gamma rebuilt from the cache vs the backtest's saved DuckDB tables.",
                     md_table(prov, {"max_abs_weight_diff": "{:.2e}",
                                     "max_abs_gamma_diff": "{:.2e}"})))

    gap = sharpe_gap(daily)
    save(gap, "1_sharpe_gap")
    g5 = gap[gap["cost_bps"] == 5.0].drop(columns="cost_bps")
    sections.append((
        "1. Sharpe gap (5 bps; 10 bps in CSV)",
        "Daily net-return difference a - b. NW = Newey-West HAC t-test of the mean "
        f"(Bartlett kernel, lag {int(g5['nw_lag'].iloc[0])} = floor(4(T/100)^(2/9))). "
        "LW = Ledoit-Wolf (2008) HAC delta-method test of SR_a - SR_b (Section 3.1; "
        "Bartlett kernel, same lag, no prewhitening, not the bootstrap). Sharpe annualized, rf = 0.",
        md_table(g5[["comparison", "n_days", "mean_diff_bp_day", "mean_diff_ann", "nw_t", "nw_p",
                     "sr_a", "sr_b", "lw_sr_diff_ann", "lw_se_ann", "lw_t", "lw_p"]],
                 {"mean_diff_bp_day": "{:.3f}", "mean_diff_ann": "{:.2%}", "nw_t": "{:.2f}",
                  "nw_p": "{:.3f}", "sr_a": "{:.3f}", "sr_b": "{:.3f}",
                  "lw_sr_diff_ann": "{:.3f}", "lw_se_ann": "{:.3f}", "lw_t": "{:.2f}",
                  "lw_p": "{:.3f}"})))

    dd = drawdowns(daily)
    save(dd, "2_drawdowns")
    sections.append(("2. Max drawdown dates (5 bps)",
                     "Durations in trading days. Recovery = first close at or above the prior peak NAV.",
                     md_table(dd, {"max_dd": "{:.2%}", "trough_to_recovery_days": "{:.0f}"})))

    tr = transitions(cache, folds)
    save(tr, "3_transitions")
    sections.append(("3. Transition matrices",
                     "Cell = A_ii (expected duration 1/(1-A_ii) in trading days), per fold's fitted HMM.",
                     md_table(transitions_wide(tr))))

    unc, wit = autocorrelation(cache, returns, folds)
    save(unc, "4a_acf_unconditional")
    save(wit, "4b_acf_within_regime")
    for yr in (folds[0]["year"], folds[-1]["year"]):
        sections.append((
            f"4a. ACF of HMM inputs, fold {yr} training window",
            "Sample ACF; ESS = n(1-rho1)/(1+rho1); ess_frac = ESS/n. All folds in CSV.",
            md_table(unc[unc["fold"] == yr].drop(columns="fold"),
                     {"acf1": "{:.3f}", "acf5": "{:.3f}", "acf21": "{:.3f}", "ess": "{:.0f}",
                      "ess_frac": "{:.3f}"})))
        sections.append((
            f"4b. Within-regime ACF of residuals, fold {yr} training window",
            "Days Viterbi-decoded as regime k by that fold's HMM; residual = standardized "
            "observation minus regime k's emission mean; ACF uses only pairs (t, t+lag) "
            "with both days in regime k, normalized by the mean squared residual over "
            "regime-k days. ESS_k = n_k(1-rho1)/(1+rho1). Because residuals are taken "
            "from the emission mean (not the sample mean) and numerator and denominator "
            "average over different day sets, this ACF is not bounded by 1; values above 1 "
            "give negative ESS_k. All folds in CSV.",
            md_table(wit[wit["fold"] == yr].drop(columns="fold"),
                     {"acf1": "{:.3f}", "acf5": "{:.3f}", "ess_k": "{:.0f}",
                      "ess_frac": "{:.3f}"})))

    eh = embedding_health(cache, folds)
    save(eh, "5_embedding_health")
    sections.append(("5. Embedding health",
                     "Eigenvalues (descending) of the 4x4 covariance of the training-window "
                     "embeddings; effective rank = exp(entropy of normalized eigenvalues), in [1, 4]; "
                     "eff_rank_test uses the fold's test-year embeddings.",
                     md_table(eh, {f"eig{i}": "{:.3f}" for i in range(1, 5)} |
                              {"eff_rank_train": "{:.2f}", "eig1_share": "{:.2f}",
                               "eff_rank_test": "{:.2f}"})))

    sl, series = switch_lag(views, returns, folds)
    save(sl, "6_switch_lag")
    for label in MODELS:
        plot_switch_lag(series, views[label], OUT_DIR / f"6_switch_lag_{label}.png")
    sections.append((
        "6. Switch lag",
        "gamma_cross = first day in the episode with gamma_stress > 0.5 after a day <= 0.5. "
        f"rv_onset = first day SPY rv30 exceeds the fold's training-window p{int(RV_PCTL * 100)} "
        "(rv_threshold). rv_peak = max SPY rv30 in the episode. Lags in trading days "
        "(positive = gamma after). Figures: `6_switch_lag_<model>.png`.",
        md_table(sl, {"gamma_stress_at_start": "{:.3f}", "rv_threshold": "{:.1%}",
                      "rv_peak_value": "{:.1%}", "lag_vs_onset_days": "{:.0f}",
                      "lag_vs_peak_days": "{:.0f}"},
                 figures=[OUT_DIR / f"6_switch_lag_{m}.png" for m in MODELS])))

    ag, sw = agreement(views, folds)
    save(ag, "7a_agreement")
    save(sw, "7b_switches")
    sections.append((
        "7a. Regime agreement (out-of-sample)",
        "Daily label = argmax of the filtered gamma. agree_canonical: labels compared as "
        "ordered (calm/stress by variance). agree_matched: per fold, the better of identity "
        "and swapped labels.",
        md_table(ag, {"agree_canonical": "{:.3f}", "agree_matched": "{:.3f}"})))
    sections.append((
        "7b. Regime switches per year (out-of-sample)",
        "Label changes within each test year; stress_frac = share of days labelled stress.",
        md_table(sw, {"days": "{:.0f}"} | {f"switches_{m}": "{:.1f}" for m in MODELS} |
                 {f"stress_frac_{m}": "{:.2f}" for m in MODELS})))

    # ---------------------------------------------------------- Part A
    hy = halfyear_diff(daily)
    save(hy, "A1_halfyear_diff")
    plot_halfyear(hy, OUT_DIR / "A1_halfyear_diff.png")
    sections.append((
        "A1. Return difference by half-year",
        "Mean daily net-return difference x 252, per calendar half-year (2026H2 ends "
        f"{daily['date'].max():%Y-%m-%d}). Columns: comparison and cost.",
        md_table(hy, {c: "{:+.2%}" for c in hy.columns if c.startswith("P3-")},
                 figures=[OUT_DIR / "A1_halfyear_diff.png"])))

    al = allocations_2022(saved_weights, returns)
    save(al, "A2a_allocations_2022")
    sections.append((
        "A2a. Average 2022 allocation",
        "Mean start-of-day held weight over 2022 trading days (targets set at month-end "
        "closes, drifting with returns between rebalances).",
        md_table(al, {c: "{:.1%}" for c in al.columns if c != "model"})))
    cr = spy_tlt_corr_2022(cache, returns, folds)
    save(cr, "A2b_spy_tlt_corr_2022")
    sections.append((
        "A2b. SPY-TLT correlation, 2022 fold",
        "Implied = correlation from each regime's annualized return covariance Sigma_k of the "
        "HMM fit through 2021-12-31. Realized = correlation of 2022 daily log returns.",
        md_table(cr, {"calm_implied": "{:+.3f}", "stress_implied": "{:+.3f}",
                      "realized_2022": "{:+.3f}"})))

    ex = exit_lag(views, returns, folds)
    save(ex, "A3_exit_lag")
    sections.append((
        "A3. Exit lag",
        f"rv_exit = first day after the episode's rv30 peak with SPY rv30 below the fold's "
        f"training p{int(RV_PCTL * 100)} (searched to the end of the test year). gamma_exit = first "
        "day on or after rv_exit with gamma_stress < 0.5. lag_days = trading days rv_exit -> "
        "gamma_exit. below_0.5_since = start of the sub-0.5 spell when gamma_stress is "
        "already < 0.5 on rv_exit. 'none' = no such day before the end of the fold's test year.",
        md_table(ex, {"rv_threshold": "{:.1%}", "gamma_at_rv_exit": "{:.3f}",
                      "lag_days": "{:.0f}"})))

    # ---------------------------------------------------------- Part B
    vviews, vweights = load_variants(cache, returns, folds, rebal)
    vc = check_variants(vweights, saved_weights)
    save(vc, "B0_variant_check")
    save(VARIANT_DEFS, "B0_variant_definitions")
    sections.append((
        "B0. Variant definitions and rebuild check",
        "All K = 2. TS-TCC variants use the frozen fold-1 encoder (no retraining). Prior: "
        "Dirichlet on each row of A, alpha_ii = kappa a* + 1, alpha_ij = kappa (1 - a*)/(K-1) + 1, "
        "a* = 1 - 1/d_target; MAP M-step A_ij ∝ xi_ij + alpha_ij - 1; restarts ranked by "
        "log-likelihood + log-prior. Second table: ML rebuilds through the variant code vs the "
        f"saved backtest weights. Variant fits cached at `{VARIANTS_PATH.relative_to(ROOT)}`.",
        md_table(VARIANT_DEFS)))
    sections.append(("B0b. Variant code rebuild check", "",
                     md_table(vc, {"max_abs_weight_diff": "{:.2e}"})))

    labels = ["P3", "TC-FZ", "RP"] + list(VARIANT_DEFS["variant"])
    all_views = {**views, **vviews}
    vt = variant_table(daily, all_views, vweights, returns, folds, labels)
    save(vt, "B1_variants")
    vfmt = {"sharpe": "{:.3f}", "max_dd": "{:.2%}", "turnover": "{:.2f}",
            "switches_per_yr": "{:.1f}", "stress_frac": "{:.2f}", "mean_A_stress": "{:.4f}",
            "lw_p_vs_P3": "{:.3f}", "lw_p_vs_RP": "{:.3f}"}
    for cost in COSTS:
        sections.append((
            f"B1. Variants vs P3, TC-FZ, RP ({cost:g} bps)",
            "Walk-forward 2011-2026. switches_per_yr = mean over test years of label changes "
            "(label = argmax filtered gamma); stress_frac = share of OOS days labelled stress; "
            "mean_A_stress = mean over folds of the fitted stress-regime A_ii; lw_p = "
            "Ledoit-Wolf HAC p-value for the Sharpe difference (as in section 1).",
            md_table(vt[vt["cost_bps"] == cost].drop(columns="cost_bps"), vfmt)))

    var_views = {k: vviews[k] for k in VARIANT_DEFS["variant"]}
    vsl, vseries = switch_lag(var_views, returns, folds)
    save(vsl, "B2_switch_lag_variants")
    vfigs = []
    for label, view in var_views.items():
        path = OUT_DIR / f"B2_switch_lag_{label}.png"
        plot_switch_lag(vseries, view, path)
        vfigs.append(path)
    sections.append((
        "B2. Switch lag, new variants",
        "Same definitions as section 6.",
        md_table(vsl, {"gamma_stress_at_start": "{:.3f}", "rv_threshold": "{:.1%}",
                       "rv_peak_value": "{:.1%}", "lag_vs_onset_days": "{:.0f}",
                       "lag_vs_peak_days": "{:.0f}"}, figures=vfigs)))
    vex = exit_lag(var_views, returns, folds)
    save(vex, "B3_exit_lag_variants")
    sections.append(("B3. Exit lag, new variants", "Same definitions as A3.",
                     md_table(vex, {"rv_threshold": "{:.1%}", "gamma_at_rv_exit": "{:.3f}",
                                    "lag_days": "{:.0f}"})))

    write_summary(sections, OUT_DIR / "summary.md")
    RESULTS_DIR.mkdir(exist_ok=True)
    write_html(sections, RESULTS_DIR / "diagnostics.html",
               pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"))
    print(f"wrote {OUT_DIR} ({len(list(OUT_DIR.glob('*')))} files) and "
          f"{RESULTS_DIR / 'diagnostics.html'}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if "--build-cache" in sys.argv:
        returns, folds, rebal, *_ = load_inputs()
        if CACHE_PATH.exists():
            print(f"cache already exists: {CACHE_PATH}")
        else:
            build_cache(returns, folds, rebal)
            print(f"saved {CACHE_PATH}")
    else:
        main()
