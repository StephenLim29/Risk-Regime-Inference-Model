"""Strategies plug into the backtest harness through one interface:

    strategy.fit(train_returns)          # once per walk-forward fold
    strategy.weights(history) -> Series  # once per rebalance date

`train_returns` holds daily simple returns for the fold's training window only.
`history` holds every return up to and including the rebalance date (never later),
so a strategy cannot see the future even if it tries. Weights are long-only and
must sum to 1.

Phase 3 (HMM) and Phase 4 (TCN) strategies only need to subclass CovarianceERC,
learn their regime model in fit(), and return the regime-conditioned covariance
from covariance().
"""
import numpy as np
import pandas as pd

from erc import erc_weights
from hmm_regime import RegimeHMM, make_features

TRADING_DAYS = 252


class Strategy:
    name = "strategy"

    def fit(self, train_returns: pd.DataFrame) -> None:
        """Learn anything that needs a training window. Static strategies skip this."""

    def weights(self, history: pd.DataFrame) -> pd.Series:
        raise NotImplementedError


class StaticWeights(Strategy):
    """Rebalance back to a fixed set of weights, e.g. 60/40 SPY/TLT."""

    def __init__(self, name, weights):
        self.name = name
        self.target = pd.Series(weights, dtype=float)
        if not np.isclose(self.target.sum(), 1.0):
            raise ValueError(f"{name}: weights sum to {self.target.sum()}, not 1")

    def weights(self, history):
        return self.target.reindex(history.columns, fill_value=0.0)


class CovarianceERC(Strategy):
    """ERC on whatever covariance matrix covariance() returns."""

    def covariance(self, history: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def weights(self, history):
        cov = self.covariance(history)
        return pd.Series(erc_weights(cov), index=history.columns)


class RiskParity(CovarianceERC):
    """Static risk parity: ERC fed a trailing sample covariance of daily returns."""

    def __init__(self, window=TRADING_DAYS, name=None):
        self.window = window
        self.name = name or f"risk_parity_{window}d"

    def covariance(self, history):
        window = history.iloc[-self.window:]
        if len(window) < self.window:
            raise ValueError(f"{self.name}: need {self.window} days of history, have {len(window)}")
        return window.cov().to_numpy() * TRADING_DAYS


class HMMRegimeERC(CovarianceERC):
    """Phase 3: ERC on Sigma_hat_t = sum_k gamma_{t,k} Sigma_k from a Gaussian HMM.

    fit() trains the HMM on the fold's training window. weights() runs the forward
    filter over the history up to t, so gamma_t is the filtered (never smoothed)
    posterior. Each fold's fitted model is kept in self.models (keyed by the last
    training date) so that regime timelines can be rebuilt without refitting.
    """

    def __init__(self, n_states=3, n_restarts=5, seed=0, name=None):
        self.n_states = n_states
        self.n_restarts = n_restarts
        self.seed = seed
        self.name = name or f"hmm_erc_k{n_states}"
        self.models = {}

    def fit(self, train_returns):
        self.model = RegimeHMM(self.n_states, n_restarts=self.n_restarts,
                               seed=self.seed).fit(make_features(train_returns))
        self.models[train_returns.index[-1]] = self.model

    def regime_proba(self, history):
        return self.model.filtered_proba(make_features(history))

    def fold_proba(self, train_end, history):
        """Filtered probabilities over `history` from the model fit through train_end."""
        return self.models[train_end].filtered_proba(make_features(history))

    def covariance(self, history):
        gamma_t = self.regime_proba(history).iloc[-1].to_numpy()
        return np.einsum("k,kij->ij", gamma_t, self.model.return_covariances())


class TSTCCRegimeERC(HMMRegimeERC):
    """Phase 4: same HMM -> filtered gamma -> Sigma_hat -> ERC chain as Phase 3, but the
    HMM sees the 4-D TS-TCC embedding of the trailing 30-day window instead of the
    raw 10-dim features.

    Lookahead: the encoder is self-supervised but still learns from data, so
    fitting it on the full sample would leak the test years into the
    representation. It only ever sees `train_returns`:
        retrain="each_fold"           new encoder per fold on that fold's train window
        retrain="freeze_after_first"  encoder trained on fold 1's window, then frozen;
                                      only the HMM is refit each fold
    Encoders are cached by (last training date, seed, config) in `encoder_cache`,
    which strategies can share, so K=2/K=3/frozen variants train each one once.
    The cache key includes the training end date, so a fold can never pick up
    an encoder trained on a longer window.
    """

    def __init__(self, n_states=2, retrain="each_fold", cfg=None, n_restarts=5, seed=0,
                 encoder_cache=None, name=None):
        from tstcc import TSTCCConfig
        if retrain not in ("each_fold", "freeze_after_first"):
            raise ValueError(f"unknown retrain mode {retrain!r}")
        suffix = "" if retrain == "each_fold" else "_frozen"
        super().__init__(n_states, n_restarts, seed, name or f"tstcc_erc_k{n_states}{suffix}")
        self.retrain = retrain
        self.cfg = cfg or TSTCCConfig()
        self.encoder_cache = {} if encoder_cache is None else encoder_cache
        self.encoder = None
        self.encoders = {}

    def _train_encoder(self, train_returns):
        from tstcc import TSTCCEncoder
        key = (train_returns.index[-1], len(train_returns), self.seed, self.cfg)
        if key not in self.encoder_cache:
            self.encoder_cache[key] = TSTCCEncoder(self.cfg, self.seed).fit(train_returns)
        return self.encoder_cache[key]

    def fit(self, train_returns):
        if self.retrain == "each_fold" or self.encoder is None:
            self.encoder = self._train_encoder(train_returns)
        emb = self.encoder.transform(train_returns)
        self.model = RegimeHMM(self.n_states, n_restarts=self.n_restarts,
                               seed=self.seed).fit(emb, returns=train_returns)
        train_end = train_returns.index[-1]
        self.models[train_end] = self.model
        self.encoders[train_end] = self.encoder

    def regime_proba(self, history):
        return self.model.filtered_proba(self.encoder.transform(history))

    def fold_proba(self, train_end, history):
        return self.models[train_end].filtered_proba(self.encoders[train_end].transform(history))


def tstcc_strategies(cfg=None):
    cache = {}
    return [TSTCCRegimeERC(2, cfg=cfg, encoder_cache=cache),
            TSTCCRegimeERC(3, cfg=cfg, encoder_cache=cache),
            TSTCCRegimeERC(2, retrain="freeze_after_first", cfg=cfg, encoder_cache=cache)]


def hmm_strategies():
    return [HMMRegimeERC(n_states=2), HMMRegimeERC(n_states=3)]


def benchmark_strategies():
    return [
        StaticWeights("60_40", {"SPY": 0.60, "TLT": 0.40}),
        StaticWeights("equal_weight", {t: 0.20 for t in ["SPY", "TLT", "GLD", "USO", "HYG"]}),
        RiskParity(window=TRADING_DAYS, name="risk_parity"),
    ]
