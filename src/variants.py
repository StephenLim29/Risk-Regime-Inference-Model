"""Diagnostics Part B: new regime-ERC variants, run alongside (not instead of) Phase 3/4.

Every TS-TCC variant uses the frozen-after-fold-1 encoder (the one behind
tstcc_erc_k2_frozen), loaded from the diagnostics model cache, so no encoder
is retrained. Only the HMM is refit each fold, exactly as in the existing
strategies.

Variants (all K = 2):
    P3-D{21,63,126}   Phase 3 raw features, MAP-EM with a Dirichlet prior on A
                      (kappa = 200, target duration d_target trading days)
    FZ-D{21,63,126}   frozen TS-TCC embedding, same prior
    HY                hybrid observations [4-D embedding | 5 daily log returns],
                      ML estimate of A
    HY-D63            hybrid with the prior at d_target = 63

Regime return covariances Sigma_k follow the existing rule for each input:
    P3-*, HY-*  features contain "_ret" columns -> un-standardized return block of
                the emission covariance (Phase 3 rule)
    FZ-*        embeddings carry no returns -> posterior-weighted covariance of
                training-window log returns (Phase 4 rule)
"""
import numpy as np
import pandas as pd
import torch

from hmm_regime import PriorRegimeHMM, RegimeHMM, make_features
from strategies import HMMRegimeERC

KAPPA = 200.0


def hybrid_features(embedding: pd.DataFrame, simple_returns: pd.DataFrame) -> pd.DataFrame:
    """[e0..e3 | <ticker>_ret] on the embedding's dates; daily log returns, causal.

    Standardization is not done here: RegimeHMM.fit z-scores every column with
    the statistics of the data it is fit on (the training window only) and
    reuses them for every later day.
    """
    rets = np.log1p(simple_returns).add_suffix("_ret").loc[embedding.index]
    return pd.concat([embedding, rets], axis=1)


class HMMVariantERC(HMMRegimeERC):
    """ERC on Sigma_hat_t = sum_k gamma_{t,k} Sigma_k for a configurable HMM input and A-prior.

    observe(returns_history) -> observation DataFrame (must be causal: row t uses
    data <= t). returns_cov=True estimates Sigma_k from posterior-weighted
    returns (for observations without returns). d_target=None -> ML for A.
    """

    def __init__(self, name, observe, returns_cov, n_states=2, d_target=None, kappa=KAPPA,
                 n_restarts=5, seed=0):
        super().__init__(n_states, n_restarts, seed, name)
        self.observe = observe
        self.returns_cov = returns_cov
        self.d_target = d_target
        self.kappa = kappa

    def new_model(self):
        if self.d_target is None:
            return RegimeHMM(self.n_states, n_restarts=self.n_restarts, seed=self.seed)
        return PriorRegimeHMM(self.n_states, kappa=self.kappa, d_target=self.d_target,
                              n_restarts=self.n_restarts, seed=self.seed)

    def fit(self, train_returns):
        obs = self.observe(train_returns)
        self.model = self.new_model().fit(
            obs, returns=train_returns if self.returns_cov else None)
        self.models[train_returns.index[-1]] = self.model

    def regime_proba(self, history):
        return self.model.filtered_proba(self.observe(history))

    def fold_proba(self, train_end, history):
        return self.models[train_end].filtered_proba(self.observe(history))


def load_encoder(entry):
    """Rebuild a fitted TSTCCEncoder from a diagnostics-cache entry (no training)."""
    from tstcc import TSTCC, TSTCCConfig, TSTCCEncoder
    cfg_d = dict(entry["cfg"])
    cfg_d["dilations"] = tuple(cfg_d["dilations"])
    cfg = TSTCCConfig(**cfg_d)
    enc = TSTCCEncoder(cfg, entry["seed"])
    enc.columns, enc.mean_, enc.std_ = list(entry["columns"]), entry["mean"], entry["std"]
    enc.model = TSTCC(len(enc.columns), cfg)
    enc.model.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in entry["state_dict"].items()})
    enc.model.eval()
    enc.history_ = entry["history"]
    return enc


def build_variants(encoder, include_checks=False):
    """The Part B variants. include_checks adds ML rebuilds of P3 and TC-FZ, which must
    reproduce the saved backtest weights (validates the variant class + hooks)."""
    p3 = make_features
    fz = encoder.transform
    hy = lambda r: hybrid_features(encoder.transform(r), r)
    out = []
    if include_checks:
        out += [HMMVariantERC("CHK-P3", p3, returns_cov=False),
                HMMVariantERC("CHK-FZ", fz, returns_cov=True)]
    for d in (21, 63, 126):
        out.append(HMMVariantERC(f"P3-D{d}", p3, returns_cov=False, d_target=d))
    for d in (21, 63, 126):
        out.append(HMMVariantERC(f"FZ-D{d}", fz, returns_cov=True, d_target=d))
    out += [HMMVariantERC("HY", hy, returns_cov=False),
            HMMVariantERC("HY-D63", hy, returns_cov=False, d_target=63)]
    return out
