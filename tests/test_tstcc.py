"""Phase 4 tests: TCN causality / receptive field, windowing, augmentations, losses,
training sanity (loss falls, no collapse), and walk-forward causality of TS-TCC-ERC."""
import dataclasses

import numpy as np
import pandas as pd
import pytest
import torch

from backtest import walk_forward_weights
from hmm_regime import make_features, posterior_covariances
from strategies import TSTCCRegimeERC
from tcn import TCN, receptive_field
from test_hmm import regime_returns
from tstcc import (TSTCCConfig, TSTCCEncoder, chance_loss, make_windows, nt_xent,
                   permute_segments, temporal_contrast, train_tstcc)

SMALL = TSTCCConfig(hidden=8, epochs=2, min_steps=6, batch_size=64)


def input_support(net, T=64, C=10):
    """Which input steps the LAST output step depends on (nonzero gradient)."""
    torch.manual_seed(0)
    net.eval()
    x = torch.randn(1, C, T, requires_grad=True)
    net(x)[0, :, -1].sum().backward()
    return (x.grad[0].abs().sum(0) > 0).numpy()


def test_receptive_field_covers_window():
    assert receptive_field(2, (1, 2, 4, 8)) == 31 >= 30
    assert receptive_field(3, (1, 2, 4)) == 29          # one day short
    for k, dil in [(2, (1, 2, 4, 8)), (3, (1, 2, 4)), (3, (1, 2))]:
        support = input_support(TCN(10, 16, k, dil))
        assert support.sum() == receptive_field(k, dil)
        assert support[-receptive_field(k, dil):].all()  # contiguous block ending at t


def test_tcn_is_causal():
    torch.manual_seed(0)
    net = TCN(10).eval()
    x = torch.randn(2, 10, 40, requires_grad=True)
    t = 25
    net(x)[:, :, t].sum().backward()
    assert x.grad[:, :, t + 1:].abs().max() == 0
    assert x.grad[:, :, t].abs().max() > 0


def test_windows_shape_and_alignment():
    returns, _ = regime_returns(end="2009-06-30")
    feats = make_features(returns)
    assert feats.shape[1] == 10
    assert [c.split("_")[1] for c in feats.columns] == ["ret"] * 5 + ["logrv"] * 5
    Z = feats.to_numpy()
    W = make_windows(Z, 30)
    assert W.shape == (len(Z) - 29, 30, 10)
    np.testing.assert_array_equal(W[0], Z[:30])
    np.testing.assert_array_equal(W[-1], Z[-30:])


def test_permutation_reorders_whole_segments():
    gen = torch.Generator().manual_seed(0)
    x = torch.arange(30, dtype=torch.float32).repeat(64, 1)[:, :, None].expand(-1, -1, 3)
    out = permute_segments(x, 5, gen)
    t = out[:, :, 0]
    assert torch.equal(t.sort(1).values, x[:, :, 0])            # a permutation of the steps
    assert torch.equal(out, out[:, :, :1].expand(-1, -1, 3))    # channels move together
    jumps = (t.diff(1) != 1).sum(1)                              # segment boundaries
    assert (jumps <= 4).all()                                    # at most 5 segments
    # n random segments come back in the original order with prob 1/n!, ~18% overall
    assert (jumps > 0).float().mean() > 0.7


def test_losses_equal_chance_for_an_uninformative_encoder():
    B, T, H, E = 16, 30, 8, 4
    preds = torch.nn.ModuleList([torch.nn.Linear(E, H) for _ in range(3)])
    for p in preds:
        torch.nn.init.zeros_(p.weight)
        torch.nn.init.zeros_(p.bias)
    tc = temporal_contrast(torch.randn(B, E), torch.randn(B, T, H), 10, preds)
    assert tc.item() == pytest.approx(np.log(B))
    same = torch.ones(B, E)                                      # every projection identical
    assert nt_xent(same, same, 0.2).item() == pytest.approx(np.log(2 * B - 1), rel=1e-5)
    cfg = TSTCCConfig()
    assert chance_loss(B, cfg) == pytest.approx(2 * np.log(B) + 0.7 * np.log(2 * B - 1))
    # Perfectly separated views: cos = 1 for the partner, 0 for the rest. The loss
    # still can't reach 0, because tau caps the logit gap at 1/tau:
    #     log(1 + (2B - 2) exp(-1/tau))
    p = torch.eye(B)
    for tau in (0.2, 1.0):
        expected = np.log(1 + (2 * B - 2) * np.exp(-1 / tau))
        assert nt_xent(p, p, tau).item() == pytest.approx(expected, rel=1e-5)


def test_training_lowers_loss_without_collapse():
    returns, _ = regime_returns(end="2010-12-31")
    cfg = dataclasses.replace(SMALL, epochs=8, min_steps=0)
    enc = TSTCCEncoder(cfg, seed=0).fit(returns)
    h = enc.history_
    assert h["loss"].iloc[-1] < h["loss"].iloc[0]
    assert h["loss"].iloc[-1] < h["chance"].iloc[-1]
    assert enc.train_embedding_.shape[1] == 4
    assert not enc.diagnostics_["collapsed"]
    assert enc.diagnostics_["min_var"] > 1e-4


def test_embedding_is_causal():
    returns, _ = regime_returns(end="2010-12-31")
    train = returns.loc[:"2009-12-31"]
    enc = TSTCCEncoder(SMALL, seed=0).fit(train)
    full = enc.transform(returns)
    assert full.index[0] == make_features(returns).index[29]
    prefix = enc.transform(returns.loc[:"2010-06-30"])
    np.testing.assert_allclose(prefix, full.loc[prefix.index], atol=1e-6)
    shocked = returns.copy()
    shocked.loc["2010-07-01":] *= 10
    np.testing.assert_allclose(enc.transform(shocked).loc[prefix.index], prefix, atol=1e-6)


def test_posterior_covariances_match_weighted_cov():
    rng = np.random.default_rng(0)
    R = rng.normal(size=(500, 3))
    gamma = rng.dirichlet([1, 1], size=500)
    covs = posterior_covariances(R, gamma, ridge=0)
    for k in range(2):
        np.testing.assert_allclose(covs[k], np.cov(R.T, aweights=gamma[:, k], bias=True))


def _folds(returns):
    folds = []
    for y in (2011, 2012):
        prev, cur = returns.loc[str(y - 1)].index, returns.loc[str(y)].index
        folds.append(dict(year=y, train_start=returns.index[0], train_end=prev[-1],
                          test_start=cur[0], test_end=cur[-1]))
    return folds


def test_tstcc_erc_walk_forward_is_valid_and_causal():
    returns, _ = regime_returns(seed=2)
    folds = _folds(returns)
    rebal = pd.DatetimeIndex(returns.groupby(returns.index.to_period("M")).tail(1).index)

    strat = TSTCCRegimeERC(n_states=2, cfg=SMALL, n_restarts=1)
    base = walk_forward_weights(strat, returns, folds, rebal)
    assert (base.to_numpy() > 0).all()
    np.testing.assert_allclose(base.sum(axis=1), 1.0)
    # each fold's encoder saw only its own training window
    for train_end, enc in strat.encoders.items():
        assert enc.train_embedding_.index[-1] == train_end
    e1, e2 = strat.encoders.values()
    assert e1 is not e2

    cutoff = pd.Timestamp("2011-06-30")
    shocked = returns.copy()
    shocked.loc[shocked.index > cutoff, "USO"] *= 25
    after = walk_forward_weights(TSTCCRegimeERC(n_states=2, cfg=SMALL, n_restarts=1),
                                 shocked, folds, rebal)
    np.testing.assert_allclose(after.loc[:cutoff], base.loc[:cutoff], atol=1e-6)


def test_frozen_encoder_is_reused_and_cache_is_shared():
    returns, _ = regime_returns(seed=3)
    folds = _folds(returns)
    rebal = pd.DatetimeIndex(returns.groupby(returns.index.to_period("M")).tail(1).index)
    cache = {}
    each = TSTCCRegimeERC(2, cfg=SMALL, n_restarts=1, encoder_cache=cache)
    frozen = TSTCCRegimeERC(2, retrain="freeze_after_first", cfg=SMALL, n_restarts=1,
                            encoder_cache=cache)
    walk_forward_weights(each, returns, folds, rebal)
    walk_forward_weights(frozen, returns, folds, rebal)
    assert len(cache) == 2                                       # one encoder per fold, trained once
    f1, f2 = frozen.encoders.values()
    assert f1 is f2 is list(each.encoders.values())[0]
    assert frozen.name == "tstcc_erc_k2_frozen"
