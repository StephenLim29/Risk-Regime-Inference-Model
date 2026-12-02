"""Phase 4: TS-TCC self-supervised encoder -> 4-D regime embeddings.

TS-TCC (Eldele et al., 2021, "Time-Series Representation Learning via Temporal
and Contextual Contrasting") learns a representation with no labels by
contrasting two augmented views of every window.

Input
-----
Each sample is a (30 x 10) window ending on day t: per asset, the daily log
return and log(rv30) (same features as Phase 3, `make_features`), z-scored
with training-window statistics. The window ending at t only contains data
<= t, so its embedding is causal by construction.

Views (augmentations)
---------------------
weak   = jitter-and-scale: x * (1 + s) + eps, s ~ N(0, scale_weak) per channel,
         eps ~ N(0, jitter_weak) per entry. Keeps the window's shape.
strong = permutation-and-jitter: cut the window into 2..max_segments random
         segments, shuffle their order, then add N(0, jitter_strong) noise.
         Destroys temporal order, so predicting one view's future from the
         other's context can't be done by copying local patterns.
Magnitudes are chosen for z-scored features (the paper tunes them per dataset).

Model
-----
    x (B, 30, 10) --TCN--> z (B, 30, 32)      per-step features, causal (tcn.py)
                  --GRU--> h (B, 30, 32)      causal summary of z_1..z_t
                  --Linear--> c (B, 30, 4)    4-D context = the embedding
The paper's autoregressive model is a small Transformer with a class token; a
GRU is used here because it is causal by construction and cheap. The embedding
of the window ending at day t is c at the window's last step.

Losses
------
Temporal contrasting (TC): pick a step t, take the context c_t of one view
and predict the *other* view's future encoder outputs z_{t+1..t+K} with a
linear head W_k per horizon. Score f_k = exp(W_k(c_t)' z_{t+k}). It's InfoNCE:
the positive is the same sample's z_{t+k}, the negatives are the other samples'
z_{t+k} in the batch. Done in both directions (strong->weak and weak->strong).

Contextual contrasting (CC): NT-Xent (SimCLR) on projections of the two views'
final contexts. Positives are the two views of the same window, negatives are
the other 2B - 2 views. Cosine similarity / temperature tau.

    L = lambda_tc * (TC_s->w + TC_w->s) + lambda_cc * CC   (paper: 1, 0.7)

See docs/phase4_tstcc_notes.md for InfoNCE as a mutual-information bound and
what tau does.

Run the fold-1 sanity check (loss decreases, embeddings not collapsed):
    python src/tstcc.py
"""
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

from hmm_regime import make_features
from tcn import TCN


@dataclass(frozen=True)
class TSTCCConfig:
    window: int = 30
    hidden: int = 32
    embed_dim: int = 4
    kernel_size: int = 2
    dilations: tuple = (1, 2, 4, 8)
    dropout: float = 0.1
    pred_steps: int = 5          # K future steps predicted by temporal contrasting
    min_context: int = 10        # c_t needs at least this many steps of history
    proj_dim: int = 32
    tau: float = 0.2             # NT-Xent temperature (paper default)
    lambda_tc: float = 1.0
    lambda_cc: float = 0.7
    scale_weak: float = 0.1
    jitter_weak: float = 0.1
    jitter_strong: float = 0.3
    max_segments: int = 5
    epochs: int = 30
    min_steps: int = 300          # small (early) folds get at least this many updates
    batch_size: int = 256         # paper uses 128; more negatives, and ~35% less CPU per window
    lr: float = 1e-3              # paper: 3e-4; 1e-3 generalized better on fold 1 held-out (see README)
    weight_decay: float = 3e-4


# --------------------------------------------------------------------------- data

def make_windows(Z: np.ndarray, window: int) -> np.ndarray:
    """(T, C) -> (T - window + 1, window, C); row i covers Z[i : i + window]."""
    W = sliding_window_view(Z, window, axis=0)          # (N, C, window)
    return np.ascontiguousarray(W.transpose(0, 2, 1))


# ------------------------------------------------------------------ augmentations

def weak_augment(x, cfg, gen):
    B, T, C = x.shape
    scale = 1 + cfg.scale_weak * torch.randn(B, 1, C, generator=gen)
    return x * scale + cfg.jitter_weak * torch.randn(B, T, C, generator=gen)


def permute_segments(x, max_segments, gen):
    """Shuffle 2..max_segments contiguous segments per sample (order kept within each)."""
    B, T, C = x.shape
    n_seg = torch.randint(2, max_segments + 1, (B,), generator=gen)
    # Exactly n_seg - 1 cut points per row, chosen uniformly among the T - 1 gaps.
    gap_rank = torch.rand(B, T - 1, generator=gen).argsort(1).argsort(1)
    cuts = (gap_rank < (n_seg - 1)[:, None]).long()
    seg_id = torch.cat([torch.zeros(B, 1, dtype=torch.long), cuts.cumsum(1)], dim=1)
    seg_order = torch.rand(B, max_segments, generator=gen).argsort(1).argsort(1)
    key = seg_order.gather(1, seg_id) * T + torch.arange(T)
    idx = key.argsort(1)
    return x.gather(1, idx[:, :, None].expand(-1, -1, C))


def strong_augment(x, cfg, gen):
    x = permute_segments(x, cfg.max_segments, gen)
    return x + cfg.jitter_strong * torch.randn(x.shape, generator=gen)


# -------------------------------------------------------------------------- model

class TSTCC(nn.Module):
    def __init__(self, n_features, cfg: TSTCCConfig):
        super().__init__()
        self.encoder = TCN(n_features, cfg.hidden, cfg.kernel_size, cfg.dilations, cfg.dropout)
        self.ar = nn.GRU(cfg.hidden, cfg.hidden, batch_first=True)
        self.bottleneck = nn.Linear(cfg.hidden, cfg.embed_dim)
        self.predictors = nn.ModuleList([nn.Linear(cfg.embed_dim, cfg.hidden)
                                         for _ in range(cfg.pred_steps)])
        self.projector = nn.Sequential(nn.Linear(cfg.embed_dim, cfg.proj_dim), nn.ReLU(),
                                       nn.Linear(cfg.proj_dim, cfg.proj_dim))

    def encode(self, x):            # (B, T, C) -> (B, T, H)
        return self.encoder(x.transpose(1, 2)).transpose(1, 2)

    def context(self, z):           # (B, T, H) -> (B, T, E); c_t depends on z_1..z_t only
        h, _ = self.ar(z)
        return self.bottleneck(h)

    def embed(self, x):             # (B, T, C) -> (B, E): context at the last step
        return self.context(self.encode(x))[:, -1]


# ------------------------------------------------------------------------- losses

def temporal_contrast(c_t, z_future, t, predictors):
    """InfoNCE: c_t (B, E) of one view predicts z_{t+k} (B, T, H) of the other view."""
    labels = torch.arange(c_t.shape[0])
    loss = 0.0
    for k, W in enumerate(predictors, start=1):
        logits = W(c_t) @ z_future[:, t + k].T      # (B, B); diagonal = positives
        loss = loss + F.cross_entropy(logits, labels)
    return loss / len(predictors)


def nt_xent(p1, p2, tau):
    """SimCLR loss over 2B projections; each view's positive is its partner view."""
    B = p1.shape[0]
    z = F.normalize(torch.cat([p1, p2]), dim=1)
    sim = (z @ z.T) / tau
    sim = sim.masked_fill(torch.eye(2 * B, dtype=torch.bool), float("-inf"))
    targets = torch.cat([torch.arange(B) + B, torch.arange(B)])
    return F.cross_entropy(sim, targets)


def tstcc_loss(model, x, cfg, gen):
    x_w, x_s = weak_augment(x, cfg, gen), strong_augment(x, cfg, gen)
    z_w, z_s = model.encode(x_w), model.encode(x_s)
    c_w, c_s = model.context(z_w), model.context(z_s)
    T = x.shape[1]
    t = int(torch.randint(cfg.min_context - 1, T - cfg.pred_steps, (1,), generator=gen))
    tc = (temporal_contrast(c_s[:, t], z_w, t, model.predictors)
          + temporal_contrast(c_w[:, t], z_s, t, model.predictors))
    cc = nt_xent(model.projector(c_w[:, -1]), model.projector(c_s[:, -1]), cfg.tau)
    loss = cfg.lambda_tc * tc + cfg.lambda_cc * cc
    return loss, {"loss": loss.item(), "tc": tc.item(), "cc": cc.item()}


# ----------------------------------------------------------------------- training

def _batches(n, bs):
    """Start indices of full batches (NT-Xent needs >= 2 samples; drop the ragged tail)."""
    bs = min(bs, n)
    return bs, range(0, n - bs + 1, bs)


def chance_loss(batch, cfg):
    """Loss of an encoder that has learned nothing (uniform softmax over candidates).

    InfoNCE with N candidates scores log N at chance: TC has B candidates per
    direction (two directions), NT-Xent has 2B - 1. Losses from different batch
    sizes are only comparable relative to this.
    """
    return cfg.lambda_tc * 2 * np.log(batch) + cfg.lambda_cc * np.log(2 * batch - 1)


def evaluate_loss(model, X, cfg, seed):
    """Mean loss on X with fixed augmentation noise (comparable across epochs)."""
    gen = torch.Generator().manual_seed(seed)
    model.eval()
    parts = []
    bs, starts = _batches(len(X), cfg.batch_size)
    with torch.no_grad():
        for i in starts:
            parts.append(tstcc_loss(model, X[i:i + bs], cfg, gen)[1])
    out = pd.DataFrame(parts).mean()
    out["chance"] = chance_loss(bs, cfg)
    return out


def train_tstcc(windows, cfg=TSTCCConfig(), seed=0, val_windows=None, verbose=False):
    """Train on (N, window, C) windows. Returns (model in eval mode, per-epoch history)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    X = torch.as_tensor(windows, dtype=torch.float32)
    Xv = None if val_windows is None else torch.as_tensor(val_windows, dtype=torch.float32)
    model = TSTCC(X.shape[2], cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(0.9, 0.99),
                           weight_decay=cfg.weight_decay)
    bs, starts = _batches(len(X), cfg.batch_size)

    history = []
    n_epochs = max(cfg.epochs, -(-cfg.min_steps // len(starts)))
    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(len(X), generator=gen)
        parts = []
        for i in starts:
            loss, p = tstcc_loss(model, X[perm[i:i + bs]], cfg, gen)
            opt.zero_grad()
            loss.backward()
            opt.step()
            parts.append(p)
        row = {"epoch": epoch + 1, **pd.DataFrame(parts).mean().to_dict(),
               "chance": chance_loss(bs, cfg)}
        if Xv is not None and len(Xv) >= 2:
            row.update(evaluate_loss(model, Xv, cfg, seed + 1).add_prefix("val_").to_dict())
        history.append(row)
        if verbose:
            print("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in row.items()))
    model.eval()
    return model, pd.DataFrame(history)


def embed(model, windows) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        return model.embed(torch.as_tensor(windows, dtype=torch.float32)).numpy().astype(float)


def collapse_report(emb: np.ndarray) -> dict:
    """Per-dimension variance and effective rank of an (N, E) embedding matrix.

    Complete collapse: every window maps to (nearly) the same point -> all
    variances ~ 0. Dimensional collapse: embeddings live on a line or plane ->
    some variances ~ 0 and effective rank well below E. Effective rank is
    exp(entropy of the normalized covariance eigenvalues), in [1, E].
    """
    var = emb.var(axis=0)
    eig = np.clip(np.linalg.eigvalsh(np.cov(emb.T)), 0, None)
    p = eig / eig.sum() if eig.sum() > 0 else np.full_like(eig, 1 / len(eig))
    p = p[p > 0]
    out = {f"var_e{i}": float(v) for i, v in enumerate(var)}
    out.update(min_var=float(var.min()), max_var=float(var.max()),
               eff_rank=float(np.exp(-(p * np.log(p)).sum())),
               collapsed=bool(var.min() < 1e-6))
    return out


# ------------------------------------------------------------- returns -> embedding

class TSTCCEncoder:
    """Fit on a training window of simple returns; map any return history to 4-D embeddings.

    Standardization statistics and network weights come from the training
    window only. transform() is causal: the embedding dated t uses features from
    the 30 days ending at t and nothing after.
    """

    def __init__(self, cfg: TSTCCConfig = TSTCCConfig(), seed=0):
        self.cfg = cfg
        self.seed = seed

    def fit(self, simple_returns: pd.DataFrame, verbose=False):
        feats = make_features(simple_returns)
        self.columns = list(feats.columns)
        self.mean_ = feats.mean().to_numpy()
        self.std_ = feats.std(ddof=0).to_numpy()
        W, _ = self.windows(feats)
        self.model, self.history_ = train_tstcc(W, self.cfg, self.seed, verbose=verbose)
        self.train_embedding_ = self.embed_features(feats)
        self.diagnostics_ = collapse_report(self.train_embedding_.to_numpy())
        return self

    def windows(self, feats: pd.DataFrame):
        Z = ((feats[self.columns].to_numpy() - self.mean_) / self.std_).astype(np.float32)
        if len(Z) < self.cfg.window:
            return np.empty((0, self.cfg.window, Z.shape[1]), np.float32), feats.index[:0]
        return make_windows(Z, self.cfg.window), feats.index[self.cfg.window - 1:]

    def embed_features(self, feats: pd.DataFrame) -> pd.DataFrame:
        W, idx = self.windows(feats)
        return pd.DataFrame(embed(self.model, W), index=idx,
                            columns=[f"e{i}" for i in range(self.cfg.embed_dim)])

    def transform(self, simple_returns: pd.DataFrame) -> pd.DataFrame:
        return self.embed_features(make_features(simple_returns))


# --------------------------------------------------------------- fold-1 check (CLI)

def load_first_fold():
    import duckdb
    from account_simulator import load_simple_returns
    from splitter import DB_PATH, calendar, get_folds

    con = duckdb.connect(str(DB_PATH))
    calendar(con)
    returns = load_simple_returns(con)
    fold = get_folds(con)[0]
    con.close()
    return returns, fold


def first_fold_check(val_frac=0.15, cfg=TSTCCConfig(), seed=0, returns=None, fold=None):
    """Train on fold 1's training window only; report loss curve and collapse stats.

    The last `val_frac` of the training window is held out: its windows are
    built only from days after the fit period, so no day's features sit in both
    sets (scaler and weights see only the fit period). This shows whether the
    loss also falls on unseen windows. The test year is never touched.
    """
    if returns is None:
        returns, fold = load_first_fold()
    train = returns.loc[pd.Timestamp(fold["train_start"]):pd.Timestamp(fold["train_end"])]

    enc = TSTCCEncoder(cfg, seed)
    feats = make_features(train)
    enc.columns = list(feats.columns)
    n_fit = int(len(feats) * (1 - val_frac))
    fit_feats = feats.iloc[:n_fit]
    enc.mean_, enc.std_ = fit_feats.mean().to_numpy(), fit_feats.std(ddof=0).to_numpy()
    W_fit, _ = enc.windows(fit_feats)
    W_val, _ = enc.windows(feats.iloc[n_fit:])
    print(f"fold {fold['year']}: train {fold['train_start']} -> {fold['train_end']}, "
          f"{len(W_fit)} train windows, {len(W_val)} held-out windows, "
          f"TCN receptive field {TCN(10, cfg.hidden, cfg.kernel_size, cfg.dilations).receptive_field}")
    enc.model, hist = train_tstcc(W_fit, cfg, seed, val_windows=W_val, verbose=True)
    emb = enc.embed_features(feats)
    report = collapse_report(emb.to_numpy())
    return fold, train, hist, emb, report


def plot_first_fold(hist, emb, report, train, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import metrics
    from backtest import INK, INK_2, SURFACE, style

    fig, (ax_l, ax_dd, ax_e) = plt.subplots(3, 1, figsize=(11, 9),
                                            gridspec_kw={"height_ratios": [1.6, 0.8, 1.6]},
                                            facecolor=SURFACE)
    for ax in (ax_l, ax_dd, ax_e):
        style(ax)
    ax_l.plot(hist["epoch"], hist["loss"] / hist["chance"], color="#2a78d6", linewidth=2,
              label="Train")
    ax_l.plot(hist["epoch"], hist["val_loss"] / hist["val_chance"], color="#eb6834", linewidth=2,
              label="Held-out (last 15% of train window)")
    ax_l.axhline(1.0, color=INK_2, linewidth=0.8, linestyle="--")
    ax_l.annotate("chance level", (hist["epoch"].iloc[-1], 1.0), xytext=(0, 4),
                  textcoords="offset points", ha="right", va="bottom", fontsize=8, color=INK_2)
    ax_l.set_xlabel("Epoch", color=INK_2, fontsize=9)
    ax_l.set_ylabel("Loss / chance-level loss", color=INK_2, fontsize=9)
    ax_l.legend(frameon=False, fontsize=9, labelcolor=INK)
    ax_l.set_title("Phase 4 fold-1 check: TS-TCC loss by epoch, and the learned 4-D embedding",
                   loc="left", color=INK, fontsize=11)

    spy_dd = metrics.drawdown((1 + train["SPY"].loc[emb.index[0]:]).cumprod()) * 100
    ax_dd.plot(spy_dd.index, spy_dd, color=INK_2, linewidth=1.0)
    ax_dd.set_ylabel("SPY drawdown (%)", color=INK_2, fontsize=9)

    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    z = (emb - emb.mean()) / emb.std()
    for i, col in enumerate(emb.columns):
        ax_e.plot(z.index, z[col], color=colors[i], linewidth=1.2,
                  label=f"{col} (var {report[f'var_{col}']:.3g})")
    ax_e.set_ylabel("Embedding (z-scored)", color=INK_2, fontsize=9)
    ax_e.legend(frameon=False, fontsize=9, labelcolor=INK, ncol=4, loc="lower left",
                bbox_to_anchor=(0, 1.0))
    ax_e.sharex(ax_dd)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    fold, train, hist, emb, report = first_fold_check()
    first, last = hist.iloc[0], hist.iloc[-1]
    print(f"\ntrain loss {first['loss']:.4f} -> {last['loss']:.4f} (chance {last['chance']:.2f})   "
          f"held-out loss {first['val_loss']:.4f} -> {last['val_loss']:.4f} "
          f"(chance {last['val_chance']:.2f})")
    print("embedding variance per dim:",
          ", ".join(f"{report[f'var_e{i}']:.4g}" for i in range(emb.shape[1])),
          f"| effective rank {report['eff_rank']:.2f} / {emb.shape[1]}",
          "| COLLAPSED" if report["collapsed"] else "| not collapsed")
    (root / "results").mkdir(exist_ok=True)
    hist.to_csv(root / "results" / "phase4_fold1_training.csv", index=False)
    plot_first_fold(hist, emb, report, train, root / "results" / "phase4_fold1_training.png")
    print(f"saved results/phase4_fold1_training.png and .csv")
