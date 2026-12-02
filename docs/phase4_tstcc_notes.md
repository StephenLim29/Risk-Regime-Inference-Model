# Phase 4 notes: TS-TCC, InfoNCE, and the TCN

Companion to `src/tcn.py` and `src/tstcc.py`. These are study notes to read alongside
the papers, not a substitute for them.

## 1. TS-TCC (Eldele et al., IJCAI 2021)

"Time-Series Representation Learning via Temporal and Contextual Contrasting."
Learns an encoder from unlabeled windows by making two augmented views of each
window agree.

**Augmentations, the part to read closely.** The two views are deliberately
asymmetric:

| View | Transform | What it keeps | What it destroys |
|---|---|---|---|
| weak | jitter-and-scale: `x * (1 + s) + eps` | temporal shape | small amplitude detail |
| strong | permutation-and-jitter: split into random segments, shuffle, add noise | segment-level statistics | global temporal order |

The asymmetry matters because the strong view's temporal order is scrambled.
Predicting the weak view's future from the strong view's context can't be done
by local pattern copying. The encoder has to capture something about the
window that survives reshuffling (for us, volatility level and co-movement,
which is what a regime is).

Questions to answer while reading:
- Why does the paper use *cross-view* prediction (strong context -> weak future)
  instead of predicting a view's own future?
- Which of our features survive the strong augmentation? Returns are close to
  exchangeable within a regime, but log rv30 is a smooth 30-day average, so
  permuting it creates jumps that never occur in real data. Is that a useful
  invariance or noise?

**Temporal contrasting module.** Encoder outputs `z_1..z_T`. An autoregressive
model (a Transformer in the paper, a GRU here) summarizes `z_1..z_t` into a context
`c_t`. For each horizon `k = 1..K`, a linear map `W_k` scores
`f_k = exp(W_k(c_t)' z_{t+k})`. The loss is InfoNCE: the positive is the other
view's `z_{t+k}` from the same sample, and the negatives are `z_{t+k}` from the
other samples in the batch. This is CPC (Oord et al. 2018) with the cross-view twist.

**Contextual contrasting.** NT-Xent (SimCLR) on projected contexts. The two views
of a window are positives, and the other `2B - 2` views in the batch are negatives.
Total `L = λ1 (L_TC^s + L_TC^w) + λ2 L_CC`, with the paper's `λ1 = 1`, `λ2 = 0.7`, `τ = 0.2`.

**Where this implementation differs, and why:**
- GRU instead of a Transformer as the autoregressive model: causal by construction,
  far cheaper on CPU, and enough for 30 steps.
- TCN encoder instead of the paper's 3-block CNN, as Phase 4 requires.
- A **4-D bottleneck**: `c_t = Linear(GRU_t)` is 4-dimensional, and it is both
  what the TC heads read and the downstream embedding. The CC projection head
  maps 4 -> 32 -> 32 (SimCLR style: contrast after the projector, use before it).
- CC uses the context at the last step (the embedding we actually use), while TC
  uses a random step `t`.
- Batch 256 (paper 128) and lr 1e-3 (paper 3e-4), chosen on a held-out slice
  *inside* fold 1's training window (see README).

## 2. InfoNCE as a lower bound on mutual information

Setup: a context `c` and one positive `x+ ~ p(x|c)` hidden among `N - 1`
negatives `x_j ~ p(x)`. A critic `f(x, c) > 0` scores each candidate, and InfoNCE
is the cross-entropy of picking the positive:

    L_N = -E[ log  f(x+, c) / sum_{j=1..N} f(x_j, c) ]

**The bound** (Oord et al. 2018; Poole et al. 2019):

    I(X; C) >= log N - L_N

Sketch: the critic that minimizes `L_N` is `f*(x, c) ∝ p(x|c) / p(x)`, the
density ratio. Plugging it in:

    L_N* = E log[ 1 + (p(x+)/p(x+|c)) * sum_{neg} p(x_j|c)/p(x_j) ]
         ≈ E log[ 1 + (N - 1) p(x+)/p(x+|c) ]      (the sum averages to N - 1)
         >= E log[ N p(x+)/p(x+|c) ]  =  log N - I(X; C)

The last step needs `p(x+|c) >= p(x+)`, so this is Oord et al.'s heuristic
version; Poole et al. (2019, "On Variational Bounds of Mutual Information")
prove `log N - L_N <= I` rigorously for *any* critic. A worse critic only
loosens the bound.

Consequences:
- **The bound saturates at log N.** With batch B, TC can certify at most
  `log B` nats per direction. The bound can't distinguish an encoder with 6 nats of
  information from one with 60. That is one reason contrastive methods like big
  batches.
- **Chance level is log N.** An encoder that has learned nothing gives a uniform
  softmax, so `L_N = log N`. That's why `src/tstcc.py` reports `loss / chance`
  (`chance_loss`): train and held-out batches have different sizes, so raw
  losses aren't comparable.
- A tighter MI bound doesn't automatically give a better representation
  (Tschannen et al. 2020, "On Mutual Information Maximization for Representation
  Learning"). The augmentations and architecture decide *which* information is
  kept. The bound only says some is.

## 3. What temperature τ does

NT-Xent scores `sim(u, v) / τ` with cosine similarity in [-1, 1].

- **Hard-negative weighting.** The gradient pushes each negative away in
  proportion to its softmax weight `∝ exp(sim_j / τ)`. Small τ makes that softmax
  peaky, so nearly all of the push goes to the most similar (hardest) negatives.
  Large τ spreads it evenly over all negatives (Wang & Liu 2021, "Understanding
  the Behaviour of Contrastive Loss").
- **Uniformity vs tolerance.** Small τ spreads embeddings more uniformly over the
  sphere but punishes semantically similar pairs that happen to be negatives.
  Large τ tolerates them but gives a weaker, more clustered geometry.
- **It caps the loss.** The logit gap can be at most `2/τ`. Even perfectly
  separated views (cos = 1 for the partner, 0 for the rest) score
  `log(1 + (2B - 2) e^{-1/τ})`, which is 0.18 at B = 16, τ = 0.2 and 2.49 at τ = 1.
  `tests/test_tstcc.py` checks this formula.

**Why τ matters for this project specifically.** Sliding windows with stride 1
overlap by 29 of 30 days, so a batch often contains near-duplicate windows that
NT-Xent treats as negatives (false negatives). A small τ pushes hardest on exactly
those pairs. If embeddings look noisy day to day, raising τ (or sampling batches so
neighbors don't co-occur) is the first thing to try.

## 4. Receptive field of the TCN, by hand

A causal conv with kernel `k` and dilation `d` reaches `(k - 1) d` steps further
back. Each residual block has two convs at the same dilation, so it adds `2 (k - 1) d`:

    RF = 1 + 2 (k - 1) * sum(d)

| k | dilations | RF | covers 30 days? |
|---|---|---|---|
| 2 | 1, 2, 4 | 1 + 2·1·7 = 15 | no |
| 3 | 1, 2, 4 | 1 + 2·2·7 = 29 | no, misses day 1 |
| **2** | **1, 2, 4, 8** | **1 + 2·1·15 = 31** | **yes (used)** |
| 3 | 1, 2, 4, 8 | 1 + 2·2·15 = 61 | yes, but half the field is left padding |

`tests/test_tstcc.py` checks the formula against the actual gradient support of
the last output step, and checks that no output depends on a future input.
(The GRU on top sees the whole window anyway. The RF matters for what each
per-step `z_t` can encode, and so for what temporal contrasting can predict.)

## 5. Why full-sample encoder training is lookahead

The encoder has no labels, but its weights (and the z-score statistics) are
still fit to data. Train it on 2007-2026 and the 2011 embedding is computed by a
network that has seen 2020: what counts as "unusual volatility" or a "typical
correlation pattern" is calibrated on the future. The HMM states built on top
inherit that. `TSTCCRegimeERC` only ever receives the fold's `train_returns`,
either retraining each fold (`retrain="each_fold"`) or training once on fold 1
and freezing (`"freeze_after_first"`). The test `test_tstcc_erc_walk_forward_is_valid_and_causal`
shocks data after a cutoff and checks that earlier weights don't move.
