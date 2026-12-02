The Risk Regime Inference Model is designed to predict regimes using 1D TCNs, Gausian HMMs, and self-supervised learning.  Regimes are unable to be directly observed and are therefore regarded as latent states.  

Need to inspect USO around April 2020 because of negative WTI futures and fund resatructuring.  Because this falls within testing data, I will return to consider it later

Design choices:
- k-folds cross-validation 
    - N_min will be from start to end of 2010 to include housing crisis
    - s will be annual refits, making 16 years of folds

- Start with equal weight target weights, switch to regime risk parity
    - rebalance on end of month schedule
    
Papers to read:
López de Prado (2018), Advances in Financial Machine Learning, Ch. 7 (purged k-fold CV, embargo)

## Phase 2: backtest harness + benchmarks

Run order: `python src/importdata.py` -> `python src/buildb.py` -> `python src/backtest.py`. Tests: `python -m pytest tests`.

- `src/splitter.py`: walk-forward folds (expanding train window from 2007-06-13, annual step, first test year 2011). `get_folds()` asserts every fold is causal.
- `src/account_simulator.py`: weights decided at the close of t earn returns from t+1; weights drift between month-end rebalances; turnover = sum |w_t - w_t^-| against the drifted weights; cost = bps x turnover, charged at the rebalance close. Starts in cash, so the first rebalance pays the buy-in.
- `src/erc.py`: ERC via the convex log-barrier formulation solved by cyclical coordinate descent (RC_i = w_i (Sigma w)_i equalized).
- `src/strategies.py`: `fit(train_returns)` once per fold + `weights(history_up_to_t)` per rebalance. 60/40, equal weight, and static risk parity (ERC on a trailing 252-day sample covariance). Phase 3/4 models subclass `CovarianceERC` and override `covariance()`.
- `src/metrics.py`: CAGR, vol, Sharpe (rf = 0), max drawdown, Calmar, annual turnover.
- Outputs: `results/benchmarks.png`, `results/benchmarks_metrics.csv`, and DuckDB tables `target_weights`, `backtest_daily`, `backtest_metrics`.

## Phase 3: Gaussian HMM regime model (ablation baseline)

- `src/hmm_regime.py`: features are daily log return + log(rv30) per asset (10-dim), z-scored on the training window. Full-covariance `GaussianHMM` (hmmlearn), best of 5 EM restarts, refit once per fold.
- Regime covariance: `Sigma_hat_t = sum_k gamma_{t,k} Sigma_k`, where `Sigma_k` is the un-standardized, annualized return block of state k's emission covariance and `gamma_t` comes from our own forward filter (`forward_filter`), never hmmlearn's `predict_proba` (which is forward-backward smoothed and leaks future data).
- Label switching: after every refit states are sorted by average return variance, so state 0 = calm, state K-1 = stress across all folds. The covariance mix itself is permutation-invariant.
- `HMMRegimeERC` in `src/strategies.py` (K = 2 and 3) runs through the same walk-forward harness. Out-of-sample filtered probabilities are saved to DuckDB `hmm_regimes`.
- Outputs: `results/phase3_hmm.png`, `results/phase3_regimes.png`, `results/phase3_metrics.csv`. Tests: `tests/test_hmm.py`.

## Phase 4: TS-TCC encoder -> 4-D embeddings -> Phase 3 pipeline

Fold-1 check: `python src/tstcc.py`. Full run: `python src/backtest.py` (~20 min on CPU; trains one encoder per fold). Redraw plots only: `python src/backtest.py --plots-only`. Reading notes (TS-TCC augmentations and temporal contrasting, InfoNCE as an MI bound, temperature, receptive field): `docs/phase4_tstcc_notes.md`.

- `src/tcn.py`: dilated causal TCN, kernel 2, dilations 1/2/4/8, two convs per residual block, channel dropout. Receptive field by hand: `1 + 2(k-1)·Σd = 1 + 2·1·15 = 31 ≥ 30`, so it covers the window. (k = 3 with dilations 1/2/4 gives 29, one day short.) Tests check the formula against the actual gradient support and that no output depends on a future input.
- `src/tstcc.py`: windows are `(30 × 10)` tensors (5 log returns + 5 log rv30, z-scored with train-window stats) ending on day t. The model is TCN → causal GRU → **4-D linear bottleneck** (the embedding), trained with TS-TCC losses: temporal contrasting (each view's context predicts the other view's next 5 encoder steps, InfoNCE against batch negatives) plus contextual NT-Xent (τ = 0.2) on projected final contexts. Weak view = jitter + scale; strong view = segment permutation + jitter. Deviations from the paper: a GRU instead of a Transformer as the autoregressive model, and lr/batch size tuned on fold 1 (below).
- `RegimeHMM.fit(features, returns=...)`: the HMM now sees the embeddings, which contain no returns, so each state's return covariance is the posterior-weighted covariance of training-window log returns. That is exactly the EM M-step formula behind the Phase 3 emission block, so Phase 3 and Phase 4 differ only in the HMM's input features. Same filtered γ, same calm → stress relabelling, same ERC.
- `TSTCCRegimeERC` in `src/strategies.py`: `tstcc_erc_k2` / `tstcc_erc_k3` retrain the encoder inside every walk-forward fold. `tstcc_erc_k2_frozen` trains it on fold 1's window only and then refits just the HMM each year. Encoders are cached per fold and shared across the three, so each fold trains one encoder. **The encoder never sees data after the fold's train end.** Full-sample training would be lookahead even though the encoder is self-supervised. A test shocks data after a cutoff and checks earlier weights don't move.
- Fold-1 tuning, done inside the training window only: the last 15% of fold 1's train window was held out. At the paper's lr 3e-4, held-out loss barely moved; lr 1e-3 with at least 300 optimizer steps (batch 256) reached held-out loss 0.83× chance with no collapse, and longer training started to overfit. Losses are reported relative to chance (`log N` per InfoNCE term) because batch sizes differ.
- Outputs: `results/phase4_fold1_training.png/.csv`, `results/phase4_tstcc.png`, `results/phase4_regimes.png`, `results/phase4_metrics.csv`, `results/phase4_encoders.csv` (per-fold loss, per-dimension embedding variance, effective rank), and DuckDB `tstcc_encoders`. Tests: `tests/test_tstcc.py`.

**Phase 4 results (5 bps, 2011–2026 walk-forward):**

| strategy | Sharpe | CAGR | vol | MaxDD | turnover/yr |
|---|---|---|---|---|---|
| risk_parity | 0.80 | 6.10% | 7.74% | −17.98% | 0.52 |
| hmm_erc_k2 (Phase 3) | 0.81 | 6.18% | 7.77% | −20.72% | 0.84 |
| tstcc_erc_k2 | 0.69 | 5.36% | 8.00% | −20.39% | 0.72 |
| tstcc_erc_k3 | 0.71 | 5.51% | 7.96% | −20.43% | 0.93 |
| tstcc_erc_k2_frozen | 0.72 | 5.54% | 7.96% | −20.42% | 0.82 |

The TS-TCC embeddings do **not** beat the Phase 3 raw-feature HMM baseline (Sharpe 0.69–0.72 vs 0.81) or static risk parity. Every per-fold encoder trained cleanly: final loss 0.48–0.62× chance, minimum per-dimension variance ≥ 0.43, effective rank 2.5–3.2 of 4, no collapse. The regimes are persistent and line up with known stress periods. So the shortfall is in what the embedding captures for covariance forecasting, not a training failure. Freezing after fold 1 is about as good as retraining yearly.
