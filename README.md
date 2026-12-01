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
