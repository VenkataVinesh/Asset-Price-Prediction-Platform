"""Positive and negative control tests for walk-forward ARIMA vs naive evaluation.

All price series in this file are simulated (synthetic) with fixed RNG seeds.
LSTM is omitted so the control suite stays fast.

Pre-registered design (chosen before running the controls):
- Series length N = 500 with TRAIN_FRAC = 0.8 from evaluate.py (400 train, 100 test).
- Number of seeds K = 10 per control (disjoint fixed seeds: 0..9 and 100..109).
- Negative control: additive Gaussian random walk P_t = P_{t-1} + eps_t
  (P_0 = 200, sigma = 1). Naive (P_{t-1}) is Bayes-optimal for both MAE and RMSE.
  When AIC selects an overparameterized ARIMA(p, 1, q) with k <= 4 extra parameters
  on 400 training points, the spurious adjustment has variance roughly k / 400
  (up to ~0.01-0.02 sigma^2 even after AIC selection conditioning). Over 100 test
  points, the single-seed standard error of (arima_error / naive_error) is roughly
  0.01-0.015, so the standard error of the 10-seed mean is <= 0.005 (0.5%).
  Requiring the 10-seed mean MAE and RMSE ratios to stay >= 0.98 puts the bar
  roughly 4 standard errors below 1.00 (no meaningful advantage > 2%), while an
  upper bound of 1.05 checks that ARIMA does not diverge on a random walk.
- Positive control: strongly mean-reverting stationary AR(1),
  P_t = mu + phi * (P_{t-1} - mu) + eps_t (mu = 100, phi = 0.3, sigma = 1,
  half-life ~0.58 steps, P_0 drawn from the stationary distribution).
  Differencing gives (1 - phi*L) dP_t = (1 - L) eps_t, a boundary ARIMA(1, 1, 1),
  so ARIMA(p, 1, q) with p, q <= 2 contains a suitable model. Naive has
  RMSE = sqrt(2 / (1 + phi)) * sigma = 1.240 * sigma versus 1.000 * sigma for the
  optimal predictor, a theoretical ratio of sqrt((1 + phi) / 2) = 0.806 (~19.4%
  reduction in both MAE and RMSE). With a single-seed ratio SE of roughly 0.045-0.05
  over 100 test points (10-seed mean SE ~ 0.016), requiring a 10-seed mean ratio
  <= 0.90 (at least 10% error reduction) sits more than 5 standard errors from both
  the naive baseline (1.00) and the theoretical optimum (0.806), and ARIMA should
  beat naive on every individual seed.
"""
from __future__ import annotations

import numpy as np

from evaluate import TRAIN_FRAC, metrics
from models import arima_model

SERIES_LEN = 500
RW_SEEDS = tuple(range(10))
MR_SEEDS = tuple(range(100, 110))


def _simulated_random_walk(seed: int, n: int = SERIES_LEN, start: float = 200.0, sigma: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, sigma, n - 1)
    return start + np.concatenate([[0.0], np.cumsum(steps)])


def _simulated_mean_reverting(
    seed: int, n: int = SERIES_LEN, mu: float = 100.0, phi: float = 0.3, sigma: float = 1.0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    prices = np.empty(n, dtype=float)
    prices[0] = rng.normal(mu, sigma / np.sqrt(1.0 - phi**2))
    eps = rng.normal(0.0, sigma, n - 1)
    for t in range(1, n):
        prices[t] = mu + phi * (prices[t - 1] - mu) + eps[t - 1]
    return prices


def _walk_forward_arima_vs_naive(prices: np.ndarray) -> tuple[dict, dict, tuple[int, int, int]]:
    train_end = int(len(prices) * TRAIN_FRAC)
    idx = np.arange(train_end, len(prices))
    actual, prev = prices[idx], prices[idx - 1]
    order = arima_model.select_order(prices[:train_end])
    arima_pred = arima_model.one_step_predictions(prices, train_end, idx, order)
    naive_pred = prev.copy()
    return metrics(arima_pred, actual, prev), metrics(naive_pred, actual, prev), order


def test_random_walk_arima_has_no_meaningful_advantage_over_naive():
    mae_ratios = []
    rmse_ratios = []
    for seed in RW_SEEDS:
        prices = _simulated_random_walk(seed)
        assert (prices > 0).all()
        arima_m, naive_m, _ = _walk_forward_arima_vs_naive(prices)
        mae_ratios.append(arima_m["mae"] / naive_m["mae"])
        rmse_ratios.append(arima_m["rmse"] / naive_m["rmse"])

    mean_mae_ratio = float(np.mean(mae_ratios))
    mean_rmse_ratio = float(np.mean(rmse_ratios))
    assert 0.98 <= mean_mae_ratio <= 1.05, f"random walk MAE ratio={mean_mae_ratio:.4f} (per seed: {mae_ratios})"
    assert 0.98 <= mean_rmse_ratio <= 1.05, f"random walk RMSE ratio={mean_rmse_ratio:.4f} (per seed: {rmse_ratios})"


def test_mean_reverting_series_arima_beats_naive():
    mae_ratios = []
    rmse_ratios = []
    orders = []
    for seed in MR_SEEDS:
        prices = _simulated_mean_reverting(seed)
        assert (prices > 0).all()
        arima_m, naive_m, order = _walk_forward_arima_vs_naive(prices)
        mae_ratios.append(arima_m["mae"] / naive_m["mae"])
        rmse_ratios.append(arima_m["rmse"] / naive_m["rmse"])
        orders.append(order)

    mean_mae_ratio = float(np.mean(mae_ratios))
    mean_rmse_ratio = float(np.mean(rmse_ratios))
    assert all(r < 1.0 for r in mae_ratios), f"ARIMA lost MAE on a seed: {mae_ratios}, orders={orders}"
    assert all(r < 1.0 for r in rmse_ratios), f"ARIMA lost RMSE on a seed: {rmse_ratios}, orders={orders}"
    assert mean_mae_ratio <= 0.90, f"mean-reverting MAE ratio={mean_mae_ratio:.4f}, orders={orders}"
    assert mean_rmse_ratio <= 0.90, f"mean-reverting RMSE ratio={mean_rmse_ratio:.4f}, orders={orders}"
