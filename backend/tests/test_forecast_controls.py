"""Positive and negative control tests for walk-forward ARIMA vs naive evaluation.

All price series in this file are simulated (synthetic) with fixed RNG seeds.
Each control runs the production evaluate.evaluate function directly, stubbing
only LSTMForecaster so the test stays fast without duplicating evaluation logic.

Design and tolerance argument:
- Series length N = 500 with evaluate.TRAIN_FRAC = 0.8 (400 train, T = 100
  walk-forward test points) and K = 10 disjoint fixed seeds per control
  (0..9 and 100..109; K * T = 1000 test points per control, reducing sampling
  SE by sqrt(10) ~ 3.16 while keeping runtime low).
- Negative control: Gaussian random walk P_t = P_{t-1} + eps_t (P_0 = 200,
  sigma = 1). Naive (P_{t-1}) is Bayes-optimal for both MAE and RMSE (MSE =
  sigma^2). If ARIMA predicts a past-measurable step delta_t with variance
  tau^2, its per-step MSE difference is delta_t^2 - 2 * delta_t * eps_t, which
  has mean tau^2 >= 0 and martingale variance 4 * tau^2 * sigma^2. By first-order
  expansion of sqrt(1 + dMSE / sigma^2), the K-seed mean RMSE-ratio SE is
  (tau / sigma) / sqrt(K * T); similarly |eps_t - delta_t| - |eps_t| ~
  -sign(eps_t) * delta_t divided by E[|eps_t|] = sqrt(2 / pi) * sigma gives
  MAE-ratio SE = sqrt(pi / 2) * (tau / sigma) / sqrt(K * T). When AIC picks
  (0, 1, 0), tau = 0 and the ratio is 1.0. When AIC overfits k = p + q <= 4
  parameters on 400 training points, MLE variance gives tau^2 / sigma^2 ~
  k / 400 <= 0.01 (tau / sigma <= 0.10); doubling that to tau / sigma = 0.20
  for AIC selection conditioning gives K-seed mean SE <= 0.0063 (RMSE) and
  <= 0.0079 (MAE), with expected ratio <= 1 + 0.20^2 / 2 = 1.02. Requiring the
  10-seed mean MAE and RMSE ratios in [0.98, 1.05] places the lower bound 2.5
  to 3 worst-case SEs below 1.00 (no spurious >2% gain) and catches divergence
  or broken fitting above 1.05.
- Positive control: stationary AR(1), P_t = mu + phi * (P_{t-1} - mu) + eps_t
  (mu = 100, phi = 0.3, sigma = 1, P_0 drawn from the stationary distribution).
  Naive error is -(1 - phi) * (P_{t-1} - mu) + eps_t with variance
  (2 / (1 + phi)) * sigma^2 (RMSE = 1.240 * sigma vs 1.000 * sigma optimal).
  Because both errors are zero-mean Gaussian, the theoretical optimal-to-naive
  ratio for both MAE and RMSE is r* = sqrt((1 + phi) / 2) = 0.806 (~19.4%
  error reduction). Differencing gives (1 - phi * L) dP_t = (1 - L) eps_t, a
  boundary ARIMA(1, 1, 1) inside select_order's (p, 1, q) grid (p, q <= 2).
  Over K * T = 1000 test points, even an uncorrelated-error benchmark gives
  RMSE-ratio SE <= r* / sqrt(1000) = 0.025 (and the delta-method SE accounting
  for shared eps_t is ~0.010 for the 10-seed mean, ~0.030 per seed). Requiring
  the 10-seed mean MAE and RMSE ratios <= 0.90 (at least 10% error reduction)
  sits roughly midway between 1.00 and 0.806, far from naive while leaving
  ~9.4 percentage points of headroom above 0.806 for finite-sample estimation
  and the boundary MA(1) root. We check the 10-seed mean rather than requiring
  ARIMA to win every individual seed, because single-seed noise is sqrt(10)x
  larger and per-seed AIC selection can occasionally underperform.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import evaluate as evaluate_mod

SERIES_LEN = 500
RW_SEEDS = tuple(range(10))
MR_SEEDS = tuple(range(100, 110))


class _StubLSTM:
    def __init__(self, *args, **kwargs):
        pass

    def fit(self, close: np.ndarray, train_end: int | None = None):
        return self

    def one_step_predictions(self, close: np.ndarray, idx: np.ndarray) -> np.ndarray:
        return close[idx - 1].copy()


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


def _evaluate_arima_vs_naive(monkeypatch, prices: np.ndarray) -> dict:
    df = pd.DataFrame({"close": prices})
    monkeypatch.setattr(evaluate_mod, "simulated_prices", lambda _ticker: df)
    monkeypatch.setattr(evaluate_mod, "LSTMForecaster", _StubLSTM)
    res, _ = evaluate_mod.evaluate("SIMULATED")
    return res


def test_random_walk_arima_has_no_meaningful_advantage_over_naive(monkeypatch):
    expected_test_points = SERIES_LEN - int(SERIES_LEN * evaluate_mod.TRAIN_FRAC)
    mae_ratios = []
    rmse_ratios = []
    for seed in RW_SEEDS:
        prices = _simulated_random_walk(seed)
        assert (prices > 0).all()
        res = _evaluate_arima_vs_naive(monkeypatch, prices)
        assert res["test_points"] == expected_test_points
        mae_ratios.append(res["arima"]["mae"] / res["naive"]["mae"])
        rmse_ratios.append(res["arima"]["rmse"] / res["naive"]["rmse"])

    mean_mae_ratio = float(np.mean(mae_ratios))
    mean_rmse_ratio = float(np.mean(rmse_ratios))
    assert 0.98 <= mean_mae_ratio <= 1.05, f"random walk MAE ratio={mean_mae_ratio:.4f} (per seed: {mae_ratios})"
    assert 0.98 <= mean_rmse_ratio <= 1.05, f"random walk RMSE ratio={mean_rmse_ratio:.4f} (per seed: {rmse_ratios})"


def test_mean_reverting_series_arima_beats_naive(monkeypatch):
    expected_test_points = SERIES_LEN - int(SERIES_LEN * evaluate_mod.TRAIN_FRAC)
    mae_ratios = []
    rmse_ratios = []
    orders = []
    for seed in MR_SEEDS:
        prices = _simulated_mean_reverting(seed)
        assert (prices > 0).all()
        res = _evaluate_arima_vs_naive(monkeypatch, prices)
        assert res["test_points"] == expected_test_points
        mae_ratios.append(res["arima"]["mae"] / res["naive"]["mae"])
        rmse_ratios.append(res["arima"]["rmse"] / res["naive"]["rmse"])
        orders.append(tuple(res["arima"]["order"]))

    mean_mae_ratio = float(np.mean(mae_ratios))
    mean_rmse_ratio = float(np.mean(rmse_ratios))
    assert mean_mae_ratio <= 0.90, f"mean-reverting MAE ratio={mean_mae_ratio:.4f}, orders={orders}"
    assert mean_rmse_ratio <= 0.90, f"mean-reverting RMSE ratio={mean_rmse_ratio:.4f}, orders={orders}"
