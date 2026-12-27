# Asset Price Prediction Platform

A stacked LSTM and an AIC-selected ARIMA, served by FastAPI behind a React dashboard. Both are
evaluated walk-forward against a naive "tomorrow = today" baseline. The prices are **simulated**
(geometric Brownian motion). The comparison uses fixed simulation seeds for each ticker.

[![CI](https://github.com/VenkataVinesh/Asset-Price-Prediction-Platform/actions/workflows/ci.yml/badge.svg)](https://github.com/VenkataVinesh/Asset-Price-Prediction-Platform/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Dashboard: simulated AAPL history, LSTM forecast with validation-residual band, SIMULATED DATA badge, and walk-forward MAE against naive](docs/dashboard.png)

## Quick start

```bash
git clone https://github.com/VenkataVinesh/Asset-Price-Prediction-Platform.git
cd Asset-Price-Prediction-Platform

# Backend (Python 3.10+). CPU is enough.
cd backend
pip install -r requirements.txt
python evaluate.py                 # walk-forward evaluation, writes results.json and docs/evaluation.png
uvicorn main:app --port 8000       # API docs at http://localhost:8000/docs

# Frontend, in a second terminal
cd frontend && npm install && npm run dev     # http://localhost:5173
```

Or `docker-compose up --build` from the repo root. Tests: `cd backend && pip install -r
requirements-dev.txt && pytest -q`.

## How it works

```mermaid
graph LR
    D["data.py<br/>simulated GBM prices (seeded)"] --> F["utils/data_pipeline.py<br/>causal SMA · EMA · RSI · volatility"]
    F --> L["models/lstm_model.py<br/>LSTM on next log return"]
    D --> A["models/arima_model.py<br/>ARIMA(p,1,q), order by AIC"]
    L --> API["main.py · FastAPI"]
    A --> API
    E["evaluate.py<br/>walk-forward vs naive"] --> R["results.json"] --> API
    API --> UI["React + Recharts dashboard"]
```

- The **LSTM** uses a rolling window of log returns, scaled RSI and volatility to predict
  the next log return. The scaler uses training rows only. A chronological validation split
  selects the epoch and supplies the residual spread for the forecast band.
  Multi-step forecasts are recursive. The API trains and caches the model on first request per ticker.
- **ARIMA** uses AIC to select the order and reports an analytical prediction interval.
  If fitting fails, the API returns an error.
- **Every response** carries `"simulated": true` and a `data_source` string, and the UI shows a
  SIMULATED DATA badge.

## Results

Run `python evaluate.py` from `backend/`. For each ticker and simulation seed, the models
fit on the first 80% of simulated prices. They predict each remaining close using only earlier
prices. Naive predicts the previous close.

For each run, divide each model's mean absolute error (MAE) by naive's MAE on the same
test dates. A ratio below 1 beats naive. The table shows the mean ± population standard
deviation of these ratios across simulation seeds 1, 2, 3, 4 and 5.

| Ticker | Naive | ARIMA | LSTM |
| --- | ---: | ---: | ---: |
| AAPL | 1.0000 ± 0.0000 | 1.0167 ± 0.0243 | 1.0142 ± 0.0132 |
| MSFT | 1.0000 ± 0.0000 | 1.0196 ± 0.0292 | 1.0089 ± 0.0137 |
| BTC-USD | 1.0000 ± 0.0000 | 0.9988 ± 0.0042 | 1.0161 ± 0.0147 |

On average, the LSTM did not beat naive on any ticker. ARIMA did not beat naive on
AAPL or MSFT. It narrowly beat naive on simulated BTC-USD, where the difference
was smaller than the spread across seeds.

The dashboard and chart show the original seed for each ticker. In `results.json`,
`by_seed` contains individual runs and `relative_mae` contains the summary for each ticker.

![Simulated test prices and one-step forecasts for the default seeds](docs/evaluation.png)

## Limitations

- **No real market data.** `data.load_csv()` accepts a `date,close` file, but no real series has
  been evaluated here. Any claim about real prices would need that run first.
- The spread measures variation across simulated price paths. The LSTM training seed stays fixed.
- Recursive multi-step LSTM forecasts reuse the model's own outputs, so their bands assume
  independent errors.

## Project layout

```
backend/
  data.py               simulated prices (+ CSV loader)
  utils/data_pipeline.py   causal indicators
  models/lstm_model.py  LSTMForecaster: fit, one-step, recursive forecast, save/load
  models/arima_model.py AIC order selection, forecast, causal one-step predictions
  evaluate.py           walk-forward evaluation -> results.json, docs/evaluation.png
  main.py               FastAPI: /api/forecast, /api/evaluation, /api/tickers
  tests/                pytest: causality, train-only scaling, AIC, API labelling
frontend/               React + Vite + Recharts dashboard
```

## License

MIT, see [LICENSE](LICENSE).
