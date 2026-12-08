# StockVision AI — PSX Forecasting & Trend Analysis
**Muhammad Ameer Hamza (2022-GU-1657), BS IT, Ghazi University, D.G. Khan — Final Year Project**

Forecasts next-session PSX returns/direction and shows each forecast with its recent
performance on unseen data plus an Evidence Gate status: SUPPORTED / CAUTIOUS /
INSUFFICIENT EVIDENCE. Educational tool — not financial advice.

## Quick start
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/run_pipeline.py --download   # data + train + evaluate (one command)
.venv/bin/pytest tests/ -q                            # unit + integration tests
.venv/bin/uvicorn stockvision.api.app:app --app-dir src --port 8000   # API + dashboard at /app
```
Or open `frontend/index.html` directly — it reads `results/experiment_results.json`.

## Method (viva summary)
- Data: Yahoo Finance PSX (.KA) adjusted OHLCV (cross-checked vs official PSX DPS portal), audited + SHA-256 hashed.
- Features: causal only — lagged returns, MA ratios, RSI(14), volatility, range, volume (see features/engineer.py).
- Split: chronological 60/15/5/20 by date across all symbols. No shuffling. Test touched once.
- Models (final, pruned to the best performers): Persistence baseline, Random Forest (production
  winner, x0.25 shrinkage), XGBoost, LightGBM (best direction classifier), Stacking ensemble
  (zoo's best regressor). A 32-model benchmark + LSTM were evaluated first — see
  reports/MODEL_ZOO_REPORT.md — and the rest were removed to keep the code easy to read.
  Winner chosen on validation only; small validation-only tuning cycle; calibrated 90% interval.
- Reporting: MAE/RMSE, skill vs persistence, direction + balanced accuracy, Brier, interval coverage,
  per-symbol results, Evidence-Gate ablation, 5-fold walk-forward bulk test on unseen data.

## Layout
`docs/` SRS + design · `src/stockvision/` OOP packages (data/features/models/reliability/pipeline/api) ·
`frontend/` HTML/CSS/JS · `tests/` pytest · `scripts/` entry points · `results/` metrics + manifest ·
`reports/` final evaluation report · `data/` raw/processed snapshots · `models_saved/` winner model.
