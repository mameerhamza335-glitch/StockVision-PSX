# StockVision AI — Software Requirements Specification (SRS)
Student: Muhammad Ameer Hamza (2022-GU-1657), BS IT, Ghazi University, D.G. Khan
Version: 1.0 | Basis: Approved FYP Proposal + Technical Blueprint + Viva Handbook

## 1. Purpose
Web platform that forecasts next-session PSX share movement and — uniquely — shows
how well that same model performed recently on *unseen* data, with an explicit
reliability status. For learning/analysis only. Not trading, not guaranteed advice.

## 2. Functional Requirements
- FR1: Download & audit daily OHLCV for 10-12 liquid, multi-sector PSX symbols.
- FR2: Validate data: duplicates, non-positive prices, high<low, negative volume, gaps.
- FR3: Build causal features only (no future data): lagged returns, MA ratios, RSI(14),
  rolling volatility, range, volume/turnover.
- FR4: Targets: primary = next-session log return ln(Pt+1/Pt); secondary = direction (up=1).
- FR5: Chronological split by date: 60% train / 15% validation / 5% calibration / 20% final test.
  Random shuffling is forbidden and the pipeline must refuse it.
- FR6: Train & compare: Persistence (baseline), Ridge, Logistic, Random Forest,
  XGBoost, LightGBM, ExtraTrees, HistGradientBoosting. Optional LSTM only if it beats trees.
  [Final codebase note: after a 32-model benchmark + LSTM evaluation (reports/MODEL_ZOO_REPORT.md),
  only the best performers were kept — Persistence, Random Forest, XGBoost, LightGBM, Stacking.]
- FR7: Select winner on VALIDATION only. Final test is touched once, after freezing.
- FR8: Calibrate: rolling residual 90% interval + direction probability (Brier score).
- FR9: Evidence Gate: SUPPORTED / CAUTIOUS / INSUFFICIENT_EVIDENCE from data freshness,
  recent skill vs persistence, regime support, interval width. Withheld forecasts still
  counted in coverage reporting (anti-gaming rule).
- FR10: Dashboard (HTML/CSS/JS): symbol search, history chart, forecast card, reliability
  badge + reasons, model comparison table, per-symbol performance, backtest evidence.
- FR11: REST API (FastAPI): /health, /api/v1/symbols, /history, /forecast, /performance, /models.
- FR12: Reproducibility: fixed seed (42), dataset SHA-256 hash, experiment manifest JSON.

## 3. Non-Functional Requirements
- Clean OOP, layered architecture, type hints, docstrings, no notebook-style messy code.
- All experiments reproducible from `python scripts/run_pipeline.py`.
- Honest reporting: no accuracy claimed before measurement; negative results reported.
- Tests: unit (validation, leakage, features, gate, metrics) + integration (API, pipeline).

## 4. Evaluation Metrics
MAE & RMSE (log return and PKR price), Skill vs Persistence = 1 - MAE_model/MAE_persistence,
Direction Accuracy, Balanced Accuracy, Macro F1, Brier Score, 90% Interval Coverage & Width,
Selective Risk & Coverage (gate ablation A/B/C/D/E per blueprint §10.1).

## 5. Data Sources (evaluated, see docs/02)
1. Yahoo Finance PSX tickers (`SYMBOL.KA`) — Adj Close available (split/dividend adjusted). PRIMARY.
2. psxdata (PyPI) — scrapes official PSX DPS portal dps.psx.com.pk. CROSS-CHECK / FALLBACK.
3. Official PSX DPS portal — reference source, manual verification.
Longest clean history that improves out-of-sample results will be used (5y/10y/max tested).
