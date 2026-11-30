# StockVision AI — Design & SDLC Plan

## Architecture (layered, OOP)
```
frontend/ (HTML/CSS/JS, Canvas charts, no framework)
        |  HTTP/JSON (falls back to results/*.json when API is offline)
src/stockvision/api/app.py        FastAPI — thin layer, no ML logic
src/stockvision/pipeline/         TrainPipeline — orchestrates one full SDLC cycle
src/stockvision/data/             DataDownloader, DataValidator, Dataset (audit + hash)
src/stockvision/features/         FeatureEngineer (causal features only)
src/stockvision/models/           BaseForecaster -> Persistence/RF/XGB/LGBM/Stacking (+Shrunk wrapper)
                                  (pruned to best performers after the 32-model benchmark)
                                  ModelTrainer, ModelEvaluator, WalkForwardValidator
src/stockvision/reliability/      EvidenceGate, Calibrator (intervals + probabilities)
scripts/                          download_data.py, run_pipeline.py (CLI entry points)
tests/                            pytest unit + integration
data/raw, data/processed          versioned CSV snapshots
results/, reports/, models_saved/ metrics JSON, manifest, final report, joblib models
```

## SDLC Cycle (repeated until validation stops improving)
1. Requirements (docs/01) → 2. Design (this file) → 3. Code → 4. Unit test →
5. Integration test → 6. Train on train split → 7. Select on validation →
8. Calibrate → 9. ONE evaluation on untouched test → 10. Analyse errors per
symbol/regime → back to 3 with a documented change (Cycle log in reports/).
Rule: a change is kept only if VALIDATION improves; test is never used for tuning.

## Key design decisions (viva-defendable)
- Predict log RETURN, not raw price (price-level R² is misleadingly high).
- Global date split across all symbols (no symbol leaks future into past).
- Features use trailing windows only; a leakage unit test shifts data and proves it.
- Winner selected by validation MAE skill vs persistence, tie-break: simpler model.
- Gate thresholds frozen on validation BEFORE final test (blueprint §9).
- Coverage always reported with gated error (gate may not "hide" bad days silently).
