# StockVision AI — Round 2: Model Zoo, Deep Learning & AI Expansion Report

> **Codebase note (pruning, 2026-11-23):** After this benchmark was completed and
> documented, the codebase was pruned at the student's request so it stays easy to
> read: only the best performers remain in `src/stockvision/models/forecasters.py`
> (Persistence baseline, Random Forest, XGBoost, LightGBM, Stacking + shrinkage
> wrapper). The zoo/LSTM code was removed; this report and `results/` JSON files
> preserve the full benchmark evidence, and the removed models' numbers below are
> exactly as measured.

**Student:** Muhammad Ameer Hamza (2022-GU-1657), BS IT, Ghazi University, D.G. Khan
**Purpose:** Answer, with measured evidence, the question *"What AI mechanisms or approaches were used in this project?"* — every technique below was implemented by us in this codebase. **No external AI API and no API key of any kind was used.**

## Protocol (unchanged from Round 1)

- Data: 12 PSX symbols, 55,284 rows, **2008-01-01 → 2026-11-20** (latest available session), Yahoo Finance `.KA` adjusted prices, cross-checked exactly against the official PSX Data Portal.
- Split (global, by date, never shuffled): Train 60% (2008-03-10 → 2019-08-15) · Validation 15% (→ 2022-04-26) · Calibration 5% (→ 2023-03-20) · **Untouched test 20% (2023-03-21 → 2026-11-20, 11,244 evaluated rows)**.
- Target: next-session log return + up/down direction. All model/hyperparameter selection on **validation only**; the test set is reported once.
- Baselines always reported alongside: persistence (skill = 0% by definition) and the majority-class direction baseline (**53.0%** on test).

---

## 1. Regression Zoo — 20 models, one protocol

Test skill is measured against persistence (0% = tie with "tomorrow = today").

| Model | Val MAE | Test MAE | Test skill vs persistence | Test balanced dir. acc |
|---|---|---|---|---|
| **Stacking (Ridge meta-learner)** | **0.01320** | **0.01564** | **−0.07%** | 52.0% |
| Lasso | 0.01323 | 0.01567 | −0.26% | 49.0% |
| AdaBoost | 0.01333 | 0.01569 | −0.36% | 50.0% |
| HistGradientBoosting | 0.01324 | 0.01573 | −0.64% | 50.2% |
| RandomForest | 0.01323 | 0.01577 | −0.90% | 52.1% |
| ExtraTrees | 0.01334 | 0.01579 | −1.01% | 52.4% |
| Voting (RF+XGB+LGBM+ET) | 0.01325 | 0.01580 | −1.07% | **53.1%** |
| ElasticNet | 0.01328 | 0.01582 | −1.20% | 49.3% |
| CatBoost | 0.01323 | 0.01588 | −1.58% | 51.8% |
| DecisionTree | 0.01329 | 0.01588 | −1.57% | 52.5% |
| Huber | 0.01325 | 0.01588 | −1.59% | 50.0% |
| LightGBM | 0.01337 | 0.01592 | −1.82% | 52.7% |
| KNN (k=50) | 0.01345 | 0.01594 | −1.97% | 52.1% |
| Ridge | 0.01336 | 0.01610 | −3.02% | 48.9% |
| LinearRegression | 0.01336 | 0.01611 | −3.07% | 48.9% |
| GradientBoosting | 0.01328 | 0.01612 | −3.13% | 51.0% |
| XGBoost | 0.01326 | 0.01613 | −3.18% | 51.9% |
| SGD | 0.01342 | 0.01614 | −3.26% | 48.9% |
| MLP Neural Net (64,32) | — | — | −11.85% | — |
| SVR (RBF kernel) | — | — | **−74.09% (rejected)** | — |

**Reading:** twenty model families — linear, regularised, kernel, instance-based, single trees, bagging, boosting, neural nets and two ensemble strategies — all land within a few percent of the naive baseline on genuinely unseen data. The Round-1 production winner (Random Forest ×0.25 shrinkage) and the zoo's validation winner (Stacking) both sit at ≈ −0.07% test skill, i.e. a statistical tie with persistence. This convergence across unrelated model families is itself the scientific result: **next-day PSX returns contain very little exploitable signal in price/volume features alone**, and no amount of model shopping changes that. SVR's catastrophic −74% is reported, not hidden — it is why a model zoo must be run instead of cherry-picking one model.

## 2. Direction Classification Zoo — 12 classifiers

- Best validation balanced accuracy: **LightGBM 52.29%** → test accuracy 53.44%, balanced 51.28%, Brier 0.2515.
- Best test balanced accuracy: **MLP classifier 51.87%**.
- All test accuracies ≈ 53% ≈ the majority-class baseline of 53.0% — predicting "up" every day scores the same. Accuracy without the majority baseline is meaningless, which is why this project always reports both.

### Selective prediction — the honest route to higher accuracy

Accuracy rises monotonically with model confidence, while coverage falls. This trade-off is the empirical foundation of the Evidence Gate:

| Model & confidence threshold | Accuracy | Coverage of test days |
|---|---|---|
| RandomForest, P ≥ 0.65 | **63.87%** | 4.5% |
| ExtraTrees, P ≥ 0.65 | 63.0% | 5.5% |
| DecisionTree, P ≥ 0.60 | 61.66% | 5.6% |
| XGBoost, P ≥ 0.65 | 60.52% | 8.2% |
| LightGBM, P ≥ 0.55 | 55.18% | 63.7% |

So a "64% accuracy" claim is achievable — **on 1 day in 22**, with the other 95.5% of forecasts withheld. Any high accuracy number quoted without its coverage is incomplete. StockVision's gate exists precisely to make this trade-off explicit instead of hiding it.

### Harder questions, tested

- **Big-move days** (|next-day return| ≥ 1%, 46.6% of test): LightGBM direction accuracy 50.62%, balanced 51.82% — important days are *not* easier to predict.
- **5-day horizon direction:** balanced accuracy 50.2–51.1% across Logistic/RF/XGB/LGBM — no better than 1-day.

## 3. Deep Learning — LSTM (PyTorch, written by us)

Architecture: lookback 20 sessions, hidden size 64, dropout 0.2, Adam, SmoothL1 loss, early stopping on validation (patience 5). Implemented from scratch in `src/stockvision/ai/lstm_model.py` — no external service. (That file was removed in the 2026-11-23 pruning; the measured results below are preserved in `results/lstm_results.json`.)

| | Validation | Untouched test |
|---|---|---|
| MAE (log return) | 0.01332 | 0.01647 |
| Skill vs persistence | −2.28% | **−4.32%** |
| Direction accuracy | 50.13% | 48.59% |
| Balanced accuracy | 51.65% | 50.2% |

**Verdict: tested and rejected with evidence.** The LSTM — the model most often advertised at "91% accuracy" in student repositories — is *worse* than tree ensembles and worse than the naive baseline on honest out-of-sample PSX data. This matches the approved blueprint's expectation.

## 4. The wider AI toolkit (all self-built)

| AI mechanism | Implementation | Measured result |
|---|---|---|
| **Unsupervised learning — regime detection** | KMeans clustering on volatility features (`ai/extras.py`) | Test days split calm 10,464 / normal 726 / volatile 54. Winner's MAE: calm 0.01531 vs volatile 0.02031 — the model is measurably weaker in volatile regimes, so the gate can warn about them. |
| **Anomaly detection** | IsolationForest (contamination 0.02) | 472 test symbol-days (4.2%) flagged as anomalous — candidates for gate downgrade and human review. |
| **Explainable AI (XAI)** | Permutation importance on validation | Top drivers: `ret_1` (+2.43e-05 MAE when shuffled), `close_pos_in_range`, `ret_5`, `turnover_log`, `overnight_gap`. Yesterday's return dominates; no feature is magic. |
| **Probability calibration** | Isotonic regression, fitted on the calibration split only | LightGBM Brier score 0.2515 → 0.2511. Small, honest improvement — reported as such. |
| **Conformal-style intervals** | Rolling residual quantiles (Round 1) | 90% intervals achieved 85.2% empirical coverage on test. |
| **Ensemble learning** | Voting (soft) + Stacking with a Ridge meta-learner that *learns* each member's weight from out-of-fold predictions | Stacking = best validation MAE of all 20 regressors. |
| **Selective prediction + Evidence Gate** | Confidence/coverage analysis (§2) wired into `reliability/gate.py` | All 12 live forecasts labelled CAUTIOUS with the reason printed — the system refuses to overclaim. |

## 5. Market-trend & sentiment ablation (the user's hint, tested properly)

Three feature sets, identical models and split (enriched panel, 52,180 rows after beta/volatility warm-up; A/B/C are internally comparable):

- **A — base** (23 stock features)
- **B — + market trend** (market return 1/5d, market volatility, breadth, relative strength 1/5d, beta-60)
- **C — + sentiment proxies** (overnight gap, volume shock, range shock — market-*implied* sentiment, because no key-free archive of historical PSX headlines exists for 2008–2026)

| Set | Best test balanced dir. acc (LightGBM) | Validation MAE verdict |
|---|---|---|
| A base | 52.9% | reference |
| B +market | 53.8% | slightly worse |
| C +market+sentiment | **54.3%** | slightly worse (RF test skill −1.15%) |

**Honest conclusion:** market and sentiment features *do* carry directional information (test balanced accuracy +1.4 points for LightGBM) but did **not** improve validation MAE, which is this project's pre-registered selection metric. They are therefore reported as a promising, documented direction — **not** silently promoted into the production model. Changing the selection metric after seeing test results would be test-set peeking.

**NLP module:** `src/stockvision/nlp/sentiment.py` implements a Loughran–McDonald-style financial lexicon analyser with negation handling, written by us, unit-tested (demo: HBL headlines → +0.80, OGDC → −0.60). It is deliberately **not** a training feature: fabricating 18 years of headlines would be worse than omitting them. Weighting philosophy throughout: no hand-set weights — models learn feature weights, the stacking meta-learner learns ensemble weights, and permutation importance measures each contribution after the fact.

## 6. Testing

Full suite: **24/24 tests pass** (`tests/test_all.py` 10, `tests/test_models_ai.py` 8, `tests/test_nlp_market.py` 6) — including a leakage test proving future rows cannot change past features, split-integrity tests, gate behaviour, calibration, and API tests. FastAPI endpoints re-verified live.

## 7. Bottom line for the viva

We did not use *an* AI model; we benchmarked **32+ model configurations across every major supervised family, plus deep learning, unsupervised learning, anomaly detection, explainable AI, calibration and NLP** — under one leakage-free protocol, against naive baselines, on data the models had never seen. The defensible finding is that daily PSX direction is close to unpredictable from price/volume alone (≈53%, ≈ majority baseline), that confidence-gated selective prediction is where real accuracy lives (63.9% at 4.5% coverage), and that the Evidence Gate is the honest way to ship such a system. See `CLAIMS_AUDIT.md` for why the 85–98% numbers seen elsewhere do not survive this protocol.
