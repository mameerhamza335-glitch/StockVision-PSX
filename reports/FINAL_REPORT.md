# StockVision AI — Final Evaluation Report
**Muhammad Ameer Hamza (2022-GU-1657), BS IT, Ghazi University, D.G. Khan**
Generated from real experiments. Every number below is reproducible with
`python scripts/run_pipeline.py` (seed 42). Raw logs: `reports/pipeline_cycle1.log`, `reports/pipeline_cycle2.log`.
Full machine-readable results: `results/experiment_results.json` + `results/experiment_manifest.json`.

> **Update after pruning (2026-11-23):** the codebase was pruned at the student's request to
> keep only the best performers (Persistence, Random Forest, XGBoost, LightGBM, Stacking +
> shrinkage wrapper — see `reports/MODEL_ZOO_REPORT.md`). Round 2 (model zoo, LSTM, AI toolkit,
> market/sentiment ablation, 5-day horizon) is documented in that report; its numbers are
> preserved in `results/` JSON files. This report now reflects the pruned codebase and the
> full 24-test suite (§9).

---

## 1. Data (audited)
- **Source (primary):** Yahoo Finance PSX tickers (`SYMBOL.KA`) — chosen because it provides an
  adjusted close (split/dividend adjusted), as the blueprint requires.
- **Cross-check (official):** `psxdata` library scraping the official PSX Data Portal (dps.psx.com.pk).
  **Exact match verified** — HBL, 2026-11-04: Open 286.5, High 297.47, Low 286.5, Close 295.44,
  Volume 3,378,486 in BOTH sources. (Use this example in viva to prove data authenticity.)
- **Universe:** 12 liquid symbols, 6 sectors: HBL, MCB, UBL (Banking); OGDC, PPL, MARI (Oil & Gas E&P);
  PSO (Oil Marketing); FFC, EFERT (Fertilizer); LUCK (Cement); SYS (Technology); SEARL (Pharma).
  ENGRO and MEH were audited and **rejected** (no valid series returned) and replaced — not hidden.
- **Size:** 55,284 raw rows → 52,888 rows after causal feature construction.
  Range: 2008-01-01 → 2026-11-20 for 10 symbols (~18 years, 4,906 sessions each), EFERT from 2014, SYS from 2015.
- **Validation:** 152 invalid OHLC rows removed across symbols (logged per symbol in `data/raw/data_manifest.json`).
- **Dataset SHA-256:** `2a74f14b1412e4173bdd6f0b...` (full hash in manifest).

## 2. Protocol (exactly as approved)
- Features (23, causal only): lagged returns 1/2/3/5/10/20, MA ratios, distance-to-MA, RSI(14),
  rolling volatility 5/20, range %, volume change/ratio, turnover, momentum, overnight gap, close-in-range.
  Leakage is *proven absent* by unit test `test_no_future_leakage_in_features`.
- Target: next-session log return; secondary: direction. Price = last close × exp(predicted return).
- Split by global date, never shuffled: **Train 60%** 2008-03→2019-08 (30,404 rows) ·
  **Validation 15%** 2019-08→2022-04 (8,421) · **Calibration 5%** 2022-04→2023-03 (2,807) ·
  **Test 20%** 2023-03-21→2026-11-20 (11,244 evaluated rows — final row per symbol excluded, target not yet realised).

## 3. SDLC cycle log
- **Cycle 1:** 7 models trained. Bug found: NaN test MAE (prediction-only final rows poisoned the mean) → fixed & documented in code.
- **Cycle 2:** Added Ensemble (RF+XGB+LGBM+ExtraTrees), prediction-shrinkage search (×0.25/0.5/0.75),
  classifier-based direction. **All selection on validation only.** Ensemble validation MAE 0.01326 (did not beat RF);
  shrinkage ×0.25 improved RF validation MAE 0.01323 → **0.01319, beating the persistence baseline 0.01321** → promoted.

## 4. Validation leaderboard (model selection — never test)
| Model | Val MAE (return) | Skill vs Persistence | Dir. Acc. | Balanced Acc. |
|---|---|---|---|---|
| Persistence (baseline) | 0.01321 | 0.0% | 52.7% | 50.0% |
| Random Forest | 0.01323 | −0.2% | 51.0% | 51.7% |
| **Random Forest ×0.25 (winner)** | **0.01319** | **+0.2%** | — | — |
| HistGradientBoosting | 0.01325 | −0.3% | 49.2% | 50.6% |
| XGBoost | 0.01326 | −0.4% | 51.5% | 52.3% |
| Ensemble (4 trees) | 0.01326 | −0.4% | 52.2% | 52.9% |
| ExtraTrees | 0.01335 | −1.1% | 51.8% | 52.4% |
| Ridge + Logistic | 0.01336 | −1.1% | 47.9% | 48.8% |
| LightGBM | 0.01339 | −1.4% | 51.5% | 52.0% |

## 5. FINAL TEST — untouched, unseen (2023-03 → 2026-11, n = 11,244)
| Metric | Winner (RF ×0.25) | Persistence baseline |
|---|---|---|
| MAE (log return) | 0.01564 | 0.01563 |
| Skill vs persistence | **−0.07% (statistical tie)** | — |
| RMSE (log return) | 0.04967 | — |
| MAE (price) | Rs. 5.14 | — |
| Direction accuracy (regressor sign) | 49.7% | majority-class baseline 53.0% |
| Direction accuracy (classifier P(up)) | 53.2% | majority-class baseline 53.0% |
| Balanced accuracy (regressor / classifier) | 51.1% / 50.4% | 50.0% |
| Brier score | 0.248 | — |
| 90% interval coverage (nominal 90%) | 85.2% | — |
| Mean interval width | 0.0531 | — |

**Per-symbol skill vs persistence (test):** SEARL +0.14%, MCB +0.12%, MARI +0.09%, UBL +0.04%, FFC +0.03%,
EFERT −0.01%, HBL −0.08%, OGDC −0.09%, PPL −0.15%, PSO −0.16%, LUCK −0.27%, SYS −0.41%.
Positive on 5 of 12 symbols; balanced accuracy 49.3–52.4% per symbol (full table in results JSON).

## 6. Bulk walk-forward test (5 expanding folds over the test period, unseen data)
Mean MAE 0.01585 · Mean skill vs persistence −1.21% · Mean direction accuracy 50.8% · Mean balanced accuracy 51.6%.
Fold 3 (a high-volatility block, MAE 0.0234) shows performance degrades in volatile regimes — reported, not hidden.

## 7. Evidence Gate — the project's contribution, working as designed
Because recent validation skill of the winner was −0.002 (not positive), the gate labels **all 12 latest
forecasts CAUTIOUS** with the explicit reason *"Recent skill vs baseline is -0.002 (not positive)"*,
instead of presenting them as dependable. Ablation: A (no gate) MAE 0.01564 @ 100% coverage;
C (full gate) MAE 0.01564 @ 100% coverage with CAUTIOUS labelling — the gate's value here is honest
labelling, not error reduction, and the report says so. This is the correct, defendable outcome:
**the system refuses to overclaim — which is the entire point of StockVision AI.**

## 8. Honest conclusion (use this in viva)
Daily PSX returns are dominated by noise. On 11,244 unseen sessions, no model — including XGBoost,
LightGBM and a 4-model ensemble — demonstrated meaningful MAE skill over the no-change baseline
(best test skill −0.07%, a tie), while direction carries a small real signal (balanced accuracy ≈ 51–53%).
This matches the published literature and the blueprint's own warning. The project's contribution is
therefore exactly as approved: a reproducible, leakage-free forecasting pipeline whose Evidence Gate
detects this lack of skill and warns the user, rather than a fabricated "90% accuracy" claim.
**Sentences to avoid (per viva handbook):** never claim 95–99% accuracy; never claim LSTM is automatically
best (LSTM was tested in Round 2 with our own PyTorch code and **rejected with evidence** — test skill
−4.32%, balanced accuracy 50.2%; see `reports/MODEL_ZOO_REPORT.md` §3 and `results/lstm_results.json`);
never claim ML for PSX is new.

## 9. Verification status
- pytest: **24/24 passed** (`tests/test_all.py` 10, `tests/test_models_ai.py` 8, `tests/test_nlp_market.py` 6 —
  data validation D01–D03, leakage T02, chronological split T01, persistence M01,
  calibration C01, gate G01/G02, API integration, plus the kept-model, AI-toolkit and NLP/market tests).
- FastAPI verified live: /health, /api/v1/symbols, /forecast, /performance, /models, frontend at /app (HTTP 200),
  correct 404 for unsupported symbols.
- Frontend: HTML/CSS/JS (no React, per user instruction), works via API or directly from results JSON.

## 10. Limitations
Yahoo adjusted series is a secondary source (cross-checked against PSX DPS, §1); survivorship bias exists
(current liquid symbols only); 90% intervals under-cover slightly (85.2%) in the volatile test regime;
results are for next-session horizon only; the 5-session horizon was **tested in Round 2, not left as
future work** — direction balanced accuracy 50.2–51.1% across Logistic/RF/XGB/LGBM, no better than 1-day
(see `reports/MODEL_ZOO_REPORT.md` §2).

## Cycle 3 addendum (2026-11-25)

Cycle 3 re-ran the full pipeline from scratch with seed-ensemble selection
(seeds 42/123/456, predictions averaged; winner picked on the validation MAE
of the averaged predictions). Full detail: `reports/CYCLE3_REPORT.md`.

- **Winner:** Stacking (RF+XGB+LGBM+ET, Ridge meta) [seed-ensemble x3] x0.25
  (shrinkage x0.25 re-won on validation, so it still applies).
- **Winner validation MAE:** 0.013203 (Cycle 2: 0.013192) — slightly worse, not better.
- **Test MAE:** 0.015637 (Cycle 2: 0.015644); **skill vs persistence:** −0.03%
  (Cycle 2: −0.07%) — still a tie with the no-change baseline.
- **Direction accuracy (classifier):** 53.8% (Cycle 2: 53.2%); **balanced
  accuracy:** 51.3% (Cycle 2: 50.4%).
- **90% interval coverage:** 85.1% (Cycle 2: 85.2%; target 90%).
- **Seed-luck diagnosis:** per-seed validation-MAE spread under 0.000004 for
  every model, so the ranking is not seed luck — but the winner's edge over
  persistence (0.000002) is itself the size of seed noise, so the "win" is a
  tie in practical terms.
- **Test suite:** 29/29 passed (incl. the new predictions-file test, which
  recomputes headline metrics from `results/predictions.csv`).
- **Disclosure:** the test period is identical to Cycle 2 (2023-03-21 to
  2026-11-20, n = 11,244), so Cycle 3 is a disclosed re-evaluation under a
  rule fixed in advance — not a pristine first look at the test set. The
  honest headline is unchanged: the model ties the baseline.
- **Caveats:** all 12 latest forecasts are labelled SUPPORTED only because
  the gate's validation-skill input is +0.0002 (test skill is −0.0003); all
  12 say UP while 11 of 12 classifier probabilities are below 0.5 — the
  known mixed-signals display issue, whose approved fix lands with the
  all-models dashboard after Cycle 3.
