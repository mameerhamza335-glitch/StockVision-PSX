# Recent-Split Experiment Report — StockVision AI

**Date:** 2026-11-26 (run completed 17:34 PKT)
**Experiment:** `results/recent_split/` — `experiment_results.json`, `predictions.csv` (2,736 rows), `experiment_manifest.json`
**Runner:** chunked/resumable `scripts/run_recent_split_chunked.py` (32/32 chunks, `STATUS: COMPLETE`, summed compute time 8,198 s ≈ 2 h 17 m). Same fits, seeds and selection rules as the monolithic pipeline; only the orchestration changed after the monolithic runner was silently killed by VM restarts 70+ times. No monolithic relaunch was used.

## 1. Hypothesis

The user's regime-change hypothesis: recent market data may behave differently from 2008–2019 training data, so training on data up to 2023 (instead of the headline split's training window) might forecast 2026 better.

## 2. Calendar cutoffs (chronological, no interleaving)

| Split | Dates | Rows |
|---|---|---|
| Train | 2008-03-10 → 2023-12-29 | 44,079 |
| Validation | 2024-01-01 → 2024-12-31 | 3,000 |
| Calibration | 2025-01-01 → 2025-12-31 | 3,061 |
| Test | 2026-01-01 → 2026-11-20 | 2,748 (2,736 scored) |

Same 23 features, same candidates (Persistence / RF / XGBoost / LightGBM / Stacking, seed-ensemble ×3, seeds 42/123/456), same selection rules as the headline Cycle 3 pipeline.

## 3. New winner and its numbers

**Winner (selected on 2024 validation): Stacking (RF+XGB+LGBM+ET, Ridge meta) [seed-ensemble x3]** — the same model family as the headline Cycle 3 winner. Note: shrinkage did **not** help here — all shrinkage variants were worse on validation (x0.25: 0.015957, x0.5: 0.015946, x0.75: 0.015937 vs raw stacking 0.015931), so the winner is the **unshrunk** stacking model (`tune_required=False`). The headline winner carried x0.25 shrinkage.

| Metric | Validation 2024 | Test 2026 |
|---|---|---|
| Winner MAE (return) | 0.015931 | **0.014471** |
| Persistence MAE | 0.015969 | 0.014353 |
| Skill vs persistence | +0.24% | **−0.82%** |
| Winner RMSE (return) | — | 0.022155 |
| Classifier direction accuracy | 53.6% (RF) | **56.0% raw / 51.3% balanced** |
| Regressor-sign direction accuracy | — | 43.6% raw / 49.2% balanced |
| Majority baseline (2026) | 50.5% | 56.9% |
| 90% interval coverage | — | 82.3% (target 90%) |
| Mean interval width | — | 0.0589 |

Validation looked mildly positive (+0.24% skill) but the test went negative (−0.82%) — the validation/test gap seen in Cycle 3 again. Seed spread on validation was tiny (Stacking per-seed MAE 0.015931 / 0.015931 / 0.015932), so the ranking is not seed luck.

**Per-symbol test skill (all 12 negative):** EFERT −1.01%, FFC −0.89%, HBL −0.66%, LUCK −0.49%, MARI −1.03%, MCB −0.66%, OGDC −0.67%, PPL −0.48%, PSO −1.40%, SEARL −0.71%, SYS −1.18%, UBL −0.91%. No symbol benefited from recent training.

**Walk-forward (XGBoost, 5 folds across 2026):** mean MAE 0.014685, mean skill **−1.84%**, mean direction 49.8% raw / 50.4% balanced. Every fold negative (skills −2.17%, −1.47%, −2.72%, −2.53%, −0.29%).

**Gate ablation:** coverage 1.000 in both arms (best-model-only vs full Evidence Gate), identical MAE — the gate changed nothing on this test set.

## 4. Same-rows fair comparison (both on the SAME 2,736 2026 rows)

Baseline: `reports/recent_split_baseline_2026.json` — the Cycle 3 headline winner recomputed from `results/predictions.csv` (split == "test", date ≥ 2026-01-01). Sanity check passed: the new run's `persistence_test_mae` = 0.01435298958, identical to the baseline's 0.01435298958, confirming both are scored on the same rows.

| Metric (2026 test, n = 2,736) | Old training (Cycle 3 winner, x0.25) | Recent training (new winner, no shrink) | Difference |
|---|---|---|---|
| MAE (return) | 0.014375 | 0.014471 | +0.000096 worse |
| Persistence MAE | 0.014353 | 0.014353 | identical ✓ |
| Skill vs persistence | **−0.155%** | **−0.824%** | −0.67 pp worse |
| RMSE (return) | 0.022127 | 0.022155 | +0.000028 worse |
| Classifier direction, raw | 57.2% | 56.0% | −1.3 pp |
| Classifier direction, balanced | 51.8% | 51.3% | −0.5 pp |
| Regressor-sign direction, raw | 44.1% | 43.6% | −0.5 pp |
| Majority baseline | 56.9% | 56.9% | same rows |

The bar was set in advance: the new winner's skill on 2026 had to beat −0.155% for recent training to have helped. It scored −0.824% — it did not clear the bar.

## 5. Verdict — honest

**Recent training did not help. The regime-change hypothesis is not supported by this experiment.** The model trained through 2023 performed worse than the model trained on the older window on every headline metric on the same 2026 rows: MAE, skill, RMSE, and both direction measures. The gap is small (MAE +0.000096, skill −0.67 pp) — both models are still essentially tied with the no-change baseline — so the fair statement is "no evidence that recent-only training helps", not "recent training is much worse". The 2026 data did not reward discarding the older history; if anything, the longer history generalised at least as well.

Caveats, stated plainly:
- The classifier's raw direction accuracy (56.0%) is below the 2026 majority baseline (56.9%); the honest figure is balanced accuracy, 51.3% — barely above chance, same as the headline model.
- The 90% intervals covered only 82.3% of outcomes — under-covered, same direction as Cycle 3 (85.1%).
- This is one test year (2026, 2,736 rows). A single year cannot settle whether regimes changed; it can only say this training-window change did not help on this year.

## 6. Disclosure

**2026 was inside the headline test period, so this is a disclosed re-evaluation, not a pristine first look.** The 2026 rows were already part of the Cycle 3 test set that the headline numbers were reported on. The comparison is fair (same rows, same persistence baseline, verified identical) but the 2026 test set is no longer untouched — do not present the new numbers as fresh out-of-sample evidence.

## 7. What this means for the project

- Keep the headline Cycle 3 model/training window as the shipped result; do not switch to recent-only training.
- The direction fix (validation-tuned threshold, classifier owns direction) and the all-models dashboard remain the next steps, unchanged by this result.
- Option B (per-year Jan–Jun train / Jul–Dec test blocks, 2020–2026) is still queued and is a different question — it tests stability across years, not the training-window choice — and can still run when CPU is free.

## Sources

- `results/recent_split/experiment_results.json` (winner, validation leaderboard, tuning log, test metrics, per-symbol, walk-forward, gate ablation, forecasts)
- `results/recent_split/predictions.csv` (2,736 rows)
- `results/recent_split/chunks/state.json` (32/32 chunks complete)
- `reports/recent_split_chunked.log` (ends `STATUS: COMPLETE`)
- `reports/recent_split_baseline_2026.json` + `reports/RECENT_SPLIT_BASELINE_2026.md` (same-rows baseline)
