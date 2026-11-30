# Cycle 3 Report — Seed-Ensemble Re-run (2026-11-25)

## 1. What Cycle 3 changed

Cycle 3 re-ran the full pipeline from scratch with one deliberate change, decided
in advance: **seed-ensemble selection**. Every model was trained on three seeds
(42, 123, 456), predictions were averaged across seeds, and the winner was
selected on the validation MAE of those seed-averaged predictions — not on any
single seed's number. Shrinkage (x0.25) was re-tested under the same rule and
re-won on validation only (see §3), so it still applies. Everything else —
features (23), splits (60/15/5/20 chronological), Evidence Gate rule, test
protocol — is unchanged from Cycle 2.

Cycle 3 also made the metrics auditable: every per-session prediction behind
the reported numbers is written to `results/predictions.csv` (73,014 rows:
validation for all models, test for the winner and the baseline — no
calibration rows are recorded), and a new test
(`tests/test_cycle3.py`) recomputes the headline metrics from that file
instead of trusting the JSON summary.

**Run history (honest log):** the first Cycle 3 attempt crashed at the final
latest-forecasts step (object-dtype row rejected by XGBoost); the bug was
fixed with a 2-line change plus a regression test and the run was relaunched.
Two further relaunches were needed after the VM restarted / the process died
with no traceback (17:33 and ~17:42 PKT). The run that completed started
17:42 PKT and finished 19:28 PKT (runtime 6,079.8 s ≈ 101 min — about 6x
Cycle 2's 987 s, because every model now trains three times). Log:
`reports/cycle3_run.log`. One non-fatal warning remains in the log: the model
dump failed (`Can't pickle ... lambda`) after the target file had already
been created/truncated, so `models_saved/winner_model.joblib` is a 2-byte
corrupt stub (EOFError on load), not a usable earlier-cycle model. A valid
dump can only be produced by the next training run, after the
picklable-factory + atomic-save fix.

## 2. Old vs new — Cycle 2 vs Cycle 3

Same test period in both cycles: 2023-03-21 to 2026-11-20, n = 11,244 unseen
sessions. Cycle 2 numbers are from `results/experiment_results_cycle2_backup.json`.

| Metric | Cycle 2 | Cycle 3 | Change |
|---|---|---|---|
| Winner (validation-selected) | Random Forest x0.25 (seed 42) | Stacking (RF+XGB+LGBM+ET, Ridge meta) [seed-ensemble x3] x0.25 | Winner changed |
| Winner validation MAE | 0.013192 | 0.013203 | +0.000011 (worse) |
| Persistence validation MAE | 0.013205 | 0.013205 | — |
| Test MAE (return) | 0.015644 | 0.015637 | −0.000007 |
| Skill vs persistence (test) | −0.00074 (−0.07%) | −0.00025 (−0.03%) | +0.0005, still a tie |
| Direction accuracy, classifier (test) | 53.23% | 53.79% | +0.56 pp |
| Balanced accuracy, classifier (test) | 50.41% | 51.28% | +0.87 pp |
| Direction accuracy, regressor sign (test) | 49.73% | 48.26% | −1.47 pp |
| 90% interval coverage (test) | 85.22% | 85.10% | −0.12 pp (target 90%) |
| Walk-forward mean skill | −1.21% | −2.92% | worse (see §4) |
| Walk-forward mean MAE | 0.01585 | 0.01615 | worse |
| Latest-forecasts gate label (12 symbols, as_of 2026-11-20) | All 12 CAUTIOUS | All 12 SUPPORTED | See §5 |
| Latest-forecasts direction | 9 DOWN / 3 UP | 12 UP | See §5 |
| Test suite | 24/24 passed | **29/29 passed** | +5 tests (incl. predictions-file test) |

Reading the table honestly: **Cycle 3 did not make the model better.** The
winner's validation MAE is slightly worse than Cycle 2's, the test MAE
improved by 0.000007 (noise), test skill is still a tie with the no-change
baseline (−0.03%), and walk-forward got worse. What Cycle 3 bought is
robustness of the *selection*: the winner no longer depends on which seed
happened to be drawn (§3). That was the point of the cycle, and it worked —
but it did not produce a better forecaster.

## 3. Seed-luck diagnosis (winner: Stacking x0.25)

Per-seed validation MAE, seeds 42 / 123 / 456:

| Model | seed 42 | seed 123 | seed 456 | Mean | Std | Ensemble (averaged preds) |
|---|---|---|---|---|---|---|
| Stacking x0.25 (winner) | 0.013203287 | 0.013203343 | 0.013203325 | 0.013203318 | 2.3e-08 | **0.013203299** |
| Stacking (raw) | 0.013204622 | 0.013204559 | 0.013204942 | 0.013204708 | 1.7e-07 | 0.013204596* |
| Random Forest | 0.013230615 | 0.013229159 | 0.013232864 | 0.013230879 | 1.5e-06 | 0.013229837 |
| XGBoost | 0.013263495 | 0.013268448 | 0.013266045 | 0.013265996 | 2.0e-06 | 0.013262416 |
| LightGBM | 0.013370421 | 0.013373119 | 0.013376369 | 0.013373303 | 2.4e-06 | 0.013364† |

\* raw Stacking ensemble value from the tuning log (0.013204596).
† LightGBM ensemble value from the leaderboard (0.013364); per-seed values are the raw single-seed runs.

**Diagnosis in one line:** seed noise is negligible — the largest per-seed
spread of any model is 0.000004 (LightGBM), roughly 100x smaller than the
gaps between models — so the ranking is not seed luck. But the winner's edge
over persistence on validation is only 0.000002 (0.013205 vs 0.013203), the
same size as the seed noise itself: the "win" is a tie in practical terms,
and shrinkage re-won as a family; the factor choice among 0.25–0.75 is
noise-level (corrected values: x0.25: 0.0132033 vs x0.5: 0.0132027 vs
x0.75: 0.0132031 vs raw: 0.0132046 — all within 0.0000019, i.e. noise).
An earlier version of this section quoted x0.5: 0.0132041 and x0.75:
0.0132037; those were the tuning log's mislabelled double-shrunk variants
(effective factors 0.125 and 0.1875, because the loop wrapped the running
winner instead of the original winner). Full detail:
`reports/RAW_VS_SHRUNK_DIAGNOSTIC.md`.

## 4. Walk-forward check

Five folds over the test period, mean skill −2.92% (Cycle 2: −1.21%), mean
MAE 0.01615 (Cycle 2: 0.01585). Fold skills: −1.04%, +0.03%, −5.12%,
−5.76%, −2.73% (XGBoost wins 4 folds, LightGBM 1). The later folds are
clearly worse, consistent with the volatile 2025–2026 regime. Walk-forward
confirms the headline: no fold shows real skill over persistence.

## 5. Latest forecasts and the gate label — read carefully

- All 12 latest forecasts (as_of 2026-11-20) are labelled **SUPPORTED** in
  Cycle 3, where Cycle 2 labelled all 12 **CAUTIOUS**. The gate's skill input
  is the winner's *validation* skill, frozen before the test is touched:
  Cycle 3's winner has validation skill +0.0002 (0.013203 vs persistence
  0.013205), Cycle 2's gate input was −0.002. The label therefore flips on
  a hair's breadth — validation skill +0.02% vs test skill −0.03% are both
  zero for practical purposes. Do not quote "SUPPORTED" as evidence the
  model got good; it means "no evidence check failed", and the skill check
  passed by 0.0002.
- All 12 latest forecasts say **UP**, yet 11 of 12 have classifier
  probability of up below 0.5 (0.409–0.474; only UBL is above, at 0.501).
  Direction here comes from the regressor's predicted-return sign while the
  probability comes from the classifier — the known mixed-signals display
  issue. The approved fix (direction owned solely by the classifier, with a
  validation-tuned threshold; conflicting forecasts flagged mixed-signals)
  is scheduled with the all-models dashboard and was **not** part of this
  run. Until it lands, these 12 UP forecasts must be read with that caveat.

## 6. Disclosure: this is a re-evaluation, not a pristine first look

The test period (2023-03-21 to 2026-11-20) is **identical** to Cycle 2's.
Cycle 3 is a re-evaluation of the same test set under a selection rule fixed
in advance (seed-ensemble over seeds 42/123/456, shrinkage only if it
re-wins on validation). The rule was fixed before the run and was not tuned
against the test numbers, which is the correct way to do a re-run — but the
test set has now been looked at twice, so Cycle 3's test numbers must be
quoted as a *disclosed re-evaluation*, not as a fresh out-of-sample result.
The honest headline is unchanged from Cycle 2: on 11,244 unseen sessions
the model ties the no-change baseline (skill −0.03%), with a small direction
signal (classifier balanced accuracy 51.3%).

## 7. Open follow-ups (not done in this run)

- Raw-vs-shrunk diagnostic on validation and test (test part labelled
  diagnosis-only, not selection), as agreed before Cycle 3. **Done** —
  see `reports/RAW_VS_SHRUNK_DIAGNOSTIC.md` (shrinkage is real but tiny;
  the factor choice is noise; the tuning log's x0.5/x0.75 labels were
  corrected there and in §3 above).
- The classifier-owns-direction fix plus the all-models dashboard (approved;
  direction/threshold work happens there).
- Refresh `models_saved/` — the Cycle 3 dump failed and left a 2-byte
  corrupt stub (see §1); a valid saved winner requires the next training
  run, after the picklable-factory + atomic-save fix.
- Data still runs through 2026-11-20; sessions 2026-11-23/24 are not yet in
  the project.

## 8. Viva one-liner

"Seed-ensembling — averaging predictions over seeds 42, 123 and 456 — did not
improve accuracy, but it proved the winner was not seed luck: the per-seed
spread was under 0.000004 while the model still only ties the no-change
baseline, so the honest result is unchanged, only more trustworthy."
