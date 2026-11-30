# Raw-vs-Shrunk Diagnostic — Cycle 3 winner (2026-11-25)

Promised before Cycle 3: after Cycle 3, run a separate raw-vs-shrunk diagnostic on
validation and test, the test part labelled **diagnosis-only, not selection**.
Done 2026-11-25 ~20:40 PKT, by recomputing from `results/predictions.csv`
(73,014 rows) — no retraining, no new run, so nothing in the project was changed.

## Method (why this is exact, not an estimate)

`ShrunkForecaster.predict_return` is a pure scaling: `factor * base.predict_return`
(`src/stockvision/models/forecasters.py:158`). The filed winner predictions are the
x0.25 ones, so raw = filed x4, x0.5 = filed x2, x0.75 = filed x3. Positive scaling
never changes a sign, so **direction accuracy is identical for every factor** —
this diagnostic is about return MAE/RMSE only.

Method check — the recomputation reproduces the pipeline's own tuning log to 9
decimals on all four validation points (see `results/raw_vs_shrunk_diagnostic.json`):
filed x1.0 = 0.013203299 = tuning-log shrinkage_0.25; filed x4.0 = 0.013204596 =
tuning-log raw stacking. The file and the method are both validated by that match.

## True shrinkage curve

Winner: Stacking (RF+XGB+LGBM+ET, Ridge meta) [seed-ensemble x3] x0.25.

### Validation (n = 8,421; persistence MAE 0.013205396)

| Factor | MAE | RMSE | Skill vs persistence |
|---|---|---|---|
| x0.00 (predict 0) | 0.013205396 | 0.019676 | 0.000% |
| **x0.25 (filed winner)** | 0.013203299 | 0.019657 | +0.016% |
| x0.50 | **0.013202724** | 0.019640 | +0.020% |
| x0.75 | 0.013203050 | 0.019625 | +0.018% |
| x1.00 raw | 0.013204596 | 0.019611 | +0.006% |

### Test — diagnosis only (n = 11,244; persistence MAE 0.015632908)

| Factor | MAE | RMSE | Skill vs persistence |
|---|---|---|---|
| x0.00 (predict 0) | 0.015632908 | 0.049690 | 0.000% |
| **x0.25 (filed winner)** | **0.015636823** | 0.049679 | −0.025% |
| x0.50 | 0.015641892 | 0.049670 | −0.057% |
| x0.75 | 0.015648610 | 0.049661 | −0.100% |
| x1.00 raw | 0.015657613 | 0.049653 | −0.158% |

### Per-symbol, test MAE (shrunk x0.25 vs raw)

Shrinkage helps 9 of 12 symbols; the 3 exceptions are noise-sized (≤ 0.000007):
EFERT −0.000014, FFC +0.000001, HBL −0.000033, LUCK −0.000041, MARI −0.000010,
MCB −0.000013, OGDC −0.000022, PPL −0.000027, PSO −0.000027, SEARL +0.000007,
SYS −0.000071, UBL +0.000002 (negative = shrinkage better).

## Honest conclusion

1. **Shrinkage itself is real but tiny.** On test it improves MAE by 0.000021 vs raw
   (0.015658 → 0.015637) and helps 9/12 symbols — but the shrunk winner still loses
   to persistence (0.015637 vs 0.015633). On validation the gain vs raw is only
   0.0000013. Shrinkage does not make the model beat the baseline.
2. **The factor choice (0.25 vs 0.5 vs 0.75) is noise.** Validation spread across the
   three factors is 0.0000006; test spread is 0.000012. Correctly labelled, validation's
   best factor is x0.5, not x0.25 — but that edge reverses on test, where x0.25 is best.
   No switch is justified; **keep x0.25**.
3. **RMSE goes the other way.** Raw has the best RMSE on both splits (validation
   0.019611, test 0.049653); more shrinkage = slightly worse RMSE. Shrinkage trades a
   little RMSE for a little MAE. Report MAE as the selection metric, as the pipeline does.

## Correction needed: the tuning log mislabels x0.5 and x0.75

In `src/stockvision/pipeline/train_pipeline.py` (Cycle 2b loop), each candidate is built
as `ShrunkForecaster(winner, factor)` — but `winner` is reassigned inside the loop once
x0.25 wins. So the "x0.5" candidate actually wraps the already-shrunk x0.25 winner
(effective factor 0.25 x 0.5 = **0.125**), and "x0.75" is really **0.1875**. Proof, from
the filed predictions: filed x0.5 = 0.013204083 = tuning-log "shrinkage_0.5" exactly;
filed x0.75 = 0.013203651 = tuning-log "shrinkage_0.75" exactly.

Consequences:
- `reports/CYCLE3_REPORT.md` §3 says "x0.25: 0.0132033 vs x0.5: 0.0132041 vs x0.75:
  0.0132037 vs raw: 0.0132046". The x0.5/x0.75 numbers there are the double-shrunk
  variants. True values: **x0.5: 0.0132027, x0.75: 0.0132031**. Correct sentence:
  "x0.25: 0.0132033 vs x0.5: 0.0132027 vs x0.75: 0.0132031 vs raw: 0.0132046 — all
  within 0.0000019, i.e. noise."
- The selection outcome is **not** overturned: x0.25 was tested first, against raw, and
  won fairly; the later candidates were mis-specified, not the winner. But the claim
  "shrinkage x0.25 re-won" is not quite right either — under correct labelling x0.5
  edges it on validation by 0.0000006. Say instead: "shrinkage re-won as a family;
  the factor choice among 0.25–0.75 is noise-level."
- Cycle 2's tuning log (`results/experiment_results_cycle2_backup.json`) shows the same
  pattern through the same loop code (0.25: 0.013192285, 0.5: 0.013197032,
  0.75: 0.013194078), so its x0.5/x0.75 numbers are **likely** the same mislabelling —
  but Cycle 3 overwrote `predictions.csv`, so Cycle 2 cannot be recomputed from disk.
  Do not quote Cycle 2's x0.5/x0.75 values in the viva without that caveat.
- Fix (before the next pipeline run, so a data refresh does not repeat it): score each
  shrinkage factor against the **original** winner (`base`), not the running `winner`
  — e.g. keep `base_winner` before the loop and build every candidate from it — and
  add a test asserting the tuning-log factors match the effective factors.

## Also found while checking (separate issue, not fixed here)

`models_saved/winner_model.joblib` is a **2-byte stub** (`pickle.load` fails:
`EOFError: Ran out of input`), not merely "not refreshed" as CYCLE3_REPORT §7 says —
it is the only file in `models_saved/`, dated 2026-11-25 14:28, i.e. the failed dump
overwrote whatever was there. Cause: the winner holds `SeedEnsembleForecaster`,
which stores `self.factory = lambda s: StackingForecaster(s)` — a lambda cannot be
pickled (`reports/cycle3_run.log:143`). The API is unaffected (it reads
`experiment_results.json`, never the .joblib), but the saved winner cannot be reloaded
for reuse. Fix direction: replace the lambda with a module-level factory function
and add a save/load round-trip test; a valid dump can only be produced by the next
training run, not from `predictions.csv`.

## Viva one-liner

"Shrinkage ko validation aur test dono par naapa — raw se behtar hai, lekin baseline
se phir bhi peeche hai; aur 0.25, 0.5, 0.75 ke darmiyan farq sirf noise hai, is liye
factor badalne ki koi wajah nahi — aur tuning log mein 0.5/0.75 ke numbers asal mein
double-shrunk thay, ye bhi report mein theek kar diya hai."
