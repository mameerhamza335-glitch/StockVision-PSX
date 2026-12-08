# Cycle 4 Report — Fine-Tuning, Validation-Only Search (2026-11-27)

## 1. What Cycle 4 did

A staged, validation-only hyperparameter search on the headline 60/15/5/20
chronological splits (the same splits as Cycles 1–3: train 2008-03-10 →
2019-08-15, 30,404 rows; validation 2019-08-16 → 2022-04-26, 8,421 rows;
calibration 2022-04-27 → 2023-03-20, 2,807 rows; test 2023-03-21 →
2026-11-20, 11,244 rows). Runtime 8,854.6 s (~2 h 28 m), 240 checkpointed
chunks through the chunked/resumable runner (`scripts/run_finetune_cycle.py`).
An earlier attempt died on a `TypeError` (RandomForest `max_depth` passed
twice via the kw override); the relaunched run completed cleanly —
`STATUS: COMPLETE`, no traceback. All results live in
`results/finetune_cycle/`; headline Cycle 3 results were never overwritten.

Staged design (selection never uses test):

- **Stage A** — per-family coarse grids, single seed (42), fitted on train,
  scored on validation MAE. The tuned kw overrides apply to the **return
  regressor only**; direction classifiers keep family defaults, as in
  Cycle 2c.
  - RF: base; `max_depth` 6 / 15 / None; `min_samples_leaf` 5 / 20 / 40;
    `max_features` 0.5; `n_estimators` 800.
  - XGBoost: base; `max_depth` 2 / 4 / 5; `learning_rate` 0.05;
    `learning_rate` 0.02 + `n_estimators` 800; `reg_lambda` 1 / 10 / 20;
    `subsample` 1.0; `colsample_bytree` 1.0; `min_child_weight` 5.
  - LightGBM: base; `num_leaves` 15 / 63; `learning_rate` 0.05;
    `learning_rate` 0.02 + `n_estimators` 800; `reg_lambda` 1 / 10 / 20;
    `min_child_samples` 40.
- **Stage B** — each family's best Stage-A config AND its baseline config,
  re-scored as seed-ensembles x3 (seeds 42/123/456) on validation, so seed
  luck is removed before any comparison.
- **Stage C** — Stacking variants via the checkpointed manual units: Ridge
  alpha {1, 50} with baseline members (alpha 10 is the incumbent's), and
  tuned members (Stage-A best config per family) at alpha 10.
- **Stage D** — the best Stacking variant completed to a seed-ensemble x3,
  head-to-head against the Cycle 3 incumbent's raw ensemble (validation MAE
  recomputed from `results/predictions.csv`), then a shrinkage re-check
  {0.25, 0.5, 0.75} wrapping the ORIGINAL winner (the fixed loop pattern).
  Promotion ONLY if the final validation MAE beats the incumbent winner's
  filed 0.0132033.
- **Stage E** (promoted only) — the new winner refit on train+validation,
  intervals calibrated on calibration, evaluated ONCE on test, with
  per-symbol metrics, gate ablation, walk-forward and latest forecasts.

## 2. Stage tables (validation MAE, lower is better)

### Stage A — single seed (42)

| Family | Best config | Val MAE | Baseline val MAE |
|---|---|---|---|
| RF | `max_features` 0.5 (mf05) | 0.0132255 | 0.0132306 |
| XGBoost | `colsample_bytree` 1.0 (col1) | 0.0132531 | 0.0132635 |
| LightGBM | `num_leaves` 15 (leaves15) | 0.0133036 | 0.0133704 |

Full Stage A (seed 42): RF — d6 0.0132301, d15 0.0132439, dnone 0.0133371,
leaf5 0.0132372, leaf20 0.0132271, leaf40 0.0132296, n800 0.0132337. XGB —
d2 0.0132818, d4 0.0133060, d5 0.0133413, lr05 0.0133010, lr02n800 0.0132626,
lam1 0.0132716, lam10 0.0132709, lam20 0.0132661, sub1 0.0132671,
mcw5 0.0132683. LGBM — leaves63 0.0134445, lr05 0.0134807, lr02n800 0.0133721,
lam1 0.0133670, lam10 0.0133484, lam20 0.0133748, mcs40 0.0133850. Every
single-seed difference between neighbouring configs is ~0.000001–0.00001:
the whole grid lives inside noise.

### Stage B — seed-ensemble x3 (mean of seeds 42/123/456)

| Family | Best config | Val MAE | Baseline val MAE |
|---|---|---|---|
| RF | mf05 (`max_features` 0.5) | 0.0132244 | 0.0132298 |
| XGBoost | col1 (`colsample_bytree` 1.0) | 0.0132561 | 0.0132624 |
| LightGBM | leaves15 (`num_leaves` 15) | 0.0132993 | 0.0133635 |

Per-seed MAEs: RF best 0.0132255 / 0.0132236 / 0.0132257; XGB best
0.0132531 / 0.0132625 / 0.0132632; LGBM best 0.0133036 / 0.0133086 /
0.0133004. Only LightGBM's tuned config is a clear (though small) win over
its baseline (~0.000064); RF and XGB tuned configs beat baseline by
~0.000005–0.000006, i.e. seed-noise size.

### Stage C — Stacking variants, single seed (42)

| Variant | Ridge alpha | Members | Val MAE |
|---|---|---|---|
| a1 | 1.0 | baseline | 0.0132257 |
| a50 | 50.0 | baseline | 0.0132153 |
| tuned_a10 | 10.0 | tuned (RF mf05, XGB col1, LGBM leaves15) | **0.0132034** |

### Stage D — final head-to-head (seed-ensemble x3)

| Finalist | Val MAE (raw ensemble) |
|---|---|
| RF best (mf05) | 0.0132244 |
| XGBoost best (col1) | 0.0132561 |
| LightGBM best (leaves15) | 0.0132993 |
| **Stacking tuned_a10** | **0.0132041** (per-seed 0.0132034 / 0.0132045 / 0.0132046) |
| Cycle 3 incumbent (raw) | 0.0132046 |
| Cycle 3 incumbent (final, x0.25) | 0.0132033 |
| Persistence (validation) | 0.0132054 |

Shrinkage re-check on the best new config (wrapping the original winner):

| Factor | Val MAE |
|---|---|
| 1.0 (raw) | 0.0132041 |
| 0.25 | 0.0132033 |
| **0.5** | **0.0132026** |
| 0.75 | 0.0132029 |

## 3. Decision and promotion — read the margin, not just the verdict

**Promoted: YES, by the rule.** Candidate final validation MAE 0.0132026
(Stacking tuned_a10, x0.5) beats the incumbent's filed final 0.0132033
(Stacking x0.25). New winner:
**Stacking (tuned variant tuned_a10) [seed-ensemble x3] x0.5** —
RF `max_features` 0.5, XGBoost `colsample_bytree` 1.0, LightGBM
`num_leaves` 15, Ridge alpha 10 — saved as a valid 1.89 GB
`models_saved/finetune_cycle/winner_model.joblib` (unlike Cycle 3's corrupt
2-byte stub).

**But the margin is noise, not an improvement.** The winning margin is
0.0000007 (0.0132033 − 0.0132026). The Stage D per-seed spread alone is
0.0000013 (0.0132034–0.0132046), and this project's seed spread is
~0.000001–0.000004. The shrinkage-factor choice is noise too (spread
0.0000015 across factors 0.25–1.0 — same lesson as the Cycle 3 diagnostic).
For scale: both the incumbent and the candidate beat persistence on
validation (0.0132054) by only ~0.000002–0.000003, also noise-level. The
honest verdict is **a practical tie with the incumbent**, promoted because
the pre-agreed rule says "beats the filed bar", not because the model got
better.

## 4. New winner on test (Stage E) — vs Cycle 3 incumbent

Because the config was promoted, it was evaluated once on test (11,244
rows, 2023-03-21 → 2026-11-20):

| Metric | Cycle 4 winner | Cycle 3 incumbent |
|---|---|---|
| Test MAE (return) | 0.0156422 | 0.015637 |
| Skill vs persistence | −0.06% | −0.03% |
| Test RMSE (return) | 0.04967 | — |
| Classifier direction accuracy | 54.0% | 53.8% |
| Classifier balanced accuracy | 51.5% | 51.3% |
| 90% interval coverage | 85.1% | 85.1% |
| Mean interval width | 0.0530 | — |
| Persistence test MAE | 0.0156329 | 0.0156329 |

The validation "win" did **not** carry to test: the tuned winner is
slightly *worse* than the Cycle 3 incumbent on test MAE and skill
(−0.06% vs −0.03%), with only trivially better classifier direction
(54.0% vs 53.8%). Per-symbol skill is positive on only 3 of 12 symbols
(FFC +0.03%, SEARL +0.02%, UBL +0.04%) and negative on the other 9
(worst SYS −0.24%).

Walk-forward (5 folds, tuned winner family): mean skill **−2.92%** (same
as Cycle 3), mean MAE 0.016153, mean direction 51.2%, mean balanced 51.5%.
Fold skills: −1.04%, +0.03%, −5.12%, −5.76%, −2.73%. Gate ablation:
coverage 1.0 with and without the gate, MAE unchanged.

Latest forecasts (as of 2026-11-20, all SUPPORTED): all 12 symbols say UP,
but 11 of 12 classifier P(up) values are below 0.5 — the mixed-signals
display issue from Cycle 3 is **still present**; the validation-threshold
direction fix is still pending and must be applied before these forecasts
are shown as-is.

## 5. Disclosure: this is a re-evaluation, not a pristine first look

The test period is the same one already used by Cycles 2–3. Selection
never used test — but the test numbers above are a disclosed re-evaluation
of a model family already selected against this period in earlier cycles,
not a first look at unseen data. Do not quote the test direction accuracy
(54.0%) or the validation margin (0.0000007) as an improvement.

## 6. What this means

Fine-tuning has hit the ceiling. A staged search over 30 configurations,
three seed-ensembles and four shrinkage factors moved validation MAE by
about 0.000001 — inside seed noise — and the "winner" then lost slightly
on test. The model's skill remains tied with persistence. Further gains
will need different information (features, data, or regime handling), not
more hyperparameters. The tuned kw overrides are filed in
`results/finetune_cycle/experiment_results.json` under `finetune` and in
`models_saved/finetune_cycle/winner_model.joblib`; the headline Cycle 3
results in `results/` are untouched.

Open follow-ups (not done in this run): the all-models dashboard and the
validation-threshold direction fix (with the mixed-signals flag), and
Option B per-year blocks — which follow the fine-tuning cycle, as agreed.

## 7. Viva one-liner

"We tune hyperparameters on validation only and never on test — and this
cycle proves why: the tuned config won validation by 0.0000007, which is
smaller than seed noise, and on test it was actually slightly worse than
the untuned incumbent."
