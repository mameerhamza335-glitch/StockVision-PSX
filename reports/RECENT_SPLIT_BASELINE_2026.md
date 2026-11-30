# Recent-split fair-comparison baseline — Cycle 3 winner on the SAME 2026 rows

Prepared 2026-11-26 ~12:40 PKT, before the recent-split run finished.
Recomputed from `results/predictions.csv` (Cycle 3, 2026-11-25) with the
project's own evaluator definitions (`src/stockvision/models/evaluator.py`).
Full numbers: `reports/recent_split_baseline_2026.json`.

## What this is

The recent-split experiment (Option A: train ≤2023, validation 2024,
calibration 2025, test 2026) will be judged against the Cycle 3 headline
winner **on the same 2026 rows** — not against the headline full-test
numbers (2023–2026), which cover a different, easier period.

Rows: winner = Stacking (RF+XGB+LGBM+ET, Ridge meta) [seed-ensemble x3] x0.25,
split = test, date ≥ 2026-01-01. **n = 2,736** (2,748 test rows minus each
symbol's final row, whose target is unknown — the pipeline drops those).
Dates 2026-01-01 → 2026-11-19, 12 symbols × 228 rows each.
2026 was 56.9% DOWN days (UP share 43.1%), so the majority baseline is 56.9%.

## Baseline: old training, on 2026 only

| Metric (2026 rows) | Old winner (Cycle 3 training) |
|---|---|
| Test MAE | 0.014375 |
| Persistence MAE | 0.014353 |
| **Skill vs persistence** | **−0.155%** |
| RMSE | 0.022127 (persistence 0.022112) |
| Direction accuracy, regressor sign | 44.1% (balanced 48.9%) |
| Direction accuracy, classifier P(up)>0.5 | 57.2% (balanced 51.8%) |
| Brier score | 0.2457 |

For context, the same winner on the full headline test (n = 11,244):
MAE 0.015637, skill −0.025%, regressor-sign direction 48.3% /
balanced 50.4%, classifier direction 53.8% / balanced 51.3%.
So 2026 alone was a harder stretch for the old training than the
headline period as a whole — skill −0.155% vs −0.025%.

Two things worth knowing before the new numbers arrive:

1. **The regressor's sign was actively wrong in 2026** (44.1% direction,
   balanced 48.9%): it said UP on 84.8% of 2026 rows while 2026 was
   56.9% DOWN days. The classifier (UP only 10.3% of the time) did
   better: 57.2% raw — but that is barely above the 56.9% majority
   baseline; its balanced 51.8% is the honest figure. This is the same
   mixed-signals problem the direction fix is meant to address.
2. **Skill was negative on all 12 symbols** in 2026 (best HBL −0.04%,
   worst PSO −0.27%). There is no symbol where the old training beat
   persistence in 2026. So the bar for "recent training helped" is
   clean: the new run beats −0.155% skill on these same rows.

## Sanity check for when the new run lands

The new run's persistence test MAE on 2026 **must equal 0.014353**
(same rows, same definition). If it does not, the two runs are not
scoring the same rows and the comparison is invalid — stop and check
the split before quoting any improvement.
