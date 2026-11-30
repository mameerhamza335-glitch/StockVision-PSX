# Survey Techniques Experiment — Final Report

**Date:** 2026-11-25 (results file written 06:36:47 UTC)
**Source:** `results/survey_techniques_results.json`, `reports/survey_techniques_run.log`, `reports/survey_techniques_part2.log`
**Judging rule (set before the experiments):** validation MAE only; test never touched. A variant is adopted only if its validation MAE beats the reference winner (Random Forest ×0.25, validation MAE 0.013192) by a meaningful margin. Differences below 0.00001 are noise, not a win.

## Reference

| Model | Validation MAE |
|---|---|
| Winner — Random Forest ×0.25 (published reference) | 0.013192 |
| Persistence (no-change baseline, validation) | 0.013205 |
| Random Forest raw (no shrinkage, validation) | 0.013232 |

The baseline re-run inside this experiment reproduced the winner almost exactly (0.013192 in the re-run vs 0.013192 published; the re-run's own 23-feature baseline scored 0.013192 at ×0.25), so the experiment setup is verified.

## Results — all variants, validation only

| Variant | Val MAE ×0.25 | Diff vs winner 0.013192 | Val MAE raw (×1.0) | Direction acc. ×0.25 | Balanced acc. ×0.25 | Balanced acc. (classifier) |
|---|---|---|---|---|---|---|
| Baseline — 23 features | 0.013192 | −0.0000006 | 0.013231 | 51.06% | 51.81% | 50.62% |
| A — Causal wavelet features | 0.013192 | −0.0000001 | 0.013233 | 51.29% | 51.75% | 50.62% |
| B — Cross-asset (USD/PKR + Brent oil) | 0.013227 | **+0.0000347 (worse)** | 0.013369 | 49.94% | 51.37% | 50.61% |
| C — Causal regime features | 0.013192 | −0.0000006 | 0.013231 | 51.07% | 51.82% | 50.65% |
| D — Dynamic feature selection, top-16 | 0.013190 | −0.0000027 | 0.013225 | 51.10% | 51.89% | 50.69% |
| D — Dynamic feature selection, top-12 | 0.013190 | −0.0000023 | 0.013226 | 50.47% | 51.39% | 50.88% |

Notes:
- B was first run on 2026-11-25 05:57 UTC and failed on a date-format merge error (`incompatible merge keys [0] dtype('<M8[us]') and dtype('<M8[s]')`). The dtype was fixed and B was re-run successfully in part 2 (runtime 373.8 s). Its result above is the successful re-run, not the failure.
- B's validation set is slightly smaller (n_val 8,133; n_train 28,789) than the others (n_val 8,421; n_train 30,404), because the cross-asset series starts later. Even allowing for that, B is worse at every shrinkage level, including raw.
- D_top16 is the best number in the table at every shrinkage level (×0.25: 0.013190; ×0.5: 0.013187; ×0.75: 0.013199), but its advantage over the winner is 0.0000027 — about a quarter of the 0.00001 noise threshold, i.e. a 0.02% relative difference. The same size of difference appears between two re-runs of the identical baseline, so it is not evidence of a real improvement.

## Feature ranking (validation, from variant D)

1. ret_1, 2. close_pos_in_range, 3. ret_5, 4. turnover_log, 5. dist_ma50, 6. ret_3, 7. range_ma5, 8. range_pct, 9. dist_ma20, 10. vol_chg_5, 11. ret_2, 12. ma_ratio_5_20, 13. vol_ma_ratio, 14. vol_5, 15. mom_20, 16. overnight_gap, 17. mom_10, 18. ma_ratio_10_50, 19. ret_10, 20. ret_20, 21. rsi_14, 22. vol_20, 23. vol_regime

## Verdict — nothing adopted

**No technique is adopted.** Causal wavelet, causal regime and dynamic feature selection (top-16 and top-12) all land within noise of the current winner; cross-asset features make validation MAE clearly worse. The model, the pipeline and the ZIP stay unchanged — this experiment changes no code and no forecast.

This is the same honest pattern the literature survey found: on a leakage-free protocol, the sound techniques do not move next-day direction/MAE beyond noise, and the honest state of the art sits around 49–54% balanced accuracy.

## Viva one-liner

*"Sir, I tested four sound techniques from the 2020–2026 survey — causal wavelets, cross-asset USD/PKR and oil features, causal regimes, and dynamic feature selection — under our own validation-only protocol. None beat the winner by more than noise (best difference 0.0000027, below our 0.00001 threshold), and cross-asset features made it worse, so I adopted none of them and the model is unchanged."*
