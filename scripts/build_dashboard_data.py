"""Build the all-models dashboard data (post-Cycle 3 direction fix).

For every candidate model this script computes, on the headline
60/15/5/20 chronological splits:
  * an isotonic probability calibrator fitted on the CALIBRATION split
    (from the train-fitted model),
  * a direction threshold tuned on VALIDATION with the fine-grid +
    plateau-centre rule (reliability.direction.tune_threshold) applied to
    calibrated probabilities,
  * the model's validation track record under that fixed rule,
  * a latest next-session forecast per symbol from the model refitted on
    train+validation (the pipeline's own final-fit convention).

Direction is owned by the classifier (calibrated P(up) vs the tuned
threshold); the regressor owns magnitude (predicted return / price).
Where the two disagree in sign the forecast is flagged mixed_signals —
the dashboard shows the conflict instead of a signed return contradicting
the stated direction.

Output: results/dashboard_models.json (headline results are not touched).

Usage (from project root, inside .venv):
    python scripts/build_dashboard_data.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from stockvision.ai.extras import ProbabilityCalibrator
from stockvision.config import ROOT, SETTINGS
from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer
from stockvision.models import evaluator as ev
from stockvision.models.forecasters import (PersistenceForecaster,
                                            SeedEnsembleForecaster,
                                            ShrunkForecaster, make_lightgbm,
                                            make_random_forest, make_stacking,
                                            make_xgboost)
from stockvision.reliability.direction import (balanced_accuracy,
                                               certainty_from_prob,
                                               direction_from_prob,
                                               tune_threshold)

F = FeatureEngineer.FEATURES
SEEDS = (42, 123, 456)
SHRINKAGE = 0.25  # the Cycle 3 winner configuration


def latest_row(featured: pd.DataFrame, symbol: str) -> tuple[pd.DataFrame, float, str]:
    g = featured[featured["symbol"] == symbol].sort_values("date")
    last = g.iloc[-1]
    row = pd.DataFrame([last[F].to_numpy(dtype=float)], columns=F)
    return row, float(last["adj_close"]), str(last["date"].date())


def main() -> None:
    panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
    panel = panel[panel.groupby("symbol")["date"].transform("count") >= SETTINGS.min_rows_per_symbol]
    featured = FeatureEngineer().build_panel(panel)
    splits = ChronologicalSplitter(SETTINGS.split).split(featured)
    train, val, cal = splits["train"], splits["validation"], splits["calibration"]
    dev = pd.concat([train, val], ignore_index=True)
    print(f"[split] train={len(train)} val={len(val)} cal={len(cal)} dev={len(dev)}")

    winner_name = json.loads((SETTINGS.results_dir / "experiment_results.json")
                             .read_text())["winner_model"]
    stacking_name = SeedEnsembleForecaster(make_stacking, SEEDS).name

    families = [
        ("persistence", "Persistence (baseline)", None),
        ("rf", SeedEnsembleForecaster(make_random_forest, SEEDS).name, make_random_forest),
        ("xgb", SeedEnsembleForecaster(make_xgboost, SEEDS).name, make_xgboost),
        ("lgbm", SeedEnsembleForecaster(make_lightgbm, SEEDS).name, make_lightgbm),
        ("stacking", stacking_name, make_stacking),
    ]

    models_meta: list[dict] = []
    per_symbol: dict[str, list[dict]] = {s: [] for s in SETTINGS.symbols}
    as_of: dict[str, str] = {}

    for key, name, factory in families:
        variants = [(name, 1.0, False)]
        if key == "stacking":
            variants.append((winner_name, SHRINKAGE, True))  # winner configuration

        if factory is None:  # Persistence: constant base-rate probability
            m_train = PersistenceForecaster(SEEDS[0]).fit(train[F], train["target_return"], train["target_up"])
            m_dev = PersistenceForecaster(SEEDS[0]).fit(dev[F], dev["target_return"], dev["target_up"])
            calibrator = None
            threshold = {"argmax_threshold": 0.5, "plateau_from": 0.300, "plateau_to": 0.700,
                         "plateau_centre": 0.5, "note": "constant base-rate probability; threshold fixed at 0.5"}
            brier = {"before": None, "after": None}
        else:
            m_train = SeedEnsembleForecaster(factory, SEEDS).fit(train[F], train["target_return"], train["target_up"])
            cal_prob = m_train.predict_up_probability(cal[F])
            calibrator = ProbabilityCalibrator().fit(cal_prob, cal["target_up"])
            brier = {"before": ProbabilityCalibrator.brier(cal_prob, cal["target_up"]),
                     "after": ProbabilityCalibrator.brier(calibrator.predict(cal_prob), cal["target_up"])}
            val_prob_cal = calibrator.predict(m_train.predict_up_probability(val[F]))
            tuned = tune_threshold(val_prob_cal, val["target_up"].to_numpy())
            threshold = {k: tuned[k] for k in ("argmax_threshold", "argmax_balanced_accuracy",
                                               "plateau_from", "plateau_to", "plateau_centre",
                                               "centre_balanced_accuracy")}
            m_dev = SeedEnsembleForecaster(factory, SEEDS).fit(dev[F], dev["target_return"], dev["target_up"])
            print(f"[fit] {name}: threshold centre={threshold['plateau_centre']:.3f} "
                  f"brier {brier['before']:.4f} -> {brier['after']:.4f}")

        # Validation track record (train-fitted model, fixed rule)
        val_pred = m_train.predict_return(val[F])
        if calibrator is None:
            val_prob = m_train.predict_up_probability(val[F])
        else:
            val_prob = calibrator.predict(m_train.predict_up_probability(val[F]))
        val_dir = direction_from_prob(val_prob, threshold["plateau_centre"])
        track = {
            "mae_return": float(np.mean(np.abs(val["target_return"].to_numpy() - val_pred))),
            "direction_accuracy_fixed_rule": float(np.mean((val_dir == "UP").astype(int) == val["target_up"].to_numpy())),
            "balanced_accuracy_fixed_rule": balanced_accuracy(val["target_up"].to_numpy(), (val_dir == "UP").astype(int)),
            "balanced_accuracy_raw_0.5": balanced_accuracy(val["target_up"].to_numpy(), (val_prob >= 0.5).astype(int)),
        }

        for disp_name, factor, recommended in variants:
            models_meta.append({
                "model": disp_name, "recommended": recommended,
                "threshold": threshold, "calibration_brier_calibration_split": brier,
                "validation": {**track,
                               "mae_return": float(np.mean(np.abs(
                                   val["target_return"].to_numpy() - factor * val_pred)))},
            })
            for sym in SETTINGS.symbols:
                row, last_close, date_str = latest_row(featured, sym)
                as_of[sym] = date_str
                pred_ret = float(m_dev.predict_return(row)[0]) * factor
                prob_raw = float(m_dev.predict_up_probability(row)[0])
                prob_cal = float(calibrator.predict([prob_raw])[0]) if calibrator is not None else prob_raw
                direction = str(direction_from_prob([prob_cal], threshold["plateau_centre"])[0])
                certainty = float(certainty_from_prob([prob_cal], [direction])[0])
                reg_dir = "UP" if pred_ret > 0 else "DOWN"
                per_symbol[sym].append({
                    "model": disp_name, "recommended": recommended,
                    "predicted_return": pred_ret,
                    "predicted_price_pkr": round(last_close * float(np.exp(pred_ret)), 2),
                    "last_close_pkr": round(last_close, 2),
                    "prob_up_calibrated": prob_cal,
                    "direction": direction, "certainty": certainty,
                    "regressor_direction": reg_dir,
                    "mixed_signals": bool(reg_dir != direction),
                })
        print(f"[done] {name}")

    out = {
        "winner_model": winner_name,
        "method": {
            "direction_owner": "classifier — calibrated P(up) vs a validation-tuned threshold",
            "threshold_rule": "fine grid 0.300-0.700 step 0.001 on validation, maximising balanced accuracy; operating point = centre of the widest plateau within 0.002 of the best",
            "calibration": "isotonic, fitted on the calibration split only (train-fitted model), applied to validation for threshold tuning and to the dev-fitted model for live forecasts",
            "magnitude_owner": "regressor — predicted return and price; shrinkage x0.25 applies to the winner configuration only",
            "mixed_signals": "regressor sign and classifier direction disagree: the forecast is flagged, never silently contradicted",
            "disclosure": "Thresholds and calibrators use development data only (train/validation/calibration). The test split is not used anywhere in this file.",
        },
        "models": models_meta,
        "symbols": {sym: {"as_of": as_of[sym], "models": rows} for sym, rows in per_symbol.items()},
    }
    out_path = SETTINGS.results_dir / "dashboard_models.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[save] {out_path} ({len(models_meta)} model rows, {len(per_symbol)} symbols)")


if __name__ == "__main__":
    main()
