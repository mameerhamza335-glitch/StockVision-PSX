"""Stage 8 — final evaluation on the FRESH holdout (sessions after
the frozen cutoff). Run this ONCE, only after the champion has been
frozen, on the PC:

    python scripts/run_final_evaluation.py

Guards (by design — the script refuses to run out of order):
  1. FROZEN_CHAMPION.json must exist at the project root. It is
     created AFTER the expanded runs' validation results are
     reviewed: family, feature list, shrinkage, direction threshold
     and the cutoff are fixed there and never changed afterwards.
     (See FROZEN_CHAMPION_TEMPLATE.json for the format.)
  2. Fresh data is downloaded into data/final_holdout/ — the
     project's frozen panel (data/raw/psx_panel.csv) is never
     overwritten by this script.
  3. If no sessions exist after the cutoff yet, the script exits
     without evaluating anything.

Protocol: fit the frozen configuration on pre-cutoff data only
(a chronological tail of it serves as the conformal calibration
slice), refit on all pre-cutoff data, then score the holdout
exactly once against persistence on the same rows.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from stockvision.config import ROOT, SETTINGS
from stockvision.data.dataset import PSXDataDownloader
from stockvision.features.engineer import FeatureEngineer
from stockvision.models.forecasters import (SeedEnsembleForecaster,
                                            ShrunkForecaster,
                                            make_catboost, make_lightgbm,
                                            make_random_forest,
                                            make_stacking_forecaster,
                                            make_xgboost)
from stockvision.pipeline.train_pipeline import SEEDS
from stockvision.reliability.conformal import SplitConformalCalibrator
from stockvision.reliability.direction import (balanced_accuracy,
                                               direction_from_prob)

FACTORIES = {"random_forest": make_random_forest, "xgboost": make_xgboost,
             "lightgbm": make_lightgbm, "catboost": make_catboost,
             "stacking": make_stacking_forecaster}
FREEZE_PATH = ROOT / "FROZEN_CHAMPION.json"


def _build(freeze: dict):
    factory = FACTORIES[freeze["family"]]
    model = SeedEnsembleForecaster(factory, SEEDS)
    factor = float(freeze.get("shrinkage", 1.0))
    if factor != 1.0:
        model = ShrunkForecaster(model, factor)
    return model


def main() -> int:
    if not FREEZE_PATH.exists():
        print("STOP: FROZEN_CHAMPION.json not found at the project root.\n"
              "The champion must be frozen BEFORE any fresh data is "
              "downloaded.\nCreate it from FROZEN_CHAMPION_TEMPLATE.json "
              "after the expanded runs'\nvalidation results have been "
              "reviewed. Nothing was downloaded or evaluated.")
        return 2
    freeze = json.loads(FREEZE_PATH.read_text())
    if freeze["family"] not in FACTORIES:
        print(f"STOP: unknown family '{freeze['family']}' in the freeze file.")
        return 2
    cutoff = pd.Timestamp(freeze["holdout_cutoff"])
    feats = list(freeze["features"])
    threshold = float(freeze["direction_threshold"])
    print(f"[freeze] family={freeze['family']} shrinkage="
          f"{freeze.get('shrinkage', 1.0)} threshold={threshold} "
          f"cutoff={freeze['holdout_cutoff']} frozen_at={freeze.get('frozen_at')}")

    holdout_dir = ROOT / "data" / "final_holdout"
    print(f"[data] downloading fresh panel into {holdout_dir} ...")
    panel, manifest = PSXDataDownloader(holdout_dir).download_all(
        SETTINGS.symbols, SETTINGS.history_period)
    if panel.empty:
        print("STOP: download returned no data. Nothing evaluated.")
        return 3
    featured = FeatureEngineer().build_panel(panel)
    pre = featured[featured["date"] <= cutoff].reset_index(drop=True)
    hold = featured[featured["date"] > cutoff].reset_index(drop=True)
    print(f"[data] pre-cutoff rows={len(pre)}  holdout rows={len(hold)}")
    if len(hold) == 0:
        print("STOP: no sessions after the cutoff yet — the holdout is "
              "not ready. Nothing was evaluated.")
        return 3

    dates = np.sort(pre["date"].unique())
    n_cal = max(1, int(round(len(dates) * float(
        freeze.get("calibration_fraction", 0.05)))))
    cal_dates = set(dates[-n_cal:])
    fit_part = pre[~pre["date"].isin(cal_dates)].reset_index(drop=True)
    cal_part = pre[pre["date"].isin(cal_dates)].reset_index(drop=True)

    cal_model = _build(freeze)
    cal_model.fit(fit_part[feats], fit_part["target_return"],
                  fit_part["target_up"])
    cal_pred = cal_model.predict_return(cal_part[feats])
    conformal = SplitConformalCalibrator(level=0.90).fit(
        cal_part["target_return"].to_numpy() - cal_pred)
    print(f"[calibration] n={conformal.n_} half-width={conformal.half_width_:.5f}")

    model = _build(freeze)
    model.fit(pre[feats], pre["target_return"], pre["target_up"])
    pred = model.predict_return(hold[feats])
    prob = model.predict_up_probability(hold[feats])
    y = hold["target_return"].to_numpy()
    direction = direction_from_prob(prob, threshold)
    y_dir = np.where(y > 0, "UP", "DOWN")
    lo = pred - conformal.half_width_
    hi = pred + conformal.half_width_
    per_symbol = {}
    for sym, g in hold.assign(pred=pred).groupby("symbol"):
        e = np.abs(g["target_return"].to_numpy() - g["pred"].to_numpy())
        per_symbol[sym] = {
            "n": int(len(g)), "mae": float(e.mean()),
            "skill_pct": float((1.0 - e.mean() / np.abs(
                g["target_return"].to_numpy()).mean()) * 100.0)}
    out = {
        "stage": "8_final_holdout",
        "freeze": freeze,
        "freeze_file_sha256": hashlib.sha256(
            FREEZE_PATH.read_bytes()).hexdigest(),
        "download_manifest_sha256": manifest.get("dataset_sha256"),
        "holdout_period": [str(hold["date"].min().date()),
                           str(hold["date"].max().date())],
        "n_holdout_rows": int(len(hold)),
        "mae": float(np.mean(np.abs(y - pred))),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "persistence_mae": float(np.mean(np.abs(y))),
        "skill_pct": float((1.0 - np.mean(np.abs(y - pred))
                             / np.mean(np.abs(y))) * 100.0),
        "direction_accuracy": float(np.mean(direction == y_dir)),
        "balanced_accuracy": float(balanced_accuracy(
            (y > 0).astype(int), (direction == "UP").astype(int))),
        "interval_coverage_90": float(np.mean((y >= lo) & (y <= hi))),
        "conformal_half_width": float(conformal.half_width_),
        "per_symbol": per_symbol,
        "note": "Single evaluation of the frozen configuration on "
                "sessions after the freeze cutoff. The conformal "
                "half-width comes from the pre-cutoff calibration "
                "slice fitted model, applied to the refit model — "
                "the standard split-conformal approximation.",
    }
    dest = ROOT / "results" / "final"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "holdout_evaluation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("holdout_period", "n_holdout_rows",
                                          "mae", "persistence_mae",
                                          "skill_pct", "direction_accuracy",
                                          "balanced_accuracy",
                                          "interval_coverage_90")}, indent=2))
    print("saved:", dest / "holdout_evaluation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
