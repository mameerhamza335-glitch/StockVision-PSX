"""Stage 2 — Multi-horizon forecasting (1 / 5 / 10 / 20 sessions).

One separate model per horizon, same protocol as the rest of the
project: headline chronological splits, horizon purge (a row is trained
and scored only in the split containing its horizon END date — see
stockvision.features.horizons), selection on VALIDATION only, test
evaluated ONCE after a dev refit and reported as diagnosis.

Per horizon and family the runner records, on validation: MAE of the
cumulative h-session log return, skill vs persistence (predict 0),
regressor-sign direction accuracy, and the classifier head's direction
accuracy + balanced accuracy (the classifier is trained per horizon on
that horizon's own direction label, so these numbers belong to the
horizon, not to the 1-day model).

Disclosed limitation: for h > 1 the outcomes of nearby rows overlap
(they share future sessions), so rows are not independent. Point
forecasts vs persistence remain a fair comparison; no independence
claim is made.

Usage:
    python scripts/run_horizon_experiments.py            # full run (PC)
    python scripts/run_horizon_experiments.py --smoke    # small fast check
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from stockvision.config import ROOT, SETTINGS
from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer
from stockvision.features.horizons import (HORIZONS, add_horizon_targets,
                                           apply_horizon_purge)
from stockvision.models.forecasters import (SeedEnsembleForecaster,
                                            make_random_forest, make_stacking_forecaster)
from stockvision.pipeline.train_pipeline import SEEDS

F = FeatureEngineer.FEATURES


def _mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def _eval_split(model, h: int, df: pd.DataFrame) -> dict:
    col = f"target_ret_h{h}"
    d = df.dropna(subset=[col]).reset_index(drop=True)
    pred = model.predict_return(d[F])
    prob = model.predict_up_probability(d[F])
    y = d[col].to_numpy()
    base = _mae(y, np.zeros(len(d)))
    mae = _mae(y, pred)
    y_up = (y > 0).astype(int)
    clf = (prob > 0.5).astype(int)
    tp = int(((clf == 1) & (y_up == 1)).sum()); fn = int(((clf == 0) & (y_up == 1)).sum())
    tn = int(((clf == 0) & (y_up == 0)).sum()); fp = int(((clf == 1) & (y_up == 0)).sum())
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    return {"n": int(len(d)), "mae": mae, "baseline_mae": base,
            "skill_pct": (1.0 - mae / base) * 100.0 if base else 0.0,
            "regressor_sign_dir_acc": float(np.mean((pred > 0) == (y > 0))),
            "classifier_dir_acc": float(np.mean(clf == y_up)),
            "classifier_balanced_acc": 0.5 * (tpr + tnr)}


def _fit(factory, seeds, df: pd.DataFrame, h: int):
    col = f"target_ret_h{h}"
    tr = df.dropna(subset=[col]).reset_index(drop=True)
    model = (SeedEnsembleForecaster(factory, seeds) if len(seeds) > 1
             else factory(seeds[0]))
    model.fit(tr[F], tr[col], tr[f"target_up_h{h}"].astype(int))
    return model


def run(smoke: bool) -> dict:
    panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
    panel = panel[panel.groupby("symbol")["date"].transform("count")
                  >= SETTINGS.min_rows_per_symbol]
    if smoke:
        panel = panel[panel["date"] <= "2016-12-31"]
    featured = add_horizon_targets(FeatureEngineer().build_panel(panel))
    splits = ChronologicalSplitter(SETTINGS.split).split(featured)
    families = ({"Random Forest": (make_random_forest, (42,))} if smoke else
                {"Random Forest": (make_random_forest, SEEDS),
                 "Stacking": (make_stacking_forecaster, SEEDS)})
    results: dict = {"stage": "2_multi_horizon", "smoke": smoke,
                     "cutoffs": splits["_cutoffs"],
                     "horizons": {},
                     "notes": [
                         "Selection on validation only; test is diagnosis.",
                         "Horizon purge: rows train/score only in the split containing the horizon end date.",
                         "For h > 1, nearby rows' outcomes overlap (not independent).",
                     ]}
    for h in HORIZONS:
        purged = apply_horizon_purge(splits, h)
        train, val, test = purged["train"], purged["validation"], purged["test"]
        entry: dict = {"rows_after_purge": {k: int(len(purged[k])) for k in
                                            ("train", "validation", "calibration", "test")},
                       "validation": {}, "test": {}}
        best, best_mae = None, None
        for fam_name, (factory, seeds) in families.items():
            model = _fit(factory, seeds, train, h)
            m = _eval_split(model, h, val)
            entry["validation"][fam_name] = m
            print(f"[val] h={h} / {fam_name}: MAE {m['mae']:.6f}  skill "
                  f"{m['skill_pct']:+.2f}%  clf bal-acc {m['classifier_balanced_acc']:.3f}",
                  flush=True)
            if best_mae is None or m["mae"] < best_mae:
                best, best_mae = fam_name, m["mae"]
        entry["validation_best_family"] = best
        if not smoke:
            dev = pd.concat([train, val], ignore_index=True)
            factory, seeds = families[best]
            model = _fit(factory, seeds, dev, h)
            m = _eval_split(model, h, test)
            entry["test"] = {best: m}
            print(f"[test] h={h} / {best}: MAE {m['mae']:.6f}  skill "
                  f"{m['skill_pct']:+.2f}%  clf bal-acc {m['classifier_balanced_acc']:.3f}",
                  flush=True)
        results["horizons"][str(h)] = entry
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    res = run(args.smoke)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    out = (ROOT / "results" / "horizon_experiments"
           / ("smoke_results.json" if args.smoke else "experiment_results.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print("saved:", out)


if __name__ == "__main__":
    main()
