"""Stage 5b — Announcement-event ablation on the 2021-2026 window.

Question: do official PSX announcement events (earnings / dividend /
material disclosures, from the inspected PSXpert announcements file)
improve next-session forecasts over the 23 price features alone?

Window: panel rows 2021-01-01 .. 2026-10-13 — the announcements'
verified coverage. Same discipline as the sentiment ablation:
chronological splits inside the window, arms differ ONLY in features,
selection on validation, test as diagnosis, lag-1 alignment (an
announcement dated d first enters the next session's row).

Usage:
    python scripts/run_event_experiments.py            # full (PC)
    python scripts/run_event_experiments.py --smoke    # small check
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
from stockvision.models.forecasters import (SeedEnsembleForecaster,
                                            make_random_forest,
                                            make_stacking_forecaster)
from stockvision.news.events import EVENT_FEATURES, add_event_features, load_announcements
from stockvision.pipeline.train_pipeline import SEEDS
from stockvision.reliability.direction import balanced_accuracy

F = FeatureEngineer.FEATURES
WIN_START, WIN_END = "2021-01-01", "2026-10-13"


def _score(frame, pred, prob) -> dict:
    y = frame["target_return"].to_numpy()
    mae = float(np.mean(np.abs(y - pred)))
    base = float(np.mean(np.abs(y)))
    return {"n": int(len(frame)), "mae": mae, "baseline_mae": base,
            "skill_pct": (1.0 - mae / base) * 100.0 if base else 0.0,
            "classifier_balanced_acc": balanced_accuracy(
                frame["target_up"].to_numpy(), (prob >= 0.5).astype(int))}


def _fit(factory, seeds, train, cols):
    m = (SeedEnsembleForecaster(factory, seeds) if len(seeds) > 1
         else factory(seeds[0]))
    m.fit(train[cols], train["target_return"], train["target_up"])
    return m


def run(smoke: bool) -> dict:
    panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
    panel = panel[panel.groupby("symbol")["date"].transform("count")
                  >= SETTINGS.min_rows_per_symbol]
    featured = FeatureEngineer().build_panel(panel)
    ann = load_announcements(ROOT / "data" / "news" / "psxpert"
                             / "kse100_corporate_announcements.csv")
    featured = add_event_features(featured, ann)
    end = "2023-12-31" if smoke else WIN_END
    window = featured[(featured["date"] >= WIN_START)
                      & (featured["date"] <= end)].reset_index(drop=True)
    splits = ChronologicalSplitter(SETTINGS.split).split(window)
    train, val = splits["train"], splits["validation"]
    test = splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
    dev = pd.concat([train, val], ignore_index=True)
    seeds = (42,) if smoke else SEEDS
    results: dict = {"stage": "5b_announcement_events", "smoke": smoke,
                     "window": [WIN_START, end], "cutoffs": splits["_cutoffs"],
                     "validation": {}, "test": {},
                     "notes": ["Announcements verified by inspection (20,884 rows, coverage 2021-2026); no event claim outside the window.",
                               "Lag-1 alignment: an announcement dated d first enters the NEXT session's row.",
                               "Arms differ only in features; selection on validation only."]}
    print("[coverage] validation rows with any event (5d):",
          float((val["evt_all_5"] > 0).mean()), flush=True)
    families = {"Random Forest": make_random_forest}
    if not smoke:
        families["Stacking"] = make_stacking_forecaster
    for fam_name, factory in families.items():
        for arm, cols in (("base", F), ("plus_events", F + EVENT_FEATURES)):
            m = _fit(factory, seeds, train, cols)
            vm = _score(val, m.predict_return(val[cols]),
                        m.predict_up_probability(val[cols]))
            results["validation"].setdefault(fam_name, {})[arm] = vm
            print(f"[val] {fam_name}/{arm}: MAE {vm['mae']:.6f}  skill "
                  f"{vm['skill_pct']:+.2f}%  bal-acc {vm['classifier_balanced_acc']:.3f}",
                  flush=True)
            if not smoke:
                m2 = _fit(factory, seeds, dev, cols)
                tm = _score(test, m2.predict_return(test[cols]),
                            m2.predict_up_probability(test[cols]))
                results["test"].setdefault(fam_name, {})[arm] = tm
                print(f"[test] {fam_name}/{arm}: MAE {tm['mae']:.6f}  skill "
                      f"{tm['skill_pct']:+.2f}%", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    res = run(args.smoke)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    out = (ROOT / "results" / "events"
           / ("smoke_results.json" if args.smoke else "experiment_results.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print("saved:", out)


if __name__ == "__main__":
    main()
