"""Recent-split experiment — tests the user's regime-change hypothesis.

Question (user, 2026-11-25): the headline protocol trains on 2008-2019.
Markets may behave differently in recent years, so would training on more
recent data improve the forecasts?

Design: SAME code, models, seed-ensemble rule and shrinkage rule as the
headline pipeline — only the calendar cutoffs move:
    train       <= 2023-12-31
    validation  2024
    calibration 2025
    test        2026 (2026-01-01 .. latest session)

This is a SEPARATE experiment: results are written to
results/recent_split/ (and the model to models_saved/recent_split/) so
the headline Cycle 3 results are never overwritten.

Disclosure: 2026 was inside the headline test period (2023-2026), so this
test is a disclosed re-evaluation of already-seen months, not a pristine
first look. The fair comparison is against the Cycle 3 winner's metrics
on the SAME 2026 rows, recomputable from results/predictions.csv.

Usage (from project root, inside .venv):
    python scripts/run_recent_split_experiment.py
"""
from __future__ import annotations
import dataclasses, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from stockvision.config import ROOT, SETTINGS
from stockvision.features.engineer import FeatureEngineer
from stockvision.pipeline.train_pipeline import TrainPipeline

TRAIN_END = pd.Timestamp("2023-12-31")
VAL_END = pd.Timestamp("2024-12-31")
CAL_END = pd.Timestamp("2025-12-31")


def recent_splits(featured: pd.DataFrame) -> dict:
    """Calendar-cutoff splits with the same conventions as
    ChronologicalSplitter: non-test segments drop rows whose target is
    unknown; the test segment keeps them (the pipeline drops them)."""
    cuts = {
        "train": featured[featured["date"] <= TRAIN_END],
        "validation": featured[(featured["date"] > TRAIN_END) & (featured["date"] <= VAL_END)],
        "calibration": featured[(featured["date"] > VAL_END) & (featured["date"] <= CAL_END)],
        "test": featured[featured["date"] > CAL_END],
    }
    out = {}
    for name, part in cuts.items():
        part = part.copy()
        if name != "test":
            part = part.dropna(subset=["target_return"])
        out[name] = part.reset_index(drop=True)
    out["_cutoffs"] = {k: (str(v["date"].min()), str(v["date"].max()))
                       for k, v in cuts.items() if len(v)}
    return out


def main() -> None:
    panel_path = SETTINGS.raw_dir / "psx_panel.csv"
    panel = pd.read_csv(panel_path, parse_dates=["date"])
    print(f"[data] loaded cached panel: {len(panel)} rows")
    panel = panel[panel.groupby("symbol")["date"].transform("count") >= SETTINGS.min_rows_per_symbol]

    featured = FeatureEngineer().build_panel(panel)
    print(f"[features] panel with causal features: {len(featured)} rows, {len(FeatureEngineer.FEATURES)} features")

    splits = recent_splits(featured)
    print(f"[split] cutoffs: {splits['_cutoffs']}")
    for k in ("train", "validation", "calibration", "test"):
        print(f"[split] {k}: {len(splits[k])} rows")

    settings = dataclasses.replace(
        SETTINGS,
        results_dir=ROOT / "results" / "recent_split",
        models_dir=ROOT / "models_saved" / "recent_split")
    results = TrainPipeline(settings).run(featured, splits)
    print("\n================ RECENT-SPLIT TEST (2026) ================")
    print(json.dumps(results["test_metrics"], indent=2))
    print(f"Winner: {results['winner_model']}")
    print(f"Gate ablation: {json.dumps(results['gate_ablation'])}")
    print(f"Walk-forward: {json.dumps({k: v for k, v in results['walk_forward'].items() if k != 'folds'})}")


if __name__ == "__main__":
    main()
