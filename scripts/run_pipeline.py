"""One-command reproducible experiment.

Usage (from project root, inside .venv):
    python scripts/run_pipeline.py              # download (cached) + train + evaluate
    python scripts/run_pipeline.py --download   # force fresh download
    python scripts/run_pipeline.py --period 10y # try a specific history window

Outputs: data/raw/*.csv + manifest, results/experiment_results.json,
         results/experiment_manifest.json, models_saved/winner_model.joblib,
         data/processed/history.json (for the dashboard charts)
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from stockvision.config import SETTINGS
from stockvision.data.dataset import PSXDataDownloader
from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer
from stockvision.pipeline.train_pipeline import TrainPipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--period", default=SETTINGS.history_period)
    args = ap.parse_args()

    panel_path = SETTINGS.raw_dir / "psx_panel.csv"
    if args.download or not panel_path.exists():
        print(f"[data] downloading period={args.period} for {len(SETTINGS.symbols)} symbols ...")
        panel, manifest = PSXDataDownloader(SETTINGS.raw_dir).download_all(SETTINGS.symbols, args.period)
        print(f"[data] rows={len(panel)} symbols_ok={manifest['symbols_ok']} sha256={manifest['dataset_sha256'][:16]}...")
    else:
        panel = pd.read_csv(panel_path, parse_dates=["date"])
        print(f"[data] loaded cached panel: {len(panel)} rows")

    panel = panel[panel.groupby("symbol")["date"].transform("count") >= SETTINGS.min_rows_per_symbol]
    print(f"[data] symbols meeting >={SETTINGS.min_rows_per_symbol} rows: {sorted(panel['symbol'].unique())}")

    featured = FeatureEngineer().build_panel(panel)
    print(f"[features] panel with causal features: {len(featured)} rows, {len(FeatureEngineer.FEATURES)} features")

    # history.json for dashboard (last 500 closes per symbol, derived display data)
    SETTINGS.processed_dir.mkdir(parents=True, exist_ok=True)
    hist = {}
    for sym, g in panel.groupby("symbol"):
        g = g.sort_values("date").tail(500)
        hist[sym] = {"dates": [str(d.date()) for d in g["date"]], "close": [round(float(x), 2) for x in g["adj_close"]],
                     "volume": [int(x) for x in g["volume"]]}
    (SETTINGS.processed_dir / "history.json").write_text(json.dumps(hist))

    splits = ChronologicalSplitter(SETTINGS.split).split(featured)
    print(f"[split] cutoffs: {splits['_cutoffs']}")
    for k in ("train", "validation", "calibration", "test"):
        print(f"[split] {k}: {len(splits[k])} rows")

    results = TrainPipeline(SETTINGS).run(featured, splits)
    print("\n================ FINAL TEST (untouched, unseen) ================")
    print(json.dumps(results["test_metrics"], indent=2))
    print(f"Winner: {results['winner_model']}")
    print(f"Gate ablation: {json.dumps(results['gate_ablation'])}")
    print(f"Walk-forward: {json.dumps({k: v for k, v in results['walk_forward'].items() if k != 'folds'})}")


if __name__ == "__main__":
    main()
