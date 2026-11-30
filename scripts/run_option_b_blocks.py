# =====================================================================
# SUPERSEDED 2026-11-27 — DO NOT RUN.
# This per-year-blocks design was the assistant's own proposal; the user
# never agreed to it. The user's actual Option B design is ONE combined
# training set and ONE complete retrain (train = 2008-2019 complete +
# Jan-Jun 2020-2025 + Jan-May 2026; validation Jul-Dec 2020-2023;
# calibration Jul-Dec 2024; test Jul-Dec 2025 + Jun-Nov 2026), approved
# by the user 2026-11-27 and implemented in scripts/run_option_b_chunked.py
# (results in results/option_b/). This file is kept only as a record of
# the discarded design.
# =====================================================================
"""Option B blocks experiment — the user's design, kept chronological.

The user's idea (clarified 2026-11-25): within each year, the EARLY months
(Jan-Jun) should feed training and the LATER months (Jul-Dec) should be
tested, so a test month never has a later training month inside its own
year (no "trained on October, tested on June" inversion).

Implemented as per-year blocks so the same rule also holds ACROSS years:
for each year Y in 2020..2026, the model is fitted ONLY on data up to
30 June of year Y, then scored on Jul-Dec of year Y. Every test row is
therefore predicted from strictly earlier data — this is an expanding
walk-forward with calendar-year blocks and a mid-year cutoff, and it
gives the model the freshest possible information (including the current
year's first half — the "recent trend" the user wants it to learn).

No model selection happens inside this experiment: the family is fixed in
advance as the Cycle 3 winner configuration (Stacking seed-ensemble x3,
shrinkage x0.25), compared against persistence on the same rows.

Results go to results/option_b_blocks/ — headline results are untouched.

Usage (from project root, inside .venv):
    python scripts/run_option_b_blocks.py
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from stockvision.config import ROOT, SETTINGS
from stockvision.features.engineer import FeatureEngineer
from stockvision.models import evaluator as ev
from stockvision.models.forecasters import (SeedEnsembleForecaster,
                                            ShrunkForecaster, make_stacking)
from stockvision.reliability.direction import balanced_accuracy

F = FeatureEngineer.FEATURES
SEEDS = (42, 123, 456)
SHRINKAGE = 0.25
YEARS = range(2020, 2027)


def main() -> None:
    t0 = time.time()
    panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
    panel = panel[panel.groupby("symbol")["date"].transform("count") >= SETTINGS.min_rows_per_symbol]
    featured = FeatureEngineer().build_panel(panel)
    print(f"[features] panel: {len(featured)} rows")

    out_dir = ROOT / "results" / "option_b_blocks"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, per_year = [], {}
    for year in YEARS:
        cut = pd.Timestamp(f"{year}-06-30")
        train = featured[featured["date"] <= cut].dropna(subset=["target_return"]).reset_index(drop=True)
        test = featured[(featured["date"] > cut) & (featured["date"] <= pd.Timestamp(f"{year}-12-31"))]
        test = test.dropna(subset=["target_return"]).reset_index(drop=True)
        if len(test) == 0:
            print(f"[block {year}] no test rows, skipped")
            continue
        model = ShrunkForecaster(SeedEnsembleForecaster(make_stacking, SEEDS), SHRINKAGE)
        model.fit(train[F], train["target_return"], train["target_up"])
        pred = model.predict_return(test[F]); prob = model.predict_up_probability(test[F])
        y = test["target_return"].to_numpy()
        mae = float(np.mean(np.abs(y - pred)))
        base = float(np.mean(np.abs(y)))
        clf_dir = (prob > 0.5).astype(int)  # same convention as the pipeline's classifier metrics
        per_year[str(year)] = {
            "train_rows": int(len(train)), "test_rows": int(len(test)),
            "mae": mae, "persistence_mae": base,
            "skill_vs_persistence": ev.skill_vs_persistence(mae, base),
            "direction_accuracy_classifier": float(np.mean(clf_dir == test["target_up"].to_numpy())),
            "balanced_accuracy_classifier": balanced_accuracy(test["target_up"].to_numpy(), clf_dir),
        }
        frames.append(pd.DataFrame({
            "model": model.name, "split": f"block_{year}", "symbol": test["symbol"].to_numpy(),
            "date": test["date"].to_numpy(), "target_return": y,
            "target_up": test["target_up"].to_numpy(), "pred_return": pred, "prob_up": prob}))
        print(f"[block {year}] train={len(train)} test={len(test)} MAE={mae:.5f} "
              f"base={base:.5f} skill={per_year[str(year)]['skill_vs_persistence'] * 100:+.2f}% "
              f"balAcc={per_year[str(year)]['balanced_accuracy_classifier']:.3f}")

    preds = pd.concat(frames, ignore_index=True)
    preds.to_csv(out_dir / "predictions.csv", index=False)
    y = preds["target_return"].to_numpy(); pred = preds["pred_return"].to_numpy()
    prob = preds["prob_up"].to_numpy()
    clf_dir = (prob > 0.5).astype(int)
    pooled = {"mae": float(np.mean(np.abs(y - pred))), "persistence_mae": float(np.mean(np.abs(y))),
              "direction_accuracy_classifier": float(np.mean(clf_dir == preds["target_up"].to_numpy())),
              "balanced_accuracy_classifier": balanced_accuracy(preds["target_up"].to_numpy(), clf_dir)}
    pooled["skill_vs_persistence"] = ev.skill_vs_persistence(pooled["mae"], pooled["persistence_mae"])
    summary = {"experiment": "option_b_per_year_blocks", "family": "Stacking [seed-ensemble x3] x0.25 (fixed in advance)",
               "years": list(YEARS), "per_year": per_year, "pooled": pooled,
               "runtime_seconds": round(time.time() - t0, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n================ OPTION B BLOCKS — POOLED ================")
    print(json.dumps(pooled, indent=2))


if __name__ == "__main__":
    main()
