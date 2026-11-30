"""Stage 1 — Target experiments A-D (which target should the model learn?).

Compares four prediction targets under ONE protocol — headline
chronological splits (with the Stage 0 target-date purge), same model
families, selection on VALIDATION only:

  A  log return (the project's primary target)
  B  direct adjusted close price
  C  volatility-normalised return  r / sigma_t
  D  market-relative return        r - mkt (12-symbol equal-weight proxy)

Every variant is converted back to an implied next-session log return
(stockvision.features.targets.implied_return) and scored in that ONE
common space against persistence (implied persistence return = 0 for
every variant). The test split is evaluated ONCE, after a dev refit of
each target's validation-best family, and is reported as experiment
diagnosis: adoption of a target follows the VALIDATION ranking, never
the test ranking. Variant D's implied return uses the disclosed
market-flat assumption (tomorrow's market return forecast as 0).

Direction classification is deliberately NOT part of this stage (the
classifier head is trained on the absolute direction only as a passenger;
its probabilities are unused here) — direction gets its own track in
Stage 3.

Variant B additionally receives today's adj_close as an input feature:
the 23 standard features are returns/ratios and carry no price LEVEL, so
a direct-price model built from them alone cannot know today's price.
Lagged price is the standard input for direct price models; it is known
at t, so this is causal, not leakage. (Smoke-run evidence for why this
matters: without the level input, variant B's implied-return MAE was
0.80 — the model was predicting training-era price levels blind.)

Usage:
    python scripts/run_target_experiments.py            # full run (PC)
    python scripts/run_target_experiments.py --smoke    # small fast check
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
from stockvision.features.targets import (TARGETS, TARGET_COLUMNS,
                                          add_target_variants, implied_return)
from stockvision.models.forecasters import (SeedEnsembleForecaster,
                                            make_random_forest, make_stacking_forecaster)
from stockvision.pipeline.train_pipeline import SEEDS

F = FeatureEngineer.FEATURES


def _mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def _features_for(target: str) -> list:
    """Variant B gets today's price level on top of the ratio features."""
    return F + ["adj_close"] if target == "B_price" else F


def _eval_split(model, target: str, df: pd.DataFrame) -> dict:
    col = TARGET_COLUMNS[target]
    d = df.dropna(subset=[col, "target_return"]).reset_index(drop=True)
    pred = model.predict_return(d[_features_for(target)])
    imp = implied_return(target, pred, d)
    y = d["target_return"].to_numpy()
    base = _mae(y, np.zeros(len(d)))
    mae = _mae(y, imp)
    return {"n": int(len(d)), "implied_mae": mae, "baseline_mae": base,
            "skill_pct": (1.0 - mae / base) * 100.0 if base else 0.0,
            "native_mae": _mae(d[col].to_numpy(), pred),
            "regressor_sign_dir_acc": float(np.mean((imp > 0) == (y > 0)))}


def _fit(factory, seeds, df: pd.DataFrame, target: str):
    col = TARGET_COLUMNS[target]
    tr = df.dropna(subset=[col]).reset_index(drop=True)
    model = (SeedEnsembleForecaster(factory, seeds) if len(seeds) > 1
             else factory(seeds[0]))
    # The regressor learns the variant target; the classifier head is a
    # passenger trained on the absolute direction and unused in Stage 1.
    model.fit(tr[_features_for(target)], tr[col], tr["target_up"])
    return model


def run(smoke: bool) -> dict:
    panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
    panel = panel[panel.groupby("symbol")["date"].transform("count")
                  >= SETTINGS.min_rows_per_symbol]
    if smoke:
        panel = panel[panel["date"] <= "2016-12-31"]
    featured = add_target_variants(FeatureEngineer().build_panel(panel))
    splits = ChronologicalSplitter(SETTINGS.split).split(featured)
    train, val, test = splits["train"], splits["validation"], splits["test"]
    families = ({"Random Forest": (make_random_forest, (42,))} if smoke else
                {"Random Forest": (make_random_forest, SEEDS),
                 "Stacking": (make_stacking_forecaster, SEEDS)})
    results: dict = {"stage": "1_target_experiments", "smoke": smoke,
                     "cutoffs": splits["_cutoffs"],
                     "rows": {k: int(len(splits[k])) for k in
                              ("train", "validation", "calibration", "test")},
                     "validation": {}, "test": {},
                     "notes": [
                         "Selection on validation only; test is diagnosis.",
                         "Variant D implied return uses the market-flat assumption.",
                         "Variant B inputs add today's adj_close (level) to the 23 ratio features.",
                         "Common baseline: persistence implied return = 0 for all variants.",
                     ]}
    best: dict[str, str] = {}
    for target in TARGETS:
        col = TARGET_COLUMNS[target]
        results["validation"][target] = {}
        for fam_name, (factory, seeds) in families.items():
            model = _fit(factory, seeds, train, target)
            m = _eval_split(model, target, val)
            results["validation"][target][fam_name] = m
            print(f"[val] {target} / {fam_name}: implied MAE "
                  f"{m['implied_mae']:.6f}  skill {m['skill_pct']:+.2f}%", flush=True)
        best[target] = min(results["validation"][target],
                           key=lambda k: results["validation"][target][k]["implied_mae"])
    results["validation_best_family"] = best
    results["validation_winner"] = min(
        TARGETS, key=lambda t: results["validation"][t][best[t]]["implied_mae"])
    if not smoke:
        dev = pd.concat([train, val], ignore_index=True)
        for target in TARGETS:
            factory, seeds = families[best[target]]
            model = _fit(factory, seeds, dev, target)
            m = _eval_split(model, target, test)
            results["test"][target] = {best[target]: m}
            print(f"[test] {target} / {best[target]}: implied MAE "
                  f"{m['implied_mae']:.6f}  skill {m['skill_pct']:+.2f}%", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    res = run(args.smoke)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    out = (ROOT / "results" / "target_experiments"
           / ("smoke_results.json" if args.smoke else "experiment_results.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print("validation winner:", res["validation_winner"])
    print("saved:", out)


if __name__ == "__main__":
    main()
