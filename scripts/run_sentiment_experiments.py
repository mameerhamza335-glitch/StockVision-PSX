"""Stage 5 — News-sentiment ablation on the honestly covered window.

Question: do causally-aligned (lag-1) daily news-sentiment features
from CNH-PSX (The News International, CC BY 4.0) improve next-session
return forecasts over the project's 23 price features alone?

Design (same discipline as every other stage):
  * Evaluation window = the period the archive actually covers:
    panel rows dated <= 2018-08-31. Outside it there is NO sentiment
    feature claim — the archive simply does not exist there.
  * Chronological 60/15/5/20 splits inside the window, target-date
    purge, selection on VALIDATION only, test as diagnosis.
  * Arms differ ONLY in the feature set: base 23 vs base + 12
    sentiment features. Same models, same seeds, same rows.

The scorer is an input, not a detail: --scored points at a scored
headlines CSV produced by scripts/score_news_sentiment.py (lexicon or
FinBERT). The results record which scorer produced them.

Usage:
    python scripts/run_sentiment_experiments.py --scored data/news/cnh_psx_scored_finbert.csv
    python scripts/run_sentiment_experiments.py --smoke   # lexicon, small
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
from stockvision.news.features import SENTIMENT_FEATURES, add_sentiment_features
from stockvision.pipeline.train_pipeline import SEEDS
from stockvision.reliability.direction import balanced_accuracy

F = FeatureEngineer.FEATURES
NEWS_END = "2018-08-31"   # last CNH-PSX headline date (verified)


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


def run(smoke: bool, scored_path: str) -> dict:
    panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
    panel = panel[panel.groupby("symbol")["date"].transform("count")
                  >= SETTINGS.min_rows_per_symbol]
    if smoke:
        panel = panel[panel["date"] <= "2016-12-31"]
    featured = FeatureEngineer().build_panel(panel)
    scored = pd.read_csv(scored_path, parse_dates=["date"])
    featured = add_sentiment_features(featured, scored)
    window_end = "2016-12-31" if smoke else NEWS_END
    window = featured[featured["date"] <= window_end].reset_index(drop=True)
    splits = ChronologicalSplitter(SETTINGS.split).split(window)
    train, val = splits["train"], splits["validation"]
    test = splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
    dev = pd.concat([train, val], ignore_index=True)
    seeds = (42,) if smoke else SEEDS
    scorer_name = str(scored["scorer"].iloc[0]) if "scorer" in scored else "unknown"
    results: dict = {"stage": "5_sentiment", "smoke": smoke,
                     "scorer": scorer_name, "window_end": window_end,
                     "cutoffs": splits["_cutoffs"], "validation": {}, "test": {},
                     "notes": [
                         "Evaluation restricted to the CNH-PSX coverage window (rows dated <= 2018-08-31); no sentiment claim outside it.",
                         "Lag-1 causal alignment: a headline dated d first enters the NEXT session's row (news/features.py).",
                         "Arms differ only in features; selection on validation only."]}
    coverage = {c: float((val[c] > 0).mean()) for c in
                ("news_ticker_1", "news_sector_1", "news_market_1",
                 "has_ticker_news")}
    results["validation_feature_coverage"] = coverage
    print("[coverage] validation rows with news:", coverage, flush=True)

    families = {"Random Forest": make_random_forest}
    if not smoke:
        families["Stacking"] = make_stacking_forecaster
    for fam_name, factory in families.items():
        for arm, cols in (("base", F), ("plus_sentiment", F + SENTIMENT_FEATURES)):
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
    ap.add_argument("--scored", default=None)
    args = ap.parse_args()
    scored = args.scored or str(ROOT / "data" / "news" / (
        "cnh_psx_scored_lexicon.csv" if args.smoke
        else "cnh_psx_scored_finbert.csv"))
    t0 = time.time()
    res = run(args.smoke, scored)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    out = (ROOT / "results" / "sentiment"
           / ("smoke_results.json" if args.smoke else "experiment_results.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print("saved:", out)


if __name__ == "__main__":
    main()
