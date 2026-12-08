"""Ablation: do market-trend + market-implied sentiment features help?
A = base 23 features | B = A + market trend (6) | C = B + sentiment proxies (3)
Same split, same models, selection on validation, test reported once.
Also runs the NLP lexicon module on demo headlines (module demo, not training).
Usage: python scripts/run_market_sentiment_experiment.py
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score
from stockvision.config import SETTINGS
from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer
from stockvision.features.market import MarketFeatureEngineer
from stockvision.models import evaluator as ev
from stockvision.models.forecasters import LightGBMForecaster, RandomForestForecaster, XGBoostForecaster
from stockvision.nlp.sentiment import DemoHeadlineProvider, LexiconSentimentAnalyzer

panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
base = FeatureEngineer().build_panel(panel)
enriched = MarketFeatureEngineer().add_features(base)
print(f"[data] base rows={len(base)} enriched rows={len(enriched)} (beta/vol warm-up dropped)")

BASE_F = FeatureEngineer.FEATURES
MARKET_F = ["mkt_ret_1", "mkt_ret_5", "mkt_vol_20", "breadth_1", "rel_strength_1", "rel_strength_5", "beta_60"]
SENT_F = ["sent_gap", "sent_vol_shock", "sent_range_shock"]
SETS = {"A_base": BASE_F, "B_+market_trend": BASE_F + MARKET_F, "C_+market+sentiment_proxies": BASE_F + MARKET_F + SENT_F}
# NOTE: the recorded run in results/market_sentiment_results.json also included
# Ridge; Ridge was later pruned from the codebase (only best models kept), so a
# re-run covers the three surviving models below.
MODELS = {"RandomForest": RandomForestForecaster, "XGBoost": XGBoostForecaster, "LightGBM": LightGBMForecaster}

import os
ONLY = os.environ.get("ONLY_SETS", "").split(",") if os.environ.get("ONLY_SETS") else None
if ONLY: SETS = {k: v for k, v in SETS.items() if k in ONLY}
out = {"experiment": "market+sentiment ablation", "feature_sets": {k: len(v) for k, v in SETS.items()}, "results": {}}
# When re-running a subset after a fix, merge into the existing results file.
_prev_path = SETTINGS.results_dir / "market_sentiment_results.json"
if ONLY and _prev_path.exists():
    _prev = json.loads(_prev_path.read_text()); out["results"] = _prev.get("results", {})
splits = ChronologicalSplitter(SETTINGS.split).split(enriched)
tr, va, te = splits["train"], splits["validation"], splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
pers_va = ev.regression_metrics(va["target_return"], np.zeros(len(va)))["mae_return"]
pers_te = ev.regression_metrics(te["target_return"], np.zeros(len(te)))["mae_return"]
for sname, feats in SETS.items():
    out["results"][sname] = {}
    for mname, Cls in MODELS.items():
        m = Cls(42).fit(tr[feats], tr["target_return"], tr["target_up"])
        pv, pt = m.predict_return(va[feats]), m.predict_return(te[feats])
        rv, rt = ev.regression_metrics(va["target_return"], pv), ev.regression_metrics(te["target_return"], pt)
        row = {"val_mae": rv["mae_return"], "test_mae": rt["mae_return"],
               "val_skill_%": round(100 * ev.skill_vs_persistence(rv["mae_return"], pers_va), 2),
               "test_skill_%": round(100 * ev.skill_vs_persistence(rt["mae_return"], pers_te), 2),
               "test_bal_acc_%": round(100 * balanced_accuracy_score((te["target_return"] > 0).astype(int), (pt > 0).astype(int)), 2)}
        out["results"][sname][mname] = row
        print(f"[{sname}] {mname:14s} valMAE={rv['mae_return']:.5f} skill={row['val_skill_%']:+.2f}% | testMAE={rt['mae_return']:.5f} skill={row['test_skill_%']:+.2f}% balAcc={row['test_bal_acc_%']:.1f}%")

# NLP module demonstration (NOT training data — see nlp/sentiment.py scope note)
analyzer, demo = LexiconSentimentAnalyzer(), DemoHeadlineProvider()
nlp_demo = {}
for sym in ("HBL", "OGDC"):
    heads = demo.headlines_for(sym, "demo")
    res = analyzer.analyze_batch(heads)
    nlp_demo[sym] = {"headlines": heads, "scores": [r.score for r in res],
                     "daily_aggregate": LexiconSentimentAnalyzer.daily_aggregate(res)}
    print(f"[NLP demo] {sym}: aggregate={nlp_demo[sym]['daily_aggregate']:+.2f} scores={[r.score for r in res]}")
out["nlp_module_demo"] = nlp_demo
out["nlp_scope_note"] = "Lexicon NLP module is working and tested; real historical PSX headlines are not key-free, so news text is NOT a training feature. Market-implied sentiment proxies (set C) are the trained sentiment channel."
Path(SETTINGS.results_dir / "market_sentiment_results.json").write_text(json.dumps(out, indent=2, default=str))
print("[done] results/market_sentiment_results.json")
