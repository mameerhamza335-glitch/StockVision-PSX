"""Tests: NLP sentiment module + market/sentiment features."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from stockvision.features.engineer import FeatureEngineer
from stockvision.features.market import MarketFeatureEngineer
from stockvision.nlp.sentiment import DemoHeadlineProvider, LexiconSentimentAnalyzer
from test_all import synthetic


def test_sentiment_positive_headline():
    r = LexiconSentimentAnalyzer().analyze("HBL posts record profit as deposits surge and growth beats expectations")
    assert r.label == "POSITIVE" and r.score > 0.15

def test_sentiment_negative_headline():
    r = LexiconSentimentAnalyzer().analyze("Stocks plunge amid crisis fears, losses and downgrade concerns")
    assert r.label == "NEGATIVE" and r.score < -0.15

def test_sentiment_negation_flips():
    a = LexiconSentimentAnalyzer()
    assert a.analyze("results are not strong").score < a.analyze("results are strong").score

def test_sentiment_neutral_and_batch_and_aggregate():
    a = LexiconSentimentAnalyzer()
    assert a.analyze("The board meeting will be held on Monday").label == "NEUTRAL"
    agg = LexiconSentimentAnalyzer.daily_aggregate(a.analyze_batch(["profit surge", "loss plunge"]))
    assert -1 <= agg <= 1

def test_demo_provider_returns_demo_only():
    p = DemoHeadlineProvider()
    assert len(p.headlines_for("HBL", "demo")) == 2 and p.headlines_for("HBL", "2020-01-01") == []

def test_market_features_are_added_and_causal():
    panel = pd.concat([synthetic("A", 300), synthetic("B", 300)])
    feat = FeatureEngineer().build_panel(panel)
    out = MarketFeatureEngineer().add_features(feat)
    for c in MarketFeatureEngineer.MARKET_FEATURES:
        assert c in out.columns
    # causality: truncating the future must not change earlier market features
    cut_panel = panel[panel["date"] <= sorted(panel["date"].unique())[250]]
    cut = MarketFeatureEngineer().add_features(FeatureEngineer().build_panel(cut_panel))
    common_dates = cut["date"].unique()
    a = out[out["date"].isin(common_dates)].sort_values(["date", "symbol"])
    b = cut.sort_values(["date", "symbol"])
    assert np.allclose(a["mkt_ret_1"].values, b["mkt_ret_1"].values, atol=1e-9, equal_nan=True)
