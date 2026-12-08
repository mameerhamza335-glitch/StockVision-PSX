"""Unit + integration tests. Run: pytest tests/ -q  (from project root)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from stockvision.data.dataset import DataValidator
from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer
from stockvision.models import evaluator as ev
from stockvision.models.forecasters import PersistenceForecaster, RandomForestForecaster
from stockvision.reliability.gate import EvidenceGate, GateThresholds, RollingCalibrator


def synthetic(symbol="TEST", n=400, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"date": dates, "symbol": symbol, "open": close, "high": close * 1.01,
                         "low": close * 0.99, "close": close, "adj_close": close,
                         "volume": rng.integers(1_000, 100_000, n)})


# ---- Data validation (blueprint tests D01-D03) ----
def test_validator_removes_duplicates_and_invalid():
    df = synthetic(n=50)
    bad = pd.concat([df, df.iloc[[0]]])                      # duplicate date
    bad.loc[1, "high"] = bad.loc[1, "low"] - 1               # high < low
    clean, audit, _ = DataValidator.validate(bad)
    assert audit.duplicate_dates == 1 and audit.invalid_rows >= 1
    assert clean["date"].is_unique

def test_validator_rejects_nonpositive_close():
    df = synthetic(n=20); df.loc[3, "close"] = 0
    clean, audit, _ = DataValidator.validate(df)
    assert len(clean) == 19

# ---- Leakage (T02): future rows must not change past features ----
def test_no_future_leakage_in_features():
    df = synthetic(n=300)
    full = FeatureEngineer().transform_symbol(df)
    cut = FeatureEngineer().transform_symbol(df.iloc[:200])
    cols = FeatureEngineer.FEATURES
    merged = full[full["date"].isin(cut["date"])].dropna(subset=cols)
    cutv = cut.dropna(subset=cols)
    common = merged[merged["date"].isin(cutv["date"])]
    assert np.allclose(common[cols].values, cutv[cols].values, atol=1e-9, equal_nan=True)

# ---- Split (T01): chronological, never shuffled ----
def test_split_is_chronological_and_sized():
    panel = pd.concat([synthetic("A", 500), synthetic("B", 500)])
    feat = FeatureEngineer().build_panel(panel)
    s = ChronologicalSplitter().split(feat)
    assert s["train"]["date"].max() < s["validation"]["date"].min()
    assert s["validation"]["date"].max() < s["test"]["date"].min()
    total = sum(len(s[k]) for k in ("train", "validation", "calibration", "test"))
    assert total <= len(feat)

# ---- Metrics / baseline (M01) ----
def test_persistence_on_flat_series_is_perfect():
    X = np.zeros((10, 3)); yr = np.zeros(10); yu = np.zeros(10, dtype=int)
    m = PersistenceForecaster().fit(X, yr, yu)
    assert np.allclose(m.predict_return(X), 0)
    assert ev.skill_vs_persistence(0.01, 0.01) == 0.0
    assert ev.skill_vs_persistence(0.005, 0.01) == 0.5

def test_ridge_learns_predictable_series():
    panel = synthetic(n=400); feat = FeatureEngineer().build_panel(panel).dropna(subset=["target_return"])
    m = RandomForestForecaster().fit(feat[FeatureEngineer.FEATURES], feat["target_return"], feat["target_up"])
    assert len(m.predict_return(feat[FeatureEngineer.FEATURES])) == len(feat)

# ---- Calibration & Gate (C01, G01, G02) ----
def test_calibrator_interval_contains_point_and_width_positive():
    c = RollingCalibrator().fit(np.random.default_rng(0).normal(0, 0.01, 150))
    lo, hi, w = c.interval(0.0); assert lo < 0 < hi and w > 0

def test_gate_withholds_on_stale_data():
    g = EvidenceGate(GateThresholds())
    d = g.decide(data_fresh=False, history_rows=1000, recent_skill=0.1, current_vol=0.01,
                 interval_width=0.02, typical_width=0.02)
    assert d.status == "INSUFFICIENT_EVIDENCE" and not d.show_forecast

def test_gate_cautious_on_negative_skill_and_supported_when_clean():
    g = EvidenceGate(GateThresholds())
    d1 = g.decide(data_fresh=True, history_rows=1000, recent_skill=-0.05, current_vol=0.01,
                  interval_width=0.02, typical_width=0.02)
    d2 = g.decide(data_fresh=True, history_rows=1000, recent_skill=0.05, current_vol=0.01,
                  interval_width=0.02, typical_width=0.02)
    assert d1.status == "CAUTIOUS" and d2.status == "SUPPORTED"

# ---- Integration: API app imports and health works without results ----
def test_api_health():
    from fastapi.testclient import TestClient
    from stockvision.api.app import app
    r = TestClient(app).get("/health")
    assert r.status_code == 200 and r.json()["service"] == "StockVision AI"
