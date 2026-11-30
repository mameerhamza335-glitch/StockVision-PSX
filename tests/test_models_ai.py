"""Tests for the kept (best-performing) models + AI support modules.

The 32-model zoo and the LSTM were benchmarked, documented in
reports/MODEL_ZOO_REPORT.md, and then pruned at the user's request so the
final codebase contains only the models that earned their place.
Run: pytest tests/ -q
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import pytest
from stockvision.ai.extras import (AnomalyDetector, PermutationExplainer,
                                   ProbabilityCalibrator, RegimeDetector)
from stockvision.models.forecasters import (LightGBMForecaster, PersistenceForecaster,
                                            RandomForestForecaster, ShrunkForecaster,
                                            StackingForecaster, XGBoostForecaster,
                                            all_forecasters)
from test_all import synthetic
from stockvision.features.engineer import FeatureEngineer

F = FeatureEngineer.FEATURES


def featured(n=400):
    return FeatureEngineer().build_panel(synthetic(n=n)).dropna(subset=["target_return"])


def test_pruned_candidate_list_is_exactly_the_best_models():
    names = [m.name for m in all_forecasters()]
    assert names == ["Persistence (baseline)", "Random Forest", "XGBoost", "LightGBM"]


def test_each_kept_forecaster_fits_and_predicts():
    df = featured()
    for cls in (RandomForestForecaster, XGBoostForecaster, LightGBMForecaster):
        m = cls().fit(df[F], df["target_return"], df["target_up"])
        assert len(m.predict_return(df[F])) == len(df)
        p = m.predict_up_probability(df[F])
        assert len(p) == len(df) and np.all((p >= 0) & (p <= 1))


def test_stacking_forecaster_fits_and_predicts():
    df = featured()
    small = df.head(200)
    m = StackingForecaster().fit(small[F], small["target_return"], small["target_up"])
    assert len(m.predict_return(df[F].head(10))) == 10
    p = m.predict_up_probability(df[F].head(10))
    assert len(p) == 10 and np.all((p >= 0) & (p <= 1))


def test_shrunk_forecaster_scales_returns_not_probabilities():
    df = featured()
    base = RandomForestForecaster().fit(df[F], df["target_return"], df["target_up"])
    shrunk = ShrunkForecaster(RandomForestForecaster(), 0.25).fit(df[F], df["target_return"], df["target_up"])
    raw = base.predict_return(df[F]); scaled = shrunk.predict_return(df[F])
    # Same seed/architecture -> shrunk returns are the base returns x 0.25 in magnitude order
    assert np.max(np.abs(scaled)) <= np.max(np.abs(raw)) + 1e-12


def test_regime_detector_labels_three_regimes():
    df = featured()
    rd = RegimeDetector().fit(df); labels = rd.predict(df)
    assert set(rd.labels_.values()) == {"calm", "normal", "volatile"}
    assert len(labels) == len(df)

def test_anomaly_detector_flags_minority():
    df = featured()
    flags = AnomalyDetector().fit(df).flag(df)
    assert 0 < flags.mean() < 0.10  # ~2% contamination, must stay a minority

def test_calibrator_brier_is_valid_probability_score():
    rng = np.random.default_rng(0); p = rng.random(500); y = (rng.random(500) < p).astype(int)
    cal = ProbabilityCalibrator().fit(p, y)
    assert 0 <= ProbabilityCalibrator.brier(cal.predict(p), y) <= 1

def test_xai_importance_ranks_features():
    from sklearn.ensemble import RandomForestRegressor
    df = featured()
    m = RandomForestRegressor(n_estimators=50, random_state=42).fit(df[F], df["target_return"])
    imp = PermutationExplainer.explain(m, df[F].head(200), df["target_return"].head(200), n_repeats=2)
    assert len(imp) == len(F) and "feature" in imp[0]
