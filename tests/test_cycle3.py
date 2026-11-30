"""Cycle 3 tests: seed-ensembling + the predictions-file contract.

Cycle 3 changed HOW candidates are trained and scored, not the protocol:
every stochastic family is a SeedEnsembleForecaster over (42, 123, 456),
selection still uses validation only, and every scored prediction is
written to results/predictions.csv so the reported metrics can be
recomputed from the file itself.
Run: pytest tests/ -q
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import pytest

from stockvision.features.engineer import FeatureEngineer
from stockvision.models.forecasters import (RandomForestForecaster,
                                            SeedEnsembleForecaster,
                                            ShrunkForecaster, StackingForecaster,
                                            make_lightgbm, make_random_forest,
                                            make_stacking, make_xgboost)
from test_all import synthetic

F = FeatureEngineer.FEATURES
ROOT = Path(__file__).resolve().parents[1]


def featured(n=400):
    return FeatureEngineer().build_panel(synthetic(n=n)).dropna(subset=["target_return"])


def _ensemble(df):
    return SeedEnsembleForecaster(make_random_forest,
                                  (42, 123, 456)).fit(df[F], df["target_return"], df["target_up"])


def test_seed_ensemble_averages_member_predictions():
    df = featured()
    ens = _ensemble(df)
    assert len(ens.members) == 3
    member_preds = ens.member_predict_return(df[F])
    assert len(member_preds) == 3
    np.testing.assert_allclose(ens.predict_return(df[F]),
                               np.mean(member_preds, axis=0), rtol=1e-10)
    prob = ens.predict_up_probability(df[F])
    assert np.all((prob >= 0) & (prob <= 1))


def test_seed_ensemble_is_deterministic():
    df = featured()
    p1 = _ensemble(df).predict_return(df[F])
    p2 = _ensemble(df).predict_return(df[F])
    # Parallel tree aggregation is not bit-exact; equality to 1e-12 is the
    # honest determinism claim (observed differences are ~1e-18).
    np.testing.assert_allclose(p1, p2, rtol=1e-12, atol=1e-15)


def test_seed_ensemble_inside_shrinkage_wrapper():
    df = featured()
    ens = _ensemble(df)
    shrunk = ShrunkForecaster(ens, 0.25)
    np.testing.assert_allclose(shrunk.predict_return(df[F]),
                               0.25 * ens.predict_return(df[F]), rtol=1e-10)
    np.testing.assert_allclose(shrunk.predict_up_probability(df[F]),
                               ens.predict_up_probability(df[F]), rtol=1e-10)


def test_one_row_frame_for_latest_forecast_is_float_typed():
    """Regression test for the Cycle 3 crash: the latest-forecast step builds
    a one-row frame per symbol; a transposed Series frame carries object
    dtypes, which XGBoost members inside Stacking refuse. The frame must be
    built from raw values so every column stays float."""
    df = featured()
    last = df.sort_values("date").iloc[-1]
    row = pd.DataFrame([last[F].to_numpy(dtype=float)], columns=F)
    assert all(str(d) == "float64" for d in row.dtypes)
    ens = SeedEnsembleForecaster(make_stacking, (42,)) \
        .fit(df[F], df["target_return"], df["target_up"])
    assert len(ens.predict_return(row)) == 1
    assert len(ens.predict_up_probability(row)) == 1


def test_predictions_file_recomputes_headline_metrics():
    """The saved predictions file must reproduce the reported test MAE —
    this is the audit contract that Cycle 3 added (skip until a run exists)."""
    pred_path = ROOT / "results" / "predictions.csv"
    res_path = ROOT / "results" / "experiment_results.json"
    if not (pred_path.exists() and res_path.exists()):
        pytest.skip("no pipeline run on disk yet")
    res = json.loads(res_path.read_text())
    if "predictions_file" not in res:
        pytest.skip("results predate Cycle 3")
    preds = pd.read_csv(pred_path)
    winner_rows = preds[(preds["split"] == "test") & (preds["model"] == res["winner_model"])]
    assert len(winner_rows) == res["test_metrics"]["n"]
    mae = float(np.mean(np.abs(winner_rows["target_return"] - winner_rows["pred_return"])))
    assert mae == pytest.approx(res["test_metrics"]["mae_return"], rel=1e-9)
    # Seed-ensemble bookkeeping: 3 seeds, and the winner has a robustness entry
    block = res["seed_ensemble"]
    assert block["seeds"] == [42, 123, 456]
    assert res["winner_model"] in block["seed_robustness"]
    entry = block["seed_robustness"][res["winner_model"]]
    assert len(entry["per_seed_validation_mae"]) == 3


# ---- Post-Cycle 3 fixes: picklable factories + save/load round-trip ----
# The Cycle 3 winner could not be saved: SeedEnsembleForecaster stored a
# lambda factory, joblib failed, and the failed dump left a 2-byte stub.
# These tests pin the fix: module-level factories, and a fitted winner
# (seed-ensemble, optionally shrunk) surviving a dump/load round-trip.

def test_seed_factories_are_picklable():
    import pickle
    for factory in (make_random_forest, make_xgboost, make_lightgbm, make_stacking):
        assert pickle.loads(pickle.dumps(factory)) is factory


def test_fitted_seed_ensemble_survives_joblib_roundtrip(tmp_path):
    import joblib
    df = featured()
    ens = _ensemble(df)
    path = tmp_path / "winner_model.joblib"
    joblib.dump(ens, path)
    loaded = joblib.load(path)
    np.testing.assert_allclose(loaded.predict_return(df[F]),
                               ens.predict_return(df[F]), rtol=1e-10)
    np.testing.assert_allclose(loaded.predict_up_probability(df[F]),
                               ens.predict_up_probability(df[F]), rtol=1e-10)


def test_fitted_shrunk_ensemble_survives_joblib_roundtrip(tmp_path):
    import joblib
    df = featured()
    shrunk = ShrunkForecaster(_ensemble(df), 0.25)
    path = tmp_path / "winner_model.joblib"
    joblib.dump(shrunk, path)
    loaded = joblib.load(path)
    np.testing.assert_allclose(loaded.predict_return(df[F]),
                               shrunk.predict_return(df[F]), rtol=1e-10)
    assert loaded.factor == 0.25


def test_shrinkage_wrapping_multiplies_factors():
    """Documents the semantics behind the Cycle 2b mislabelling: wrapping an
    already-shrunk forecaster multiplies the factors (0.25 wrapped by 0.5 is
    an effective 0.125). The pipeline loop must therefore always wrap the
    ORIGINAL winner — see train_pipeline.py Cycle 2b."""
    df = featured()
    ens = _ensemble(df)
    nested = ShrunkForecaster(ShrunkForecaster(ens, 0.25), 0.5)
    np.testing.assert_allclose(nested.predict_return(df[F]),
                               0.125 * ens.predict_return(df[F]), rtol=1e-10)
