"""Stage 4 candidates: ARIMA causality, CatBoost, GRU/LSTM, HMM regimes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from stockvision.features.engineer import FeatureEngineer
from stockvision.models.arima_forecaster import ArimaReturnForecaster
from stockvision.models.forecasters import CatBoostForecaster
from stockvision.models.regimes import STATE_NAMES, MarketRegimes
from stockvision.models.sequence_forecasters import SequenceForecaster

F = FeatureEngineer.FEATURES


def _returns_frame(n=260, seed=2):
    rng = np.random.default_rng(seed)
    frames = []
    for sym in ("AAA", "BBB"):
        frames.append(pd.DataFrame({
            "date": pd.bdate_range("2022-01-03", periods=n), "symbol": sym,
            "target_return": rng.normal(0, 0.01, n)}))
    return pd.concat(frames, ignore_index=True)


def test_arima_walk_forward_is_causal():
    df = _returns_frame()
    train = df.groupby("symbol").head(200)
    ev = df.groupby("symbol").tail(40).copy()
    model = ArimaReturnForecaster(orders=((1, 0, 1), (0, 0, 0))).fit(train)
    p1 = model.predict(ev)
    assert len(p1) == len(ev) and p1.notna().all()
    # Corrupt the second half of the eval outcomes: the first half of
    # the forecasts must not move (no future information in the model).
    ev2 = ev.copy()
    idx = ev2.groupby("symbol").tail(20).index
    ev2.loc[idx, "target_return"] = 0.09
    p2 = model.predict(ev2)
    early = ev.groupby("symbol").head(20).index
    assert np.allclose(p1.loc[early], p2.loc[early])


def test_arima_frozen_order_refit():
    df = _returns_frame()
    train = df.groupby("symbol").head(200)
    ev = df.groupby("symbol").tail(20)
    m1 = ArimaReturnForecaster(orders=((1, 0, 1), (0, 0, 0))).fit(train)
    frozen = {s: list(o) for s, o in m1.chosen_.items()}
    m2 = ArimaReturnForecaster().fit(df.groupby("symbol").head(220),
                                     orders_by_symbol=frozen)
    assert m2.chosen_ == m1.chosen_  # orders frozen, not re-selected
    assert len(m2.predict(ev)) == len(ev)


def test_catboost_forecaster_interface():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(240, 5)), columns=list("abcde"))
    y_ret = rng.normal(0, 0.01, 240)
    y_up = (y_ret > 0).astype(int)
    m = CatBoostForecaster(42, iterations=60).fit(X, y_ret, y_up)
    assert m.predict_return(X).shape == (240,)
    p = m.predict_up_probability(X)
    assert ((p >= 0) & (p <= 1)).all()


def _panel(n=180, seed=4):
    rng = np.random.default_rng(seed)
    frames = []
    for sym, start in (("AAA", 100.0), ("BBB", 250.0)):
        close = start * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
        frames.append(pd.DataFrame({
            "date": pd.bdate_range("2021-01-01", periods=n), "symbol": sym,
            "open": close * 0.999, "high": close * 1.01, "low": close * 0.99,
            "close": close, "adj_close": close, "volume": 10000.0}))
    return pd.concat(frames, ignore_index=True)


def test_sequence_forecaster_fit_predict():
    feat = FeatureEngineer().build_panel(_panel())
    sf = SequenceForecaster(cell="gru", lookback=10, hidden=16, epochs=2,
                            features=F).prepare(feat)
    sf.fit(feat)
    ret = sf.predict_return(feat)
    prob = sf.predict_up_probability(feat)
    assert ret.shape == prob.shape == (len(feat),)
    ok = np.isfinite(ret)
    assert ok.sum() > 100  # most rows have a full window
    assert ((prob[ok] >= 0) & (prob[ok] <= 1)).all()


def test_market_series_handles_single_symbol_dates():
    from stockvision.models.regimes import market_series
    df = pd.DataFrame({
        "date": pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-04"]),
        "symbol": ["AAA", "AAA", "BBB"],
        "ret_1": [np.nan, 0.01, -0.02]})
    ms = market_series(df)
    assert ms.notna().all().all()
    assert len(ms) == 1  # the all-NaN first date is dropped
    assert ms.iloc[0]["mkt_disp"] > 0


def test_market_regimes_fit_decode():
    feat = FeatureEngineer().build_panel(_panel())
    cut = feat["date"].quantile(0.6)
    mr = MarketRegimes().fit(feat, train_end=cut)
    labels = mr.decode()
    assert set(labels.unique()) <= set(STATE_NAMES)
    assert set(mr.state_stats_) == set(STATE_NAMES)
    assert len(labels) == feat["date"].nunique()
