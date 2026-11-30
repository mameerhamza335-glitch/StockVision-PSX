"""Stage 2 horizon targets: construction, h=1 identity, purge rule."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer
from stockvision.features.horizons import add_horizon_targets, apply_horizon_purge


def _panel(n=200, seed=5):
    rng = np.random.default_rng(seed)
    frames = []
    for sym, start in (("AAA", 100.0), ("BBB", 250.0)):
        dates = pd.bdate_range("2021-01-01", periods=n)
        close = start * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
        frames.append(pd.DataFrame({
            "date": dates, "symbol": sym,
            "open": close * 0.999, "high": close * 1.01, "low": close * 0.99,
            "close": close, "adj_close": close, "volume": 10000.0,
        }))
    return pd.concat(frames, ignore_index=True)


def _featured():
    return add_horizon_targets(FeatureEngineer().build_panel(_panel()))


def test_h1_reproduces_primary_target():
    feat = _featured()
    d = feat.dropna(subset=["target_ret_h1", "target_return"])
    assert len(d) > 50
    assert np.allclose(d["target_ret_h1"], d["target_return"])
    assert (d["target_end_h1"] == d["target_date"]).all()


def test_h5_constant_growth():
    # Near-constant +1%/day growth (tiny noise so volatility features
    # stay defined): the 5-session forward log return must sit at
    # 5 * log(1.01) up to the small noise.
    rng = np.random.default_rng(11)
    n = 200
    dates = pd.bdate_range("2021-01-01", periods=n)
    close = 100.0 * 1.01 ** np.arange(n) * np.exp(
        np.cumsum(rng.normal(0, 0.001, n)))
    panel = pd.DataFrame({
        "date": dates, "symbol": "AAA",
        "open": close * 0.999, "high": close * 1.005, "low": close * 0.995,
        "close": close, "adj_close": close, "volume": 10000.0,
    })
    feat = add_horizon_targets(FeatureEngineer().build_panel(panel))
    d = feat.dropna(subset=["target_ret_h5"])
    assert len(d) > 50
    assert np.allclose(d["target_ret_h5"], 5 * np.log(1.01), atol=0.01)
    assert abs(d["target_ret_h5"].mean() - 5 * np.log(1.01)) < 0.002
    # End date is exactly 5 sessions after the row's own date.
    all_dates = list(dates)
    for _, row in d.head(20).iterrows():
        i = all_dates.index(row["date"])
        assert row["target_end_h5"] == all_dates[i + 5]


def test_horizon_purge_keeps_end_dates_inside_segments():
    feat = _featured()
    splits = ChronologicalSplitter((0.6, 0.15, 0.05, 0.20)).split(feat)
    ranges = {k: (splits[k]["date"].min(), splits[k]["date"].max())
              for k in ("train", "validation", "calibration", "test")}
    purged = apply_horizon_purge(splits, 20)
    for name, (lo, hi) in ranges.items():
        ends = purged[name]["target_end_h20"].dropna()
        assert ((ends >= lo) & (ends <= hi)).all(), name
    # The purge must actually bite somewhere on the boundaries.
    assert sum(len(purged[k]) for k in ranges) < sum(len(splits[k]) for k in ranges)
