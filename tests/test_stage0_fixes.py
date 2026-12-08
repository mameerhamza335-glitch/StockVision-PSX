"""Stage 0 fixes (external review, verified 2026-11-28):

1. overnight_gap mixed the RAW open with the previous ADJUSTED close,
   fabricating gaps on ex-dividend/split days. OHLC are now rescaled by
   the adj_close/close factor before any feature combines them.
2. The chronological splitter's boundary purge could never remove a
   boundary row (segments are disjoint by date, yet the last row of a
   segment has its target realised on the next segment's first session).
   Rows are now kept only in the segment that contains their TARGET date.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer


def _flat_frame():
    # Constant raw close 100, constant adjusted close 90 (factor 0.9, as
    # after a dividend adjustment). Raw open is 100 every day.
    dates = pd.bdate_range("2024-01-01", periods=5)
    return pd.DataFrame({
        "date": dates, "symbol": "TEST",
        "open": 100.0, "high": 101.0, "low": 99.0,
        "close": 100.0, "adj_close": 90.0, "volume": 1000.0,
    })


def _panel(n=400, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({
        "date": dates, "symbol": "TEST",
        "open": close * 0.999, "high": close * 1.01, "low": close * 0.99,
        "close": close, "adj_close": close, "volume": 10000.0,
    })


def test_overnight_gap_uses_adjusted_open():
    out = FeatureEngineer().transform_symbol(_flat_frame())
    gaps = out["overnight_gap"].iloc[1:]
    # Adjusted open (100 * 0.9 = 90) vs previous adjusted close (90): the
    # true overnight gap is 0. The old formula gave log(100/90) = 0.105.
    assert np.allclose(gaps, 0.0)


def test_target_date_is_next_session():
    out = FeatureEngineer().transform_symbol(_flat_frame())
    assert (out["target_date"].iloc[:-1].values == out["date"].iloc[1:].values).all()
    assert pd.isna(out["target_date"].iloc[-1])


def test_splitter_purges_boundary_targets():
    feat = FeatureEngineer().build_panel(_panel())
    assert "target_date" in feat.columns
    splits = ChronologicalSplitter().split(feat)
    for name in ("train", "validation", "calibration"):
        seg = splits[name]
        assert len(seg) > 0
        cutoff = pd.Timestamp(splits["_cutoffs"][name][1])
        # No row may be trained/scored on an outcome realised after its
        # own segment's last date. (Compare against the segment CUTOFF,
        # not the segment's max row date: the last row itself may have
        # been purged, which is exactly the behaviour under test.)
        assert (seg["target_date"] <= cutoff).all(), name
    # The row dated on train's last day has its target realised on the
    # first validation session, so it must NOT be in train even though
    # its own date falls inside train's date range.
    train = splits["train"]
    train_cutoff = pd.Timestamp(splits["_cutoffs"]["train"][1])
    last_day = feat[feat["date"] == train_cutoff]
    assert len(last_day) == 1
    assert last_day.iloc[0]["target_date"] > train_cutoff
    assert train_cutoff not in set(train["date"])
