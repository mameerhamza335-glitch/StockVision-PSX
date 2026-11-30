"""Stage 1 target variants: construction and implied-return roundtrips."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from stockvision.features.engineer import FeatureEngineer
from stockvision.features.targets import (add_target_variants, implied_return,
                                          native_persistence)


def _panel(n=160, seed=3):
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
    return add_target_variants(FeatureEngineer().build_panel(_panel()))


def test_target_price_pairs_with_next_session():
    feat = _featured()
    # Independent check: per-symbol shift of adj_close in date order.
    expected = (feat.sort_values(["symbol", "date"])
                    .groupby("symbol")["adj_close"].shift(-1))
    got = feat.set_index(expected.index)["target_price"]
    both = pd.concat([expected.rename("exp"), got.rename("got")], axis=1).dropna()
    assert len(both) > 50
    assert np.allclose(both["exp"], both["got"])


def test_vol_normalized_roundtrip():
    feat = _featured()
    d = feat.dropna(subset=["target_z", "target_return"])
    imp = implied_return("C_vol_normalized", d["target_z"].to_numpy(), d)
    assert np.allclose(imp, d["target_return"].to_numpy())


def test_market_relative_identity():
    feat = _featured()
    d = feat.dropna(subset=["target_rel", "target_mkt_return", "target_return"])
    assert len(d) > 50
    assert np.allclose(d["target_rel"] + d["target_mkt_return"],
                       d["target_return"])


def test_price_implied_return_roundtrip():
    feat = _featured()
    d = feat.dropna(subset=["target_price", "target_return"])
    imp = implied_return("B_price", d["target_price"].to_numpy(), d)
    assert np.allclose(imp, d["target_return"].to_numpy(), atol=1e-12)


def test_native_persistence():
    feat = _featured()
    assert np.allclose(native_persistence("B_price", feat),
                       feat["adj_close"].to_numpy())
    assert (native_persistence("A_log_return", feat) == 0).all()
