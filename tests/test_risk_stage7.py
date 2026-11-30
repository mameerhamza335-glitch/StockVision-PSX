"""Stage 7 risk + portfolio: known-answer tests."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from stockvision.risk.metrics import (expected_shortfall, max_drawdown,
                                      symbol_risk, value_at_risk)
from stockvision.risk.portfolio import optimize_portfolio


def test_max_drawdown_known_path():
    prices = np.array([100.0, 110.0, 99.0, 105.0, 84.0])
    assert abs(max_drawdown(prices) - (110.0 - 84.0) / 110.0) < 1e-12


def test_var_and_es_on_crafted_returns():
    r = np.concatenate([np.full(95, 0.001), np.full(5, -0.04)])
    # With percentile interpolation the 95% point sits between the bad
    # days and the good ones; the 99% point and the tail mean are exact.
    assert abs(value_at_risk(r, 0.99) - 0.04) < 1e-9
    assert abs(expected_shortfall(r, 0.95) - 0.04) < 1e-9
    assert value_at_risk(r, 0.95) < value_at_risk(r, 0.99)


def test_beta_two_x_market():
    rng = np.random.default_rng(0)
    m = pd.Series(rng.normal(0, 0.01, 300),
                  index=pd.bdate_range("2020-01-01", periods=300))
    s = 2.0 * m + pd.Series(rng.normal(0, 0.0001, 300), index=m.index)
    out = symbol_risk(s, market=m)
    assert abs(out["beta_vs_kse100"] - 2.0) < 0.05
    assert out["corr_vs_kse100"] > 0.99


def test_portfolio_weights_and_ordering():
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2021-01-01", periods=400)
    rets = pd.DataFrame({
        "CALM": rng.normal(0.0004, 0.005, 400),
        "WILD": rng.normal(0.0004, 0.03, 400)}, index=dates)
    rep = optimize_portfolio(rets, rf_annual=0.10)
    for name in ("equal_weight", "min_variance", "max_sharpe"):
        assert abs(sum(rep[name]["weights"].values()) - 1.0) < 0.02
    # Minimum variance must lean heavily on the calm asset.
    assert rep["min_variance"]["weights"].get("CALM", 0) > 0.8
    assert (rep["min_variance"]["ann_volatility_pct"]
            < rep["equal_weight"]["ann_volatility_pct"])
