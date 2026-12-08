"""Stage 6 features: KSE-100 calendar discipline, LOO proxy, policy
rate steps, point-in-time fundamentals."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from stockvision.features.fundamentals import add_fundamental_features
from stockvision.features.macro import (add_kse100_features,
                                        add_loo_proxy_features,
                                        add_policy_rate_features)


def _panel(n=80):
    dates = pd.bdate_range("2020-01-01", periods=n)
    rows = []
    for sym, drift in (("AAA", 0.001), ("BBB", -0.0005)):
        rng = np.random.default_rng(3)
        rets = rng.normal(drift, 0.01, n)
        for i, d in enumerate(dates):
            rows.append({"date": d, "symbol": sym, "ret_1": rets[i],
                         "mom_20": float(np.sum(rets[max(0, i - 19): i + 1])),
                         "adj_close": 100.0})
    return pd.DataFrame(rows), dates


def test_policy_rate_steps_on_effective_date():
    panel, _ = _panel()
    rates = pd.DataFrame({"effective_date": pd.to_datetime(["2019-06-01", "2020-02-15"]),
                          "rate_pct": [13.25, 12.5]})
    out = add_policy_rate_features(panel, rates)
    r = out[out.symbol == "AAA"].set_index("date")
    assert r.loc["2020-02-14", "policy_rate"] == 13.25
    assert r.loc["2020-02-17", "policy_rate"] == 12.5  # Feb 15 was a Saturday
    assert r.loc["2020-01-15", "rate_change_90d"] == 0.0
    assert r.loc["2020-03-02", "rate_change_90d"] == -0.75


def test_kse_features_use_index_calendar_with_gap():
    panel, dates = _panel(30)
    # Index missing the 10th panel date entirely (a file gap).
    keep = [d for i, d in enumerate(dates) if i != 9]
    closes = {d: 1000.0 * (1.01 ** i) for i, d in enumerate(dates)}
    idx = pd.DataFrame({"date": keep, "close": [closes[d] for d in keep]})
    out = add_kse100_features(panel, idx)
    r = out[out.symbol == "AAA"].set_index("date")
    # On the gap date itself there is NO honest one-session market
    # return — the feature is empty, never an invented zero.
    assert np.isnan(r.loc[dates[9], "kse_ret_1d"])
    # The return ending the day AFTER the gap would span two sessions,
    # so it must NOT be labelled a one-session return either.
    assert np.isnan(r.loc[dates[10], "kse_ret_1d"])
    # Clean sessions are unaffected.
    assert abs(r.loc[dates[11], "kse_ret_1d"] - np.log(1.01)) < 1e-9
    # The 20-session return uses exact calendar endpoints (both real).
    assert abs(r.loc[dates[28], "kse_ret_20d"] - np.log(1.01 ** 20)) < 1e-9
    # ...and the two missing one-session returns are counted openly.
    assert r.loc[dates[28], "kse_gap_days_20d"] == 2


def test_loo_proxy_excludes_the_stock_itself():
    panel, dates = _panel(30)
    out = add_loo_proxy_features(panel)
    d0 = dates[5]
    row = out[(out.date == d0)].set_index("symbol")
    others = panel[(panel.date == d0) & (panel.symbol == "BBB")]["ret_1"].iloc[0]
    assert abs(row.loc["AAA", "loo_ret_1d"] - others) < 1e-12


def test_fundamentals_respect_publication_lag():
    panel, dates = _panel(30)
    harm = pd.DataFrame({
        "symbol": ["AAA"], "publication_date": [dates[10]],
        "eps_basic": [5.0], "net_income": [50.0], "shareholders_equity": [500.0]})
    out = add_fundamental_features(panel, harm)
    r = out[out.symbol == "AAA"].set_index("date")
    assert np.isnan(r.loc[dates[10], "eps_yield"])       # not on its own date
    assert r.loc[dates[11], "eps_yield"] == 5.0 / 100.0  # from the next session
    assert r.loc[dates[11], "roe_latest"] == 0.10
