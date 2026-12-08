"""Point-in-time fundamental features — Stage 6, exploratory arm F.

Source: PSXpert's harmonized_historical_fundamentals.csv (inspected
2026-11-28). It carries a publication_date for every record, which is
what makes point-in-time use possible at all — BUT 63.5% of our
symbols' rows use an ESTIMATED publication date (period end + 100
days fallback) rather than a verified announcement date, and bank
coverage is thin (5 annual rows each). This arm is therefore
EXPLORATORY and labelled as such wherever its results appear.

Knowledge rule: a record enters a row only when the row's date is
STRICTLY AFTER its publication_date (the project's date-only lag-1
discipline). Features are step functions of the latest known record:
earnings yield (EPS / price), EPS growth vs the previous record, and
ROE (net income / equity) of the latest record.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FUND_FEATURES = ["eps_yield", "eps_growth", "roe_latest"]
FUND_FEATURES_V = ["f1_" + f for f in FUND_FEATURES]   # verified dates only
FUND_FEATURES_E = ["f2_" + f for f in FUND_FEATURES]   # incl. estimated dates


def add_fundamental_features(panel: pd.DataFrame, harm: pd.DataFrame,
                             verified_only: bool = False,
                             prefix: str = "") -> pd.DataFrame:
    """Latest-known fundamentals per row.

    verified_only=True keeps only records whose publication date is a
    VERIFIED_ANNOUNCEMENT (arm F1); False uses all records including
    estimated dates (arm F2, exploratory). `prefix` namespaces the
    output columns so both variants can coexist on one frame."""
    out = panel.copy()
    h = harm.copy()
    if verified_only and "timestamp_confidence" in h.columns:
        h = h[h["timestamp_confidence"] == "VERIFIED_ANNOUNCEMENT"]
    h["publication_date"] = pd.to_datetime(h["publication_date"])
    h = h.sort_values(["symbol", "publication_date"])
    names = [prefix + f for f in FUND_FEATURES]
    vals = {f: {} for f in names}
    for sym, g in out.groupby("symbol"):
        recs = h[h["symbol"] == sym]
        if recs.empty:
            continue
        pub = recs["publication_date"].to_numpy()
        eps = recs["eps_basic"].to_numpy(dtype=float)
        roe = (recs["net_income"] / recs["shareholders_equity"]).to_numpy(dtype=float)
        growth = np.full(len(eps), np.nan)
        growth[1:] = eps[1:] / eps[:-1] - 1.0
        g = g.sort_values("date")
        j = np.searchsorted(pub, g["date"].to_numpy(), side="left") - 1
        for i, idx in enumerate(g.index):
            if j[i] < 0:
                continue
            k = j[i]
            vals[names[0]][idx] = (eps[k] / g["adj_close"].iloc[i]
                                   if g["adj_close"].iloc[i] else np.nan)
            vals[names[1]][idx] = growth[k]
            vals[names[2]][idx] = roe[k]
    for f in names:
        out[f] = pd.Series(vals[f], dtype=float)
    return out
