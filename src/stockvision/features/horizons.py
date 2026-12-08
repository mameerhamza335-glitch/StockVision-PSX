"""Multi-horizon targets — Stage 2.

For horizon h (in sessions), the target is the cumulative log return
over the NEXT h sessions, R_h(t) = log(P(t+h) / P(t)), with its own end
date (the session on which the outcome is fully realised) and its own
direction label. h = 1 reproduces the project's primary target.

Longer horizons OVERLAP: the outcomes of rows a few sessions apart share
future sessions. That is inherent to horizon forecasting and is fine for
point-forecast comparison against persistence, but the rows are not
independent — disclosed wherever these results are used.

Leakage control: a row may only be TRAINED or SCORED in the split that
contains its horizon END date (apply_horizon_purge) — a 20-day training
row whose outcome lands inside the validation period would otherwise
leak that period into training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (1, 5, 10, 20)


def add_horizon_targets(featured: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Add target_ret_h{h} / target_end_h{h} / target_up_h{h} per horizon."""
    parts = []
    for _sym, d in featured.groupby("symbol", sort=False):
        d = d.sort_values("date").copy()
        logpx = np.log(d["adj_close"])
        for h in horizons:
            ret = (logpx.shift(-h) - logpx)
            d[f"target_ret_h{h}"] = ret.to_numpy()
            d[f"target_end_h{h}"] = d["date"].shift(-h).to_numpy()
            up = (ret > 0).astype(float)
            up[ret.isna()] = np.nan  # no outcome yet -> no label
            d[f"target_up_h{h}"] = up.to_numpy()
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["date", "symbol"]).reset_index(drop=True)


def apply_horizon_purge(splits: dict, h: int) -> dict:
    """Keep a row only in the split whose date range contains its
    horizon end date. Split date ranges are read BEFORE purging, so a
    segment keeps its full calendar range even if its edge rows go."""
    end_col = f"target_end_h{h}"
    out = {}
    for name, frame in splits.items():
        if name.startswith("_"):
            out[name] = frame
            continue
        lo, hi = frame["date"].min(), frame["date"].max()
        keep = frame[end_col].between(lo, hi)
        out[name] = frame[keep].reset_index(drop=True)
    return out
