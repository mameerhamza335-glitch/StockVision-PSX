"""Experimental prediction targets — Stage 1 target experiments.

Four targets compared under ONE protocol (same splits, same families,
selection on validation only):

  A  log_return       r(t+1) — the project's primary target.
  B  price            adj_close(t+1) predicted directly.
  C  vol_normalized   r(t+1) / sigma_t, sigma_t = vol_20 known at t.
  D  market_relative  r(t+1) - mkt(t+1), where mkt is the equal-weight
                      mean log return of the panel's symbols realised on
                      the target session (a 12-symbol universe proxy;
                      a KSE-100 version arrives with the market-data stage).

Every variant converts back to an implied next-session log return, so all
four are scored in ONE common space against the same persistence baseline
(the implied persistence return is 0 for every variant):

  A: r_hat = pred
  B: r_hat = log(pred / adj_close_t)
  C: r_hat = pred * sigma_t
  D: r_hat = pred   (market-flat assumption: tomorrow's market return is
                     forecast as 0, so the predicted relative return is
                     the implied absolute return — disclosed wherever D
                     is reported)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_COLUMNS = {
    "A_log_return": "target_return",
    "B_price": "target_price",
    "C_vol_normalized": "target_z",
    "D_market_relative": "target_rel",
}
TARGETS = tuple(TARGET_COLUMNS)


def add_target_variants(featured: pd.DataFrame) -> pd.DataFrame:
    """Add target_price / target_z / target_mkt_return / target_rel.

    All variant targets are realised on target_date (the next session);
    the only time-t inputs are adj_close and vol_20, both known at t.
    """
    df = featured.copy()
    # Next session's adjusted close, matched on (symbol, target_date) so
    # a row missing from the middle of the panel (e.g. a trading halt
    # whose features are undefined) can never silently shift the pairing;
    # such rows simply get a NaN target_price and drop out of variant B.
    lookup = df.set_index(["symbol", "date"])["adj_close"]
    keys = pd.MultiIndex.from_frame(df[["symbol", "target_date"]])
    df["target_price"] = lookup.reindex(keys).to_numpy()
    # Volatility-normalised return; sigma is the vol_20 feature at t.
    sigma = df["vol_20"].replace(0, np.nan)
    df["target_z"] = df["target_return"] / sigma
    # Market return realised on the target session: equal-weight mean of
    # the symbols' own log returns (ret_1 is the return realised ON a date).
    mkt = df.groupby("date")["ret_1"].mean()
    df["target_mkt_return"] = df["target_date"].map(mkt)
    df["target_rel"] = df["target_return"] - df["target_mkt_return"]
    return df


def implied_return(target: str, pred, df: pd.DataFrame) -> np.ndarray:
    """Convert a variant-space prediction to an implied log return."""
    pred = np.asarray(pred, dtype=float)
    if target == "A_log_return":
        return pred
    if target == "B_price":
        px = df["adj_close"].to_numpy(dtype=float)
        clipped = np.clip(pred, 0.01 * px, 100.0 * px)
        return np.log(clipped / px)
    if target == "C_vol_normalized":
        return pred * df["vol_20"].to_numpy(dtype=float)
    if target == "D_market_relative":
        return pred
    raise ValueError(f"unknown target {target!r}")


def native_persistence(target: str, df: pd.DataFrame) -> np.ndarray:
    """The no-change forecast expressed in the variant's own space."""
    if target == "B_price":
        return df["adj_close"].to_numpy(dtype=float)
    return np.zeros(len(df))
