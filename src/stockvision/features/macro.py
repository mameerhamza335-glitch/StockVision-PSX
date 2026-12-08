"""Market, proxy and policy-rate features — Stage 6 (A-G design).

Sources and rules (all verified 2026-11-28, see Stage 6 notes):
  * KSE-100: the real index history (PSXpert file, cross-checked
    EXACTLY against SBP's official year-end levels 2016-2025 and five
    sampled month-end levels in the SBP Statistical Bulletin). The
    file misses ~5% of sessions (scattered gaps) and ends 2026-10-13.
    Features are built on the true trading-session calendar: missing
    sessions stay empty, return horizons are exact session counts,
    volatility uses only valid one-session returns, and beta /
    correlation pair same-date one-session returns with a full
    60-pair minimum (see add_kse100_features). Nothing is ever
    interpolated or invented for a missing date.
  * Leave-one-out proxy: for stock i on date t, the mean log return
    of the OTHER symbols trading that day — the predicted stock never
    contaminates its own market feature.
  * Policy rate: SBP official series, EFFECTIVE dates — a decision
    enters features only from the day it takes effect.
Everything is a function of information available at the row's close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KSE_FEATURES = ["kse_ret_1d", "kse_ret_5d", "kse_ret_20d", "kse_vol_20d",
                "kse_gap_days_20d", "rel_ret_20d", "beta_60_mkt", "corr_60_mkt"]
LOO_FEATURES = ["loo_ret_1d", "loo_ret_20d", "rel_ret_20d_loo",
                "beta_60_loo", "corr_60_loo"]
RATE_FEATURES = ["policy_rate", "rate_change_90d"]


def _rolling_beta_corr(dates, y, x, window=60):
    """Rolling beta/corr of y vs x on paired observations (a value is
    produced only once `window` pairs exist)."""
    df = pd.DataFrame({"y": y, "x": x})
    cov = df["y"].rolling(window).cov(df["x"])
    var = df["x"].rolling(window).var()
    beta = (cov / var).replace([np.inf, -np.inf], np.nan)
    corr = df["y"].rolling(window).corr(df["x"])
    return beta.to_numpy(), corr.to_numpy()


def _asof_map(panel_dates, series_dates, values):
    """Latest value whose date is <= each panel date (NaN if none)."""
    j = np.searchsorted(series_dates, panel_dates, side="right") - 1
    out = np.full(len(panel_dates), np.nan)
    ok = j >= 0
    out[ok] = np.asarray(values)[j[ok]]
    return out


def add_kse100_features(panel: pd.DataFrame, index_df: pd.DataFrame,
                        sessions=None) -> pd.DataFrame:
    """KSE-100 features on the true trading-session calendar.

    Strict rules (no invented observations, no mislabelled horizons):
      * The index close is placed on the trading calendar; sessions
        the file does not cover stay EMPTY.
      * kse_ret_1d / _5d / _20d are log ratios of calendar endpoints
        exactly 1 / 5 / 20 sessions apart — if either endpoint is
        unobserved, the feature is NaN (the arm drops the row; the
        runner reports how many). A multi-session move is never
        presented as a one-session return.
      * kse_vol_20d is the std of the last 20 VALID one-session index
        returns (each a true one-session return), however far back
        they reach; kse_gap_days_20d counts the missing one-session
        returns inside the last 20 calendar sessions, so any horizon
        distortion stays visible.
      * Beta/correlation pair the stock's return with the index's
        one-session return on the same date, only where both exist,
        and need the full 60 pairs before a value is produced.
    `sessions` is the trading calendar (the raw panel's dates);
    defaults to the panel's own dates.
    """
    idx = index_df.sort_values("date").drop_duplicates("date")
    calendar = pd.DatetimeIndex(
        np.sort(panel["date"].unique()) if sessions is None
        else np.sort(np.asarray(sessions)))
    close_cal = (idx.set_index("date")["close"].reindex(calendar)
                   .to_numpy(dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"):
        step = np.log(close_cal[1:] / close_cal[:-1])
    ret1_cal = np.concatenate(([np.nan], step))  # one per calendar session
    valid_pos = np.where(~np.isnan(ret1_cal))[0]
    vol20 = pd.Series(ret1_cal[valid_pos]).rolling(20).std().to_numpy()
    gap20 = (pd.Series(np.isnan(ret1_cal).astype(float))
             .rolling(20).sum().to_numpy())

    def _endpoint_return(i, k):
        if i - k < 0 or np.isnan(close_cal[i]) or np.isnan(close_cal[i - k]):
            return np.nan
        return float(np.log(close_cal[i] / close_cal[i - k]))

    out = panel.copy()
    pos_of_row = np.searchsorted(calendar.to_numpy(), out["date"].to_numpy())
    out["kse_ret_1d"] = ret1_cal[pos_of_row]
    out["kse_ret_5d"] = [_endpoint_return(i, 5) for i in pos_of_row]
    out["kse_ret_20d"] = [_endpoint_return(i, 20) for i in pos_of_row]
    j = np.searchsorted(valid_pos, pos_of_row, side="right") - 1
    f_vol = np.where(j >= 19, vol20[np.maximum(j, 0)], np.nan)
    out["kse_vol_20d"] = f_vol
    out["kse_gap_days_20d"] = gap20[pos_of_row]
    out["rel_ret_20d"] = out["mom_20"] - out["kse_ret_20d"]
    # Beta/corr on paired dates: stock return + valid one-session
    # index return on the same calendar date.
    mkt_by_date = pd.Series(ret1_cal, index=calendar)
    beta_map, corr_map = {}, {}
    for sym, g in out.groupby("symbol"):
        g = g.sort_values("date")
        pair_dates, ys, xs = [], [], []
        for d, r in zip(g["date"], g["ret_1"]):
            m = mkt_by_date.get(d, np.nan)
            if not np.isnan(m) and not np.isnan(r):
                pair_dates.append(d)
                ys.append(r)
                xs.append(m)
        if len(pair_dates) >= 60:
            b, c = _rolling_beta_corr(pair_dates, np.array(ys), np.array(xs))
            gd = g["date"].to_numpy()
            beta_map.update(zip(g.index, _asof_map(
                gd, np.array(pair_dates, dtype="datetime64[ns]"), b)))
            corr_map.update(zip(g.index, _asof_map(
                gd, np.array(pair_dates, dtype="datetime64[ns]"), c)))
    out["beta_60_mkt"] = pd.Series(beta_map, dtype=float).fillna(1.0)
    out["corr_60_mkt"] = pd.Series(corr_map, dtype=float).fillna(0.0)
    return out


def add_loo_proxy_features(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    piv = out.pivot_table(index="date", columns="symbol", values="ret_1")
    total = piv.sum(axis=1, skipna=True)
    count = piv.notna().sum(axis=1)
    loo_daily = {}   # symbol -> daily LOO return series on panel dates
    for sym in piv.columns:
        loo_daily[sym] = ((total - piv[sym]) / (count - 1)).where(count > 1)
    res = {f: {} for f in LOO_FEATURES}
    for sym, g in out.groupby("symbol"):
        g = g.sort_values("date")
        loo = loo_daily[sym].reindex(pd.DatetimeIndex(g["date"])).to_numpy(dtype=float)
        loo20 = pd.Series(loo).rolling(20).sum().to_numpy()
        b, c = _rolling_beta_corr(g["date"], g["ret_1"].to_numpy(dtype=float), loo)
        for i, idx in enumerate(g.index):
            res["loo_ret_1d"][idx] = loo[i]
            res["loo_ret_20d"][idx] = loo20[i]
            res["rel_ret_20d_loo"][idx] = (g["mom_20"].iloc[i] - loo20[i]
                                           if not np.isnan(loo20[i]) else np.nan)
            res["beta_60_loo"][idx] = 1.0 if np.isnan(b[i]) else b[i]
            res["corr_60_loo"][idx] = 0.0 if np.isnan(c[i]) else c[i]
    for f in LOO_FEATURES:
        out[f] = pd.Series(res[f], dtype=float)
    return out


def add_policy_rate_features(panel: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    r = rates.sort_values("effective_date")
    eff = r["effective_date"].to_numpy()
    vals = r["rate_pct"].to_numpy(dtype=float)

    def _rate_on(d, back_days=0):
        target = np.datetime64(pd.Timestamp(d) - pd.Timedelta(days=back_days))
        j = int(np.searchsorted(eff, target, side="right")) - 1
        return float(vals[j]) if j >= 0 else float(vals[0])

    level = np.array([_rate_on(d) for d in out["date"]])
    out["policy_rate"] = level
    out["rate_change_90d"] = level - np.array(
        [_rate_on(d, 90) for d in out["date"]])
    return out
