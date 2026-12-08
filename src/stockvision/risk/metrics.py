"""Risk assessment — Stage 7 (investor decision support, from the
PSX Stock Analysis reference project #1506).

Descriptive statistics of REALISED returns — not forecasts and not
promises. All series are daily log returns unless stated. The
risk-free rate is the SBP policy rate in force on each day (the
verified Stage 6 series), converted to a daily rate; Sharpe/Sortino
are therefore excess over the actual policy-rate path, not over a
made-up constant.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252

# Yahoo's adjusted prices contain a handful of impossible single-day
# moves (adjustment-factor glitches): 27 boundary days in the whole
# panel have |log return| > 0.30 (~35%), which no PSX daily price
# limit has ever permitted for these large caps. For DESCRIPTIVE risk
# statistics those returns (and the following day's, which is priced
# off the glitched level) are dropped and counted — see
# clean_artifact_returns. The forecasting dataset itself is untouched.
ARTIFACT_LOG_RET = 0.30


def clean_artifact_returns(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop artifact returns (and their mirror next-day returns) from
    a frame with columns symbol/date/ret. Returns (cleaned, counts)."""
    out = frame.sort_values(["symbol", "date"]).copy()
    counts: dict[str, int] = {}
    drop = pd.Series(False, index=out.index)
    for sym, g in out.groupby("symbol"):
        bad = g["ret"].abs() > ARTIFACT_LOG_RET
        mirror = bad.shift(1, fill_value=False)
        d = bad | mirror
        counts[sym] = int(d.sum())
        drop.loc[g.index] = d.to_numpy()
    return out[~drop].reset_index(drop=True), counts


def max_drawdown(prices: np.ndarray) -> float:
    """Largest peak-to-trough decline, as a positive fraction."""
    prices = np.asarray(prices, dtype=float)
    if len(prices) == 0:
        return float("nan")
    peak = np.maximum.accumulate(prices)
    dd = (peak - prices) / peak
    return float(np.max(dd))


def value_at_risk(returns: np.ndarray, level: float = 0.95) -> float:
    """Historical VaR: the loss (positive fraction) exceeded on
    (1 - level) of days."""
    returns = np.asarray(returns, dtype=float)
    return float(-np.percentile(returns, (1.0 - level) * 100.0))


def expected_shortfall(returns: np.ndarray, level: float = 0.95) -> float:
    """Mean loss on days beyond VaR (positive fraction)."""
    returns = np.asarray(returns, dtype=float)
    cutoff = np.percentile(returns, (1.0 - level) * 100.0)
    tail = returns[returns <= cutoff]
    return float(-np.mean(tail)) if len(tail) else float("nan")


def symbol_risk(returns: pd.Series, rf_daily: pd.Series | None = None,
                market: pd.Series | None = None) -> dict:
    """Risk summary for one symbol's daily log returns.

    `returns` and `market` are indexed by date; `rf_daily` is the
    daily risk-free rate indexed by date (reindexed onto returns).
    """
    r = returns.dropna()
    if rf_daily is not None:
        rf = rf_daily.reindex(r.index).ffill().fillna(0.0)
        excess = r - rf
    else:
        excess = r
    ann_ret = float(r.mean() * TRADING_DAYS)
    ann_vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
    ex_ann = float(excess.mean() * TRADING_DAYS)
    downside = excess[excess < 0]
    dd_vol = (float(np.sqrt((downside ** 2).mean()) * np.sqrt(TRADING_DAYS))
              if len(downside) else 0.0)
    prices = np.exp(r.cumsum())
    out = {
        "n_sessions": int(len(r)),
        "ann_return_pct": ann_ret * 100.0,
        "ann_volatility_pct": ann_vol * 100.0,
        "sharpe": (ex_ann / ann_vol) if ann_vol > 0 else float("nan"),
        "sortino": (ex_ann / dd_vol) if dd_vol > 0 else float("nan"),
        "var_95_pct": value_at_risk(r.to_numpy(), 0.95) * 100.0,
        "var_99_pct": value_at_risk(r.to_numpy(), 0.99) * 100.0,
        "es_95_pct": expected_shortfall(r.to_numpy(), 0.95) * 100.0,
        "es_99_pct": expected_shortfall(r.to_numpy(), 0.99) * 100.0,
        "max_drawdown_pct": max_drawdown(prices) * 100.0,
        "worst_day_pct": float(r.min() * 100.0),
        "best_day_pct": float(r.max() * 100.0),
    }
    if market is not None:
        pair = pd.concat([r, market], axis=1, join="inner").dropna()
        pair.columns = ["r", "m"]
        if len(pair) >= 60 and pair["m"].var() > 0:
            out["beta_vs_kse100"] = float(
                pair["r"].cov(pair["m"]) / pair["m"].var())
            out["corr_vs_kse100"] = float(pair["r"].corr(pair["m"]))
    return out


def panel_risk_report(panel: pd.DataFrame, index_df: pd.DataFrame,
                      rates: pd.DataFrame) -> pd.DataFrame:
    """Per-symbol risk table over the panel's full history."""
    raw = panel.sort_values(["symbol", "date"]).copy()
    prev = raw.groupby("symbol")["adj_close"].shift(1)
    raw["ret"] = np.log(raw["adj_close"] / prev)
    raw, dropped = clean_artifact_returns(raw)
    idx = index_df.sort_values("date")
    mkt = pd.Series(np.log(idx["close"] / idx["close"].shift(1)).to_numpy(),
                    index=pd.DatetimeIndex(idx["date"]))
    r = rates.sort_values("effective_date")
    eff = r["effective_date"].to_numpy()
    vals = r["rate_pct"].to_numpy(dtype=float) / 100.0 / TRADING_DAYS

    def _rf_series(dates):
        j = np.searchsorted(eff, dates.to_numpy(), side="right") - 1
        return pd.Series(np.where(j >= 0, vals[np.maximum(j, 0)], vals[0]),
                         index=dates)

    rows = {}
    for sym, g in raw.groupby("symbol"):
        rets = g.set_index("date")["ret"]
        rows[sym] = symbol_risk(rets, rf_daily=_rf_series(rets.index),
                                market=mkt)
    table = pd.DataFrame(rows).T
    table.attrs["dropped_artifact_returns"] = dropped
    return table
