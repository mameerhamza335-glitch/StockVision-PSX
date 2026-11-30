"""Causally-aligned news-sentiment features — Stage 5.

Alignment rule (the project's no-look-ahead rule, applied to news):
CNH-PSX headlines carry a DATE but no time, so a headline dated d may
have appeared after that day's close. It is therefore usable only for
sessions strictly after d. For a panel row at session t:

  * the 1-session window is headlines dated in [prev session, t)
  * the 5-session window is headlines dated in [session t-5, t)

so a headline never enters the features of its own session's row, and
first enters the NEXT session's row. Windows are taken over each
symbol's own session calendar. When a window holds no headlines the
sentiment is 0.0 (neutral) and the count feature says so — no value is
ever invented for a day without real coverage.

Scopes: the symbol's own TICKER headlines, its SECTOR headlines
(dataset.SECTOR_OF; only banks and oil & gas map), and MARKET
headlines, which apply to every symbol.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from stockvision.news.dataset import SECTOR_OF

SENTIMENT_FEATURES = [
    "sent_ticker_1", "news_ticker_1", "sent_ticker_5", "news_ticker_5",
    "sent_sector_1", "news_sector_1", "sent_sector_5",
    "sent_market_1", "news_market_1", "sent_market_5", "news_market_5",
    "has_ticker_news",
]


class _ScopeSeries:
    """Sorted news dates + sentiments with cumulative sums for windows."""

    def __init__(self, dates: np.ndarray, sentiments: np.ndarray):
        order = np.argsort(dates)
        self.dates = dates[order]
        self.cum = np.concatenate([[0.0], np.cumsum(sentiments[order])])

    def window(self, lo, hi) -> tuple[float, int]:
        """(mean sentiment, count) of headlines with lo <= date < hi."""
        r = int(np.searchsorted(self.dates, np.datetime64(hi), side="left"))
        l = int(np.searchsorted(self.dates, np.datetime64(lo), side="left"))
        n = r - l
        if n <= 0:
            return 0.0, 0
        return float((self.cum[r] - self.cum[l]) / n), n

    def count_before(self, hi) -> int:
        return int(np.searchsorted(self.dates, np.datetime64(hi), side="left"))


def _series(scored: pd.DataFrame, scope: str, key: str) -> _ScopeSeries:
    part = scored[(scored["scope"] == scope) & (scored["key"] == key)]
    return _ScopeSeries(part["date"].to_numpy(), part["sentiment"].to_numpy())


def add_sentiment_features(panel: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    scored = scored.copy()
    scored["date"] = pd.to_datetime(scored["date"])
    # A scored CSV read back from disk turns the MARKET scope's empty
    # key into NaN — normalise, or every market window silently comes
    # back empty (caught by the Stage 5 smoke's coverage report).
    scored["key"] = scored["key"].fillna("").astype(str)
    scored["scope"] = scored["scope"].astype(str)
    market = _series(scored, "MARKET", "")
    sectors = {k: _series(scored, "SECTOR", k)
               for k in set(SECTOR_OF.values())}
    tickers = {k: _series(scored, "TICKER", k)
               for k in scored.loc[scored["scope"] == "TICKER", "key"].unique()}
    empty = _ScopeSeries(np.array([], dtype="datetime64[ns]"), np.array([]))

    out = panel.copy()
    values: dict[str, dict] = {f: {} for f in SENTIMENT_FEATURES}
    for sym, group in panel.groupby("symbol"):
        g = group.sort_values("date")
        dates = list(g["date"])
        tser = tickers.get(sym, empty)
        sser = sectors.get(SECTOR_OF.get(sym, ""), empty)
        for i, idx in enumerate(g.index):
            t = dates[i]
            lo1 = dates[i - 1] if i >= 1 else t - pd.Timedelta(days=36500)
            lo5 = dates[i - 5] if i >= 5 else t - pd.Timedelta(days=36500)
            st1, nt1 = tser.window(lo1, t)
            st5, nt5 = tser.window(lo5, t)
            ss1, ns1 = sser.window(lo1, t)
            ss5, _ns5 = sser.window(lo5, t)
            sm1, nm1 = market.window(lo1, t)
            sm5, nm5 = market.window(lo5, t)
            row = {"sent_ticker_1": st1, "news_ticker_1": float(nt1),
                   "sent_ticker_5": st5, "news_ticker_5": float(nt5),
                   "sent_sector_1": ss1, "news_sector_1": float(ns1),
                   "sent_sector_5": ss5,
                   "sent_market_1": sm1, "news_market_1": float(nm1),
                   "sent_market_5": sm5, "news_market_5": float(nm5),
                   "has_ticker_news": float(tser.count_before(t) > 0)}
            for f, v in row.items():
                values[f][idx] = v
    for f in SENTIMENT_FEATURES:
        out[f] = pd.Series(values[f], dtype=float)
    return out
