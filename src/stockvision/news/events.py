"""PSX announcement EVENT features — Stage 5, second layer.

Source: PSXpert's kse100_corporate_announcements.csv (downloaded and
inspected 2026-11-28: exactly 20,884 rows, all dates parse, no
duplicates; real coverage 2021-2026 — nothing for 2016-2020). These
are official PSX corporate announcements with a ticker and a posting
DATE (no time), so the same lag-1 rule as the headlines applies: an
announcement dated d first enters the NEXT session's row.

Announcement titles are formal notices, so this layer is event
structure, not sentiment: counts of earnings / dividend / material
announcements in trailing session windows, plus sessions since the
last earnings announcement (earnings are quarterly, so this carries
the reporting-cycle position).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_FEATURES = ["evt_earn_5", "evt_div_5", "evt_mat_5", "evt_all_5",
                  "evt_earn_20", "evt_all_20", "sessions_since_earn"]

_CATEGORY_TO_EVENT = {"Earnings Announcements": "earn",
                      "Dividends & Bonus Shares": "div",
                      "Material Disclosures": "mat",
                      "Corporate Events": "corp"}


def load_announcements(path) -> pd.DataFrame:
    """Clean announcements frame: date, symbol, event."""
    raw = pd.read_csv(path)
    out = pd.DataFrame({
        "date": pd.to_datetime(raw["posting_date"], errors="coerce"),
        "symbol": raw["symbol"].astype(str).str.upper(),
        "event": raw["category"].map(_CATEGORY_TO_EVENT)})
    return (out.dropna(subset=["date", "event"])
               .sort_values(["symbol", "date"]).reset_index(drop=True))


def _count(dates: np.ndarray, lo, hi) -> int:
    r = int(np.searchsorted(dates, np.datetime64(hi), side="left"))
    l = int(np.searchsorted(dates, np.datetime64(lo), side="left"))
    return r - l


def add_event_features(panel: pd.DataFrame, ann: pd.DataFrame) -> pd.DataFrame:
    by_symbol: dict = {}
    for sym, g in ann.groupby("symbol"):
        by_symbol[sym] = {ev: g.loc[g["event"] == ev, "date"].to_numpy()
                          for ev in ("earn", "div", "mat", "corp")}
    empty = np.array([], dtype="datetime64[ns]")
    out = panel.copy()
    values: dict[str, dict] = {f: {} for f in EVENT_FEATURES}
    for sym, group in panel.groupby("symbol"):
        g = group.sort_values("date")
        dates = list(g["date"])
        ev_dates = by_symbol.get(sym, {})
        earn = ev_dates.get("earn", empty)
        for i, idx in enumerate(g.index):
            t = dates[i]
            lo5 = dates[i - 5] if i >= 5 else t - pd.Timedelta(days=36500)
            lo20 = dates[i - 20] if i >= 20 else t - pd.Timedelta(days=36500)
            n_earn5 = _count(earn, lo5, t)
            n_all5 = sum(_count(ev_dates.get(ev, empty), lo5, t)
                         for ev in ("earn", "div", "mat", "corp"))
            n_earn20 = _count(earn, lo20, t)
            n_all20 = sum(_count(ev_dates.get(ev, empty), lo20, t)
                          for ev in ("earn", "div", "mat", "corp"))
            # Sessions since the most recent earnings announcement
            # strictly before t (capped; earnings are quarterly).
            pos = int(np.searchsorted(earn, np.datetime64(t), side="left"))
            if pos == 0:
                since = 999.0
            else:
                last = pd.Timestamp(earn[pos - 1])
                since = float(sum(1 for d in dates[:i] if d >= last))
                since = min(since, 999.0)
            row = {"evt_earn_5": float(n_earn5),
                   "evt_div_5": float(_count(ev_dates.get("div", empty), lo5, t)),
                   "evt_mat_5": float(_count(ev_dates.get("mat", empty), lo5, t)),
                   "evt_all_5": float(n_all5),
                   "evt_earn_20": float(n_earn20),
                   "evt_all_20": float(n_all20),
                   "sessions_since_earn": since}
            for f, v in row.items():
                values[f][idx] = v
    for f in EVENT_FEATURES:
        out[f] = pd.Series(values[f], dtype=float)
    return out
