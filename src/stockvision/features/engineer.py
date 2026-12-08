"""Causal feature engineering.

LEAKAGE RULE: every feature at date t uses only rows <= t. The target is the
NEXT session's log return, created by shifting the return series by -1, and
the splitter assigns each row to the segment that contains its TARGET date,
so no segment is trained or scored on an outcome realised in another segment.
A dedicated unit test proves future rows cannot change past features.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


class FeatureEngineer:
    FEATURES = [
        "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20",
        "ma_ratio_5_20", "ma_ratio_10_50", "dist_ma20", "dist_ma50",
        "rsi_14", "vol_5", "vol_20", "range_pct", "range_ma5",
        "vol_chg_5", "vol_ma_ratio", "turnover_log",
        "mom_10", "mom_20", "overnight_gap", "close_pos_in_range",
        "vol_regime",  # lagged 20d volatility (also used by the Evidence Gate)
    ]

    @staticmethod
    def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(window).mean()
        loss = (-delta.clip(upper=0)).rolling(window).mean()
        rs = gain / loss.replace(0, np.nan)
        return (100 - 100 / (1 + rs)).fillna(50.0) / 100.0  # scaled 0..1

    def transform_symbol(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.sort_values("date").copy()
        px = d["adj_close"].astype(float)
        # Consistent adjustment: Yahoo's open/high/low are RAW while adj_close
        # carries the split+dividend adjustments. Mixing them fabricates gaps
        # on ex-dividend/split days (the old overnight_gap divided the raw open
        # by the previous ADJUSTED close), so OHLC are rescaled by the same
        # factor (adj_close / close) before any feature combines them.
        adj_factor = px / d["close"].astype(float)
        open_adj = d["open"].astype(float) * adj_factor
        high_adj = d["high"].astype(float) * adj_factor
        low_adj = d["low"].astype(float) * adj_factor
        logret = np.log(px / px.shift(1))
        d["ret_1"] = logret
        for w in (2, 3, 5, 10, 20):
            d[f"ret_{w}"] = logret.rolling(w).sum()
        ma5, ma20, ma10, ma50 = (px.rolling(w).mean() for w in (5, 20, 10, 50))
        d["ma_ratio_5_20"] = ma5 / ma20 - 1
        d["ma_ratio_10_50"] = ma10 / ma50 - 1
        d["dist_ma20"] = px / ma20 - 1
        d["dist_ma50"] = px / ma50 - 1
        d["rsi_14"] = self._rsi(px)
        d["vol_5"] = logret.rolling(5).std()
        d["vol_20"] = logret.rolling(20).std()
        d["vol_regime"] = d["vol_20"]
        d["range_pct"] = (high_adj - low_adj) / px
        d["range_ma5"] = d["range_pct"].rolling(5).mean()
        vol = d["volume"].astype(float)
        d["vol_chg_5"] = np.log1p(vol) - np.log1p(vol.shift(5))
        d["vol_ma_ratio"] = vol / vol.rolling(20).mean() - 1
        # Turnover deliberately uses the RAW close: it is the actual traded
        # value (a liquidity scale), not a return, so adjustment must not
        # distort it.
        d["turnover_log"] = np.log1p(vol * d["close"])
        d["mom_10"] = px / px.shift(10) - 1
        d["mom_20"] = px / px.shift(20) - 1
        d["overnight_gap"] = np.log(open_adj / px.shift(1))
        rng = (high_adj - low_adj).replace(0, np.nan)
        d["close_pos_in_range"] = ((px - low_adj) / rng).fillna(0.5)
        # Targets: next-session log return and its direction. Known only later.
        # target_date is the session the target is realised on; splitters use
        # it to keep every row in the segment that contains its outcome.
        d["target_return"] = logret.shift(-1)
        d["target_up"] = (d["target_return"] > 0).astype(int)
        d["target_date"] = d["date"].shift(-1)
        return d

    def build_panel(self, panel: pd.DataFrame) -> pd.DataFrame:
        parts = [self.transform_symbol(g) for _, g in panel.groupby("symbol", sort=False)]
        out = pd.concat(parts, ignore_index=True)
        out = out.dropna(subset=self.FEATURES).reset_index(drop=True)
        return out


class ChronologicalSplitter:
    """Global date-based 60/15/5/20 split. Refuses random/shuffled splitting."""

    def __init__(self, fractions=(0.60, 0.15, 0.05, 0.20)):
        assert abs(sum(fractions) - 1.0) < 1e-9 and len(fractions) == 4
        self.fractions = fractions

    def split(self, panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
        dates = np.sort(panel["date"].unique())
        n = len(dates)
        i1 = int(n * self.fractions[0]); i2 = i1 + int(n * self.fractions[1]); i3 = i2 + int(n * self.fractions[2])
        cuts = {"train": dates[:i1], "validation": dates[i1:i2], "calibration": dates[i2:i3], "test": dates[i3:]}
        out = {}
        for name, ds in cuts.items():
            part = panel[panel["date"].isin(ds)].copy()
            # Purge by TARGET date: a row belongs to a segment only if the
            # session its target is realised on also falls in that segment.
            # The previous filter (date < first date of the next segment)
            # could never remove a boundary row — segments are disjoint by
            # date, yet the last row of each segment has its target realised
            # on the next segment's first session, so it silently trained /
            # scored on the neighbouring segment's outcome.
            if name != "test":
                part = part[part["target_date"].isin(ds)]
            out[name] = part.dropna(subset=["target_return"]).reset_index(drop=True) if name != "test" else part.reset_index(drop=True)
        out["_cutoffs"] = {k: (str(v.min()), str(v.max())) for k, v in cuts.items() if len(v)}
        return out
