"""Market-trend & market-implied sentiment features (panel-level, causal).

Why these exist (user hint + sound finance):
- Individual PSX stocks move with the overall market. Same-day market return,
  market volatility and breadth (% of stocks rising) are known at day t's close,
  so they are legal features for forecasting t+1.
- News affects prices through trading behaviour before it can be archived as
  text: overnight gaps, volume shocks and range shocks are the market-implied
  footprint of news/sentiment in daily data. These are computed from day t and
  earlier only — no future information.

Weighting: features are NOT hand-weighted. Tree/linear models learn their
weights from training data, the stacking meta-learner learns ensemble weights
on validation folds, and XAI permutation importance MEASURES each feature's
actual contribution on validation data. That is the correct, intelligent
weighting — and it is reported, not assumed.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


class MarketFeatureEngineer:
    MARKET_FEATURES = ["mkt_ret_1", "mkt_ret_5", "mkt_vol_20", "breadth_1",
                       "rel_strength_1", "rel_strength_5", "beta_60",
                       "sent_gap", "sent_vol_shock", "sent_range_shock"]

    def add_features(self, featured_panel: pd.DataFrame) -> pd.DataFrame:
        df = featured_panel.sort_values(["date", "symbol"]).copy()
        # --- market trend: cross-sectional aggregates per date (day t, known at close) ---
        daily = df.groupby("date")["ret_1"]
        mkt = pd.DataFrame({"mkt_ret_1": daily.mean(),
                            "breadth_1": df.assign(up=(df["ret_1"] > 0).astype(float)).groupby("date")["up"].mean()})
        mkt["mkt_ret_5"] = mkt["mkt_ret_1"].rolling(5).sum()
        mkt["mkt_vol_20"] = mkt["mkt_ret_1"].rolling(20).std()
        df = df.merge(mkt, on="date", how="left")
        # --- relative strength vs market (causal, trailing) ---
        df["rel_strength_1"] = df["ret_1"] - df["mkt_ret_1"]
        df["rel_strength_5"] = df["ret_5"] - df["mkt_ret_5"]
        # --- beta: trailing 60d covariance with market / market variance, per symbol ---
        betas = []
        for _, g in df.groupby("symbol", sort=False):
            cov = g["ret_1"].rolling(60).cov(g["mkt_ret_1"])
            var = g["mkt_ret_1"].rolling(60).var()
            betas.append((cov / var).rename("beta_60"))
        df["beta_60"] = pd.concat(betas).sort_index()
        df = df.sort_index() if df.index.is_monotonic_increasing else df
        # --- market-implied sentiment proxies (news footprint in trading) ---
        df["sent_gap"] = df["overnight_gap"]                       # overnight news reaction
        df["sent_vol_shock"] = df["vol_ma_ratio"]                   # abnormal attention/volume
        df["sent_range_shock"] = df["range_pct"] / df["range_ma5"] - 1  # abnormal intraday excitement
        # range_ma5 can be 0/NaN on illiquid early rows -> inf/NaN. A missing shock
        # is treated as NEUTRAL (0), documented here; never silently propagated.
        df["sent_range_shock"] = df["sent_range_shock"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return df.dropna(subset=["mkt_vol_20", "beta_60"]).reset_index(drop=True)
