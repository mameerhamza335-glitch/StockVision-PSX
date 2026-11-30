"""HMM market regimes — Stage 4 module (descriptive).

A Gaussian HMM with three states, fitted on the TRAIN segment's daily
market series: the equal-weight mean return across the panel's symbols
and its cross-sectional dispersion. States are ordered by realised
volatility and named CALM / NORMAL / STRESS.

Honesty note: the label for a date comes from Viterbi decoding over the
whole series (smoothing), which looks both ways in time. The labels are
therefore DESCRIPTIVE segmentation — used to ask in which market states
the forecaster erred most — never as inputs to a forecast in this stage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STATE_NAMES = ("CALM", "NORMAL", "STRESS")


def market_series(panel: pd.DataFrame) -> pd.DataFrame:
    """Daily market return + cross-sectional dispersion from ret_1.

    A date with a single traded symbol has no dispersion (0.0), and a
    date whose returns are all NaN (the panel's first sessions) is
    dropped — the HMM cannot take NaN input.
    """
    g = panel.groupby("date")["ret_1"]
    out = pd.DataFrame({"mkt_ret": g.mean(), "mkt_disp": g.std()}).reset_index()
    out["mkt_disp"] = out["mkt_disp"].fillna(0.0)
    return out.dropna(subset=["mkt_ret"]).reset_index(drop=True)


class MarketRegimes:
    def __init__(self, n_states: int = 3, seed: int = 42):
        self.n_states, self.seed = n_states, seed
        self.model_ = None
        self.order_: list = []        # raw state -> name, by volatility
        self.state_stats_: dict = {}
        self._mean = self._std = None

    def fit(self, panel: pd.DataFrame, train_end) -> "MarketRegimes":
        from hmmlearn.hmm import GaussianHMM
        ms = market_series(panel)
        train = ms[ms["date"] <= train_end]
        X = train[["mkt_ret", "mkt_disp"]].to_numpy()
        self._mean, self._std = X.mean(axis=0), X.std(axis=0) + 1e-12
        Xn = (X - self._mean) / self._std
        self.model_ = GaussianHMM(n_components=self.n_states,
                                  covariance_type="full", n_iter=200,
                                  random_state=self.seed).fit(Xn)
        raw = self.model_.predict(Xn)
        vols = [train["mkt_ret"].to_numpy()[raw == s].std()
                for s in range(self.n_states)]
        self.order_ = [STATE_NAMES[i] for i in np.argsort(np.argsort(vols))]
        for s in range(self.n_states):
            m = raw == s
            self.state_stats_[self.order_[s]] = {
                "train_days": int(m.sum()),
                "mkt_ret_mean": float(train["mkt_ret"].to_numpy()[m].mean()),
                "mkt_ret_std": float(train["mkt_ret"].to_numpy()[m].std())}
        self._ms = ms
        return self

    def decode(self) -> pd.Series:
        """Smoothed regime label per date of the fitted panel."""
        X = self._ms[["mkt_ret", "mkt_disp"]].to_numpy()
        raw = self.model_.predict((X - self._mean) / self._std)
        labels = [self.order_[s] for s in raw]
        return pd.Series(labels, index=self._ms["date"], name="regime")
