"""Per-symbol ARIMA benchmark — Stage 4 candidate.

Classical univariate benchmark from the reference FYPs (project #804
used ARIMA on price series). Here it models each symbol's daily LOG
RETURN series: the order is selected per symbol by AIC on the TRAIN
segment only, from a small grid, and the parameters are then FIXED.
Forecasts over an eval segment are one-step-ahead walk-forward: after
each forecast the state is updated with the realised observation
(append, refit=False) but parameters are never re-estimated, so no
eval information enters the model. A unit test corrupts later eval
observations and checks that earlier forecasts do not move.

predict() expects the scored rows only (target_return present), which
is what the experiment runner passes.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

ORDERS = ((0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1),
          (2, 0, 1), (1, 0, 2), (2, 0, 2))


class ArimaReturnForecaster:
    def __init__(self, orders=ORDERS):
        self.orders = orders
        self.models_: dict = {}   # symbol -> (order, fitted results)
        self.chosen_: dict = {}   # symbol -> order

    def fit(self, train: pd.DataFrame,
            orders_by_symbol: dict | None = None) -> "ArimaReturnForecaster":
        """Fit per symbol. With orders_by_symbol, the orders are FROZEN
        (taken from an earlier train-only AIC selection) and only the
        parameters are estimated — the final-refit protocol: hyper-
        parameters never get re-chosen on train+validation data."""
        from statsmodels.tsa.arima.model import ARIMA
        for sym, d in train.groupby("symbol"):
            y = d.sort_values("date")["target_return"].dropna().to_numpy()
            if orders_by_symbol is not None:
                raw = orders_by_symbol.get(sym)
                order = tuple(raw) if raw is not None else None
                res = None
                if order is not None:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            res = ARIMA(y, order=order).fit()
                    except Exception:
                        res = None
                self.chosen_[sym] = order
                self.models_[sym] = (order, res)
                continue
            best_order, best_res, best_aic = None, None, np.inf
            for order in self.orders:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        r = ARIMA(y, order=order).fit()
                    if r.aic < best_aic:
                        best_order, best_res, best_aic = order, r, r.aic
                except Exception:
                    continue
            self.chosen_[sym] = best_order
            self.models_[sym] = (best_order, best_res)
        return self

    def predict(self, eval_frame: pd.DataFrame) -> pd.Series:
        """One-step walk-forward forecasts aligned to eval_frame's index."""
        out: dict = {}
        for sym, d in eval_frame.groupby("symbol"):
            d = d.sort_values("date")
            entry = self.models_.get(sym)
            state = entry[1] if entry else None
            for idx, row in d.iterrows():
                if state is None:
                    out[idx] = 0.0
                    continue
                out[idx] = float(state.forecast(1)[0])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    state = state.append([row["target_return"]], refit=False)
        return pd.Series(out)
