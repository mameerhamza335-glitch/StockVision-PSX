"""Portfolio optimisation — Stage 7 (from reference project #1506).

Markowitz mean-variance on the project's 12 symbols, long-only,
weights summing to 1. IMPORTANT: the optimiser describes the PAST
window it was fitted on. In-sample optimal weights are notoriously
unstable out of sample; the report labels them as such, and nothing
here is a recommendation or a promise of future performance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from stockvision.risk.metrics import TRADING_DAYS


def portfolio_stats(weights: np.ndarray, mean_daily: np.ndarray,
                    cov_daily: np.ndarray, rf_annual: float) -> dict:
    w = np.asarray(weights, dtype=float)
    ann_ret = float(w @ mean_daily * TRADING_DAYS)
    ann_vol = float(np.sqrt(w @ cov_daily @ w * TRADING_DAYS))
    return {"ann_return_pct": ann_ret * 100.0,
            "ann_volatility_pct": ann_vol * 100.0,
            "sharpe": ((ann_ret - rf_annual) / ann_vol) if ann_vol > 0
            else float("nan")}


def _solve(objective, n: int) -> np.ndarray:
    x0 = np.full(n, 1.0 / n)
    res = minimize(objective, x0, method="SLSQP",
                   bounds=[(0.0, 1.0)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
                   options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        raise RuntimeError(f"optimisation failed: {res.message}")
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def optimize_portfolio(returns: pd.DataFrame, rf_annual: float) -> dict:
    """returns: daily log returns, columns = symbols, dates as index.

    Returns equal-weight, minimum-variance and maximum-Sharpe
    portfolios plus a small efficient-frontier sample."""
    R = returns.dropna()
    if R.shape[0] < 250 or R.shape[1] < 2:
        raise ValueError("need >= 250 aligned sessions and >= 2 symbols")
    symbols = list(R.columns)
    mu = R.mean().to_numpy()
    cov = R.cov().to_numpy()
    n = len(symbols)

    def _pack(w):
        return {"weights": {s: round(float(x), 4)
                            for s, x in zip(symbols, w) if x > 0.0005},
                **portfolio_stats(w, mu, cov, rf_annual)}

    ew = np.full(n, 1.0 / n)
    # The variance objective is scaled up: at daily-return magnitudes
    # (~1e-4) SLSQP's default tolerance stops at the starting point.
    min_var = _solve(lambda w: (w @ cov @ w) * 1e6, n)
    neg_sharpe = lambda w: -portfolio_stats(w, mu, cov, rf_annual)["sharpe"]
    max_sharpe = _solve(neg_sharpe, n)
    frontier = []
    targets = np.linspace(mu.min() * TRADING_DAYS, mu.max() * TRADING_DAYS, 8)
    for t in targets:
        def _obj(w, t=t):
            return (w @ cov @ w) * 1e6
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                {"type": "eq",
                 "fun": lambda w, t=t: w @ mu * TRADING_DAYS - t}]
        try:
            res = minimize(_obj, ew, method="SLSQP",
                           bounds=[(0.0, 1.0)] * n, constraints=cons,
                           options={"maxiter": 500, "ftol": 1e-12})
            if res.success:
                frontier.append({
                    "target_ann_return_pct": round(float(t) * 100.0, 2),
                    "ann_volatility_pct": round(
                        float(np.sqrt(res.x @ cov @ res.x * TRADING_DAYS)) * 100.0, 2)})
        except Exception:
            continue
    return {"symbols": symbols, "sessions": int(R.shape[0]),
            "window": [str(R.index.min().date()), str(R.index.max().date())],
            "rf_annual_pct": round(rf_annual * 100.0, 2),
            "equal_weight": _pack(ew),
            "min_variance": _pack(min_var),
            "max_sharpe": _pack(max_sharpe),
            "efficient_frontier": frontier,
            "warning": "Optimised on past data only; in-sample optima are "
                       "unstable out of sample. Not investment advice."}
