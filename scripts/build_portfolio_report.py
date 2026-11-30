"""Build the Stage 7 portfolio report (trailing 3-year window).

    python scripts/build_portfolio_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from stockvision.config import ROOT, SETTINGS
from stockvision.risk.metrics import clean_artifact_returns
from stockvision.risk.portfolio import optimize_portfolio

WINDOW_SESSIONS = 756  # ~3 trading years


def main() -> None:
    panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
    panel = panel.sort_values(["symbol", "date"])
    prev = panel.groupby("symbol")["adj_close"].shift(1)
    panel["ret"] = np.log(panel["adj_close"] / prev)
    panel, dropped = clean_artifact_returns(panel)
    print("dropped artifact returns (full panel):",
          {k: v for k, v in dropped.items() if v})
    piv = panel.pivot_table(index="date", columns="symbol", values="ret")
    window = piv.tail(WINDOW_SESSIONS)
    rates = pd.read_csv(ROOT / "data" / "fundamentals" / "sbp_policy_rate.csv",
                        parse_dates=["effective_date"])
    eff = rates["effective_date"].to_numpy()
    vals = rates["rate_pct"].to_numpy(dtype=float) / 100.0
    j = np.searchsorted(eff, window.index.to_numpy(), side="right") - 1
    rf = float(np.mean(vals[np.maximum(j, 0)]))
    report = optimize_portfolio(window, rf)
    out = ROOT / "results" / "portfolio"
    out.mkdir(parents=True, exist_ok=True)
    (out / "portfolio_report.json").write_text(json.dumps(report, indent=2))
    for name in ("equal_weight", "min_variance", "max_sharpe"):
        p = report[name]
        print(f"{name}: ann_ret {p['ann_return_pct']:.2f}%  vol "
              f"{p['ann_volatility_pct']:.2f}%  sharpe {p['sharpe']:.3f}  "
              f"weights {p['weights']}")
    print("saved:", out / "portfolio_report.json")


if __name__ == "__main__":
    main()
