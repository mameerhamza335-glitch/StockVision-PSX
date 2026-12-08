"""Build the Stage 7 risk report (full history per symbol).

    python scripts/build_risk_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from stockvision.config import ROOT, SETTINGS
from stockvision.risk.metrics import panel_risk_report


def main() -> None:
    panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
    index = pd.read_csv(ROOT / "data" / "fundamentals" / "kse100_index_history.csv",
                        parse_dates=["date"])
    rates = pd.read_csv(ROOT / "data" / "fundamentals" / "sbp_policy_rate.csv",
                        parse_dates=["effective_date"])
    table = panel_risk_report(panel, index, rates)
    out = ROOT / "results" / "risk"
    out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(out / "risk_table.csv")
    payload = {"as_of": str(panel["date"].max().date()),
               "note": "Descriptive statistics of realised returns; the "
                       "risk-free path is the verified SBP policy-rate "
                       "series. Not a forecast.",
               "dropped_artifact_returns": table.attrs.get(
                   "dropped_artifact_returns", {}),
               "artifact_rule": "|log return| > 0.30 in adjusted prices "
                                "is an impossible PSX move (Yahoo factor "
                                "glitch); that return and the next day's "
                                "are dropped from these statistics only.",
               "symbols": {s: {k: (None if pd.isna(v) else round(float(v), 4))
                               for k, v in row.items()}
                           for s, row in table.iterrows()}}
    (out / "risk_report.json").write_text(json.dumps(payload, indent=2))
    print(table[["ann_return_pct", "ann_volatility_pct", "sharpe",
                 "var_95_pct", "max_drawdown_pct"]].round(2).to_string())
    print("saved:", out / "risk_report.json")


if __name__ == "__main__":
    main()
