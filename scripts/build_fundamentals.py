"""Build the cleaned point-in-time payouts table (Stage 6).

Source: PSXpert's kse100_corporate_payouts_2001_2026.csv (downloaded
and inspected 2026-11-28: 2,336 rows, real 2001-2026 coverage, all 12
project tickers). Known defects handled here, all disclosed:
  * 609 exact duplicate rows -> dropped.
  * the payout_type column is mostly the literal string 'type' (a
    scraping artifact) -> NOT trusted; a row counts as a cash dividend
    when dividend_per_share_pkr > 0, whatever the label says.

Output: data/fundamentals/payouts_clean.csv with
symbol, announcement_date, fiscal_year, dividend_per_share_pkr,
payout_percentage — the point-in-time dividend record (known only
from its announcement date onward).

    python scripts/build_fundamentals.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from stockvision.config import ROOT


def main() -> None:
    raw = pd.read_csv(ROOT / "data" / "news" / "psxpert"
                      / "kse100_corporate_payouts_2001_2026.csv")
    before = len(raw)
    raw = raw.drop_duplicates()
    out = pd.DataFrame({
        "symbol": raw["symbol"].astype(str).str.upper(),
        "announcement_date": pd.to_datetime(raw["announcement_date"],
                                            errors="coerce"),
        "fiscal_year": raw["fiscal_year"],
        "dividend_per_share_pkr": pd.to_numeric(
            raw["dividend_per_share_pkr"], errors="coerce"),
        "payout_percentage": pd.to_numeric(raw["payout_percentage"],
                                           errors="coerce")})
    out = (out.dropna(subset=["announcement_date"])
              .sort_values(["symbol", "announcement_date"])
              .reset_index(drop=True))
    dest = ROOT / "data" / "fundamentals"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "payouts_clean.csv"
    out.to_csv(path, index=False)
    print(f"rows {before} -> {len(out)} after dedupe "
          f"({before - len(out)} duplicates dropped)")
    print("range:", out['announcement_date'].min(), "->",
          out['announcement_date'].max())
    valued = out[(out['dividend_per_share_pkr'] > 0)
                 | (out['payout_percentage'] > 0)]
    valued.to_csv(dest / "payouts_valued.csv", index=False)
    print("rows carrying an actual payout value:", len(valued),
          "— of which 2025-2026:",
          int((valued['announcement_date'].dt.year >= 2025).sum()))
    print("VERDICT: too sparse before 2025 to be a point-in-time "
          "dividend history; NOT used as a model feature (see Stage 6 "
          "notes). The valued subset is saved for transparency.")
    print("saved:", path)


if __name__ == "__main__":
    main()
