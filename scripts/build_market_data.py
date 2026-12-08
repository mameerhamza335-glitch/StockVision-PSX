"""Stage 6 — place the VERIFIED KSE-100 history into data/fundamentals
and re-validate it there.

Source file: PSXpert's kse100_index_history_2002_2026.csv, downloaded
from github.com/MuHamzaSheikh/PSXpert and inspected 2026-11-28:
6,127 rows, symbol KSE100 only (no KSE100PR mixing), 2002-01-01 ->
2026-10-13, zero duplicate dates, zero missing/invalid closes, and
change_pct internally consistent with the closes on 100% of rows.
Decisive external check: the file's last-session close of every year
2016-2025 equals the State Bank of Pakistan's official published
year-end KSE-100 level EXACTLY (all ten years, difference 0.00), and
2024-11-28 closes at 100,082.77 — the day the index crossed 100,000.
Known limitation, disclosed: 262 of the panel's 4,908 sessions (~5%,
scattered evenly across years) are absent from the file; features are
computed from the index's own observation calendar (last real
observation), never by interpolating a level for a missing date.
The series ends 2026-10-13 while the price panel ends 2026-11-20, so
index-based experiments use the matched period (rows <= 2026-10-13).

    python scripts/build_market_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from stockvision.config import ROOT

SBP_YEAR_END = {2016: 47806.97, 2017: 40471.48, 2018: 37066.67,
                2019: 40735.08, 2020: 43755.38, 2021: 44596.07,
                2022: 40420.45, 2023: 62451.04, 2024: 115126.90,
                2025: 174054.32}


def main() -> None:
    src = ROOT / "data" / "news" / "psxpert" / "kse100_index_history_2002_2026.csv"
    df = pd.read_csv(src, parse_dates=["date"])[["date", "close"]]
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for year, anchor in SBP_YEAR_END.items():
        sub = df[df["date"].dt.year == year]
        assert len(sub) and abs(sub.iloc[-1]["close"] - anchor) < 0.01, year
    dest = ROOT / "data" / "fundamentals" / "kse100_index_history.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    print(f"KSE-100 verified: {len(df)} rows, {df['date'].min().date()} -> "
          f"{df['date'].max().date()}; all 10 SBP year-end anchors exact; "
          f"saved: {dest}")


if __name__ == "__main__":
    main()
