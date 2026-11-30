"""Build the SBP policy-rate series (Stage 6).

Provenance — every row verified 2026-11-28:
  * 2007-08-01 .. 2025-12-16: the State Bank of Pakistan's official
    document "SBP's Reverse Repo, Repo and Policy (Target) Rates"
    (DMMD), read in full. Before 25-May-2015 the series is the Reverse
    Repo (ceiling) rate, which the document's own footnotes state
    "remained as SBP Policy rate till May 24, 2015"; from 25-May-2015
    it is the Policy (Target) Rate. Dates are EFFECTIVE dates.
    Cross-checks: 22.00% Jun-2023 -> Jun-2024, 15% Nov-2024,
    13% Dec-2024, 11% May-2025 — all match the official table.
  * 2026-04-28 -> 11.50 and 2026-10-27 -> 12.00: not in that document
    (it ends Dec-2025); verified separately from SBP's own DMMD
    circular page and the Oct-2026 Monetary Policy Statement, plus
    Business Recorder / Dawn / Tribune coverage of both meetings.

Output: data/fundamentals/sbp_policy_rate.csv (effective_date, rate_pct).

    python scripts/build_policy_rate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from stockvision.config import ROOT

# (effective_date, policy rate %) — see module docstring for provenance.
SERIES = [
    ("2007-08-01", 10.00),  # in force when the price panel begins
    ("2008-02-01", 10.50), ("2008-05-23", 12.00), ("2008-07-30", 13.00),
    ("2008-11-13", 15.00), ("2009-04-21", 14.00), ("2009-08-17", 13.00),
    ("2009-11-25", 12.50), ("2010-08-02", 13.00), ("2010-09-30", 13.50),
    ("2010-11-30", 14.00), ("2011-08-01", 13.50), ("2011-10-10", 12.00),
    ("2012-08-13", 10.50), ("2012-10-08", 10.00), ("2012-12-17", 9.50),
    ("2013-06-24", 9.00), ("2013-09-16", 9.50), ("2013-11-18", 10.00),
    ("2014-11-17", 9.50), ("2015-01-26", 8.50), ("2015-03-24", 8.00),
    ("2015-05-25", 6.50), ("2015-09-14", 6.00), ("2016-05-23", 5.75),
    ("2018-01-29", 6.00), ("2018-05-28", 6.50), ("2018-07-16", 7.50),
    ("2018-10-01", 8.50), ("2018-12-03", 10.00), ("2019-02-01", 10.25),
    ("2019-04-01", 10.75), ("2019-05-21", 12.25), ("2019-07-17", 13.25),
    ("2020-03-18", 12.50), ("2020-03-25", 11.00), ("2020-04-17", 9.00),
    ("2020-05-18", 8.00), ("2020-06-26", 7.00), ("2021-09-21", 7.25),
    ("2021-11-22", 8.75), ("2021-12-15", 9.75), ("2022-04-08", 12.25),
    ("2022-05-24", 13.75), ("2022-07-13", 15.00), ("2022-11-28", 16.00),
    ("2023-01-24", 17.00), ("2023-03-03", 20.00), ("2023-04-05", 21.00),
    ("2023-06-27", 22.00), ("2024-06-11", 20.50), ("2024-07-30", 19.50),
    ("2024-09-13", 17.50), ("2024-11-05", 15.00), ("2024-12-17", 13.00),
    ("2025-01-28", 12.00), ("2025-05-06", 11.00), ("2025-12-16", 10.50),
    ("2026-04-28", 11.50), ("2026-10-27", 12.00),
]


def main() -> None:
    df = pd.DataFrame(SERIES, columns=["effective_date", "rate_pct"])
    df["effective_date"] = pd.to_datetime(df["effective_date"])
    assert df["effective_date"].is_monotonic_increasing
    dest = ROOT / "data" / "fundamentals"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "sbp_policy_rate.csv"
    df.to_csv(path, index=False)
    print(f"{len(df)} steps, {df['effective_date'].min().date()} -> "
          f"{df['effective_date'].max().date()}; saved: {path}")


if __name__ == "__main__":
    main()
