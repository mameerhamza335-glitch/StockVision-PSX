"""Build the cleaned CNH-PSX news dataset (Stage 5).

Reads data/news/CNH-PSX_Ver2.csv (the publisher's file, CC BY 4.0,
DOI 10.17632/mc4s7zvx9c.1) and writes data/news/cnh_psx_clean.csv with
one row per headline: date, headline, category, scope, key.

    python scripts/build_news_dataset.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from stockvision.config import ROOT
from stockvision.news.dataset import clean_cnh_psx


def main() -> None:
    raw = pd.read_csv(ROOT / "data" / "news" / "CNH-PSX_Ver2.csv")
    clean = clean_cnh_psx(raw)
    out = ROOT / "data" / "news" / "cnh_psx_clean.csv"
    clean.to_csv(out, index=False)
    print(f"raw rows {len(raw)} -> clean headlines {len(clean)}")
    print("date range:", clean['date'].min(), "->", clean['date'].max())
    print("by scope:", clean['scope'].value_counts().to_dict())
    tick = clean[clean['scope'] == 'TICKER']['key'].value_counts()
    print("project tickers:", {t: int(tick.get(t, 0)) for t in
          ('HBL', 'MCB', 'UBL', 'OGDC', 'PPL', 'MARI', 'PSO', 'FFC',
           'EFERT', 'LUCK', 'SYS', 'SEARL')})
    print("saved:", out)


if __name__ == "__main__":
    main()
