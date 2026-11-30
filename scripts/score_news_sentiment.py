"""Score the cleaned CNH-PSX headlines (Stage 5).

Chunked and resumable: progress is appended to the output CSV, and a
re-run continues where the previous one stopped (the cleaned file's
row order is deterministic).

    python scripts/score_news_sentiment.py --scorer lexicon
    python scripts/score_news_sentiment.py --scorer finbert
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from stockvision.config import ROOT
from stockvision.news.finbert import FinBertScorer, LexiconScorer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", choices=("lexicon", "finbert"), required=True)
    ap.add_argument("--chunk", type=int, default=1000)
    args = ap.parse_args()
    clean = pd.read_csv(ROOT / "data" / "news" / "cnh_psx_clean.csv",
                        parse_dates=["date"])
    out = ROOT / "data" / "news" / f"cnh_psx_scored_{args.scorer}.csv"
    start = 0
    if out.exists():
        start = len(pd.read_csv(out, usecols=["headline"]))
    if start >= len(clean):
        print("already complete:", out, start, "rows")
        return
    scorer = LexiconScorer() if args.scorer == "lexicon" else FinBertScorer()
    print(f"scoring {len(clean) - start} headlines with {args.scorer} "
          f"(resuming at {start})", flush=True)
    for i in range(start, len(clean), args.chunk):
        part = clean.iloc[i: i + args.chunk].copy()
        res = scorer.score(part["headline"].tolist())
        for k, v in res.items():
            part[k] = v
        part["scorer"] = args.scorer
        part.to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"  {min(i + args.chunk, len(clean))}/{len(clean)}", flush=True)
    print("saved:", out)


if __name__ == "__main__":
    main()
