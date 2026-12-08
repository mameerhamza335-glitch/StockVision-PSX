"""Daily live-news logger (Stage 5).

Appends today's NewsAPI headlines and the latest PSX announcements to
data/news/live_log.csv (deduplicated). Run it once a day — on the PC,
the NewsAPI key comes from the NEWSAPI_KEY environment variable or the
project-root .env file (see .env.example). Without a key it still logs
the announcements and says so.

    python scripts/log_daily_news.py
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stockvision.config import ROOT
from stockvision.news.keys import load_newsapi_key
from stockvision.news.live import (append_to_log, fetch_hf_announcements,
                                   fetch_newsapi_headlines, fetch_psx_rss_headlines)


def main() -> None:
    log = ROOT / "data" / "news" / "live_log.csv"
    now = datetime.now(timezone.utc).isoformat()
    total = 0
    rss_added = append_to_log(fetch_psx_rss_headlines(), log, now)
    print(f"psx/dawn rss: +{rss_added} new headlines")
    total += rss_added
    key = load_newsapi_key()
    if key:
        added = append_to_log(fetch_newsapi_headlines(key), log, now)
        print(f"newsapi: +{added} new headlines")
        total += added
    else:
        print("newsapi: skipped (no NEWSAPI_KEY in env or project .env)")
    added = append_to_log(fetch_hf_announcements(), log, now)
    print(f"psx announcements: +{added} new rows")
    total += added
    print(f"total new: {total} -> {log}")


if __name__ == "__main__":
    main()
