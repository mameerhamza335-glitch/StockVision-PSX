"""Live news logging — Stage 5 (present-day accumulation).

Two live sources, appended to one deduplicated log so that REAL
sentiment history accumulates from now on (the honest fix for the
missing historical archive):

  * NewsAPI headlines (needs the user's free key — see keys.py; on the
    user's PC the key comes from the NEWSAPI_KEY env var or the
    project-root .env file; free tier covers roughly the last month).
  * PSX corporate announcements via the Hugging Face mirror
    `rafaytalha23/psx-announcements-data` (MIT; ticker + title + full
    timestamp; recent coverage only — verified 2026-11-28).

Log rows: source, published_at, title, ticker, url, fetched_at.
Dedupe key: (source, title, published_at) — re-running the logger
never duplicates a headline.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

LOG_COLUMNS = ["source", "published_at", "title", "ticker", "url", "fetched_at"]
HF_ROWS_API = ("https://datasets-server.huggingface.co/rows"
               "?dataset=rafaytalha23%2Fpsx-announcements-data"
               "&config=default&split=train&offset={offset}&length=100")


def append_to_log(rows: list[dict], path, fetched_at: str) -> int:
    """Append new rows to the log; returns how many were added."""
    path = Path(path)
    new = pd.DataFrame([{**r, "fetched_at": fetched_at} for r in rows],
                       columns=LOG_COLUMNS)
    if new.empty:
        return 0
    if path.exists():
        old = pd.read_csv(path, dtype=str).fillna("")
        seen = set(zip(old["source"], old["title"], old["published_at"]))
        new = new[~new.apply(lambda r: (r["source"], r["title"],
                                        r["published_at"]) in seen, axis=1)]
        if new.empty:
            return 0
        new.to_csv(path, mode="a", header=False, index=False)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        new.to_csv(path, index=False)
    return len(new)


def fetch_newsapi_headlines(api_key: str, query: str = "PSX OR \"Pakistan Stock Exchange\" OR KSE-100",
                            page_size: int = 100) -> list[dict]:
    params = urllib.parse.urlencode({"q": query, "language": "en",
                                     "sortBy": "publishedAt",
                                     "pageSize": page_size})
    req = urllib.request.Request(
        f"https://newsapi.org/v2/everything?{params}",
        headers={"X-Api-Key": api_key})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [{"source": "newsapi", "published_at": a.get("publishedAt", ""),
             "title": a.get("title", ""), "ticker": "",
             "url": a.get("url", "")}
            for a in payload.get("articles", [])]


def _parse_hf_date(value: str) -> str:
    for fmt in ("%b %d, %Y %I:%M %p", "%b %d, %Y"):
        try:
            return pd.to_datetime(value, format=fmt).isoformat()
        except (ValueError, TypeError):
            continue
    return str(value)


def fetch_hf_announcements(max_rows: int = 10000) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while offset < max_rows:
        with urllib.request.urlopen(HF_ROWS_API.format(offset=offset),
                                    timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = payload.get("rows", [])
        if not batch:
            break
        for item in batch:
            r = item["row"]
            rows.append({"source": "psx_announcements_hf",
                         "published_at": _parse_hf_date(r.get("date", "")),
                         "title": r.get("title", ""),
                         "ticker": r.get("ticker", ""),
                         "url": r.get("pdf_url", "")})
        offset += len(batch)
    return rows
