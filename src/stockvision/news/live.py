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

import email.utils
import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import timezone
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


def fetch_newsapi_headlines(api_key: str, query: str = '"Pakistan Stock Exchange" OR "KSE-100" OR "KSE100" OR "PSX stock"',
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


def fetch_psx_rss_headlines() -> list[dict]:
    """Fetch live Pakistan Stock Exchange & Business headlines from Google News RSS + Dawn Business RSS."""
    feeds = [
        ("google_news_psx", "https://news.google.com/rss/search?q=%22Pakistan+Stock+Exchange%22+OR+%22KSE-100%22&hl=en-PK&gl=PK&ceid=PK:en"),
        ("dawn_business", "https://www.dawn.com/feeds/business"),
    ]
    rows: list[dict] = []
    for src, url in feeds:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            xml_bytes = urllib.request.urlopen(req, timeout=15).read()
            root = ET.fromstring(xml_bytes)
            for item in root.findall(".//item"):
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub_raw = (item.findtext("pubDate") or "").strip()
                if not title:
                    continue
                try:
                    dt = email.utils.parsedate_to_datetime(pub_raw)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    pub_iso = dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                except Exception:
                    pub_iso = pub_raw
                tl = title.lower()
                tkr = "KSE-100" if ("kse-100" in tl or "kse 100" in tl) else ("PSX" if ("psx" in tl or "stock exchange" in tl) else "PK-BIZ")
                rows.append({
                    "source": src,
                    "published_at": pub_iso,
                    "title": title,
                    "ticker": tkr,
                    "url": link,
                })
        except Exception:
            continue
    return rows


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
