"""Stage 5 news: CNH-PSX cleaning, causal alignment, live-log dedupe."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from stockvision.news.dataset import clean_cnh_psx
from stockvision.news.features import add_sentiment_features


def test_clean_cnh_psx_parses_and_maps_scopes():
    raw = pd.DataFrame({
        "Publishing Date": ["4/1/2006", "4/2/2006", "4/2/2006", "4/3/2006"],
        "Headlines": ["['KSE index plunges by 83 points']",
                      "['Stocks rally,,,,,By our correspondent', 'Second headline']",
                      "['Bank shares gain']",
                      "['HBL declares dividend']"],
        "Category": ["Market", "Market", "Cbank", "HBL"]})
    out = clean_cnh_psx(raw)
    assert len(out) == 5  # the two-headline cell explodes
    scopes = set(zip(out["scope"], out["key"]))
    assert ("MARKET", "") in scopes
    assert ("SECTOR", "Cbank") in scopes
    assert ("TICKER", "HBL") in scopes
    assert not out["headline"].str.contains(",,,,,").any()
    assert out["date"].min() == pd.Timestamp("2006-04-01")


def _toy_panel():
    return pd.DataFrame({
        "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
        "symbol": ["HBL"] * 3})


def _toy_scored():
    return pd.DataFrame({
        "date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
        "scope": ["TICKER", "MARKET"], "key": ["HBL", ""],
        "sentiment": [0.8, -0.6]})


def test_sentiment_alignment_is_lag1():
    out = add_sentiment_features(_toy_panel(), _toy_scored())
    r = out.set_index("date")
    # A headline dated d never enters session d's own row.
    assert r.loc["2020-01-01", "news_ticker_1"] == 0
    assert r.loc["2020-01-02", "news_market_1"] == 0
    # It enters the NEXT session's 1-session window...
    assert r.loc["2020-01-02", "news_ticker_1"] == 1
    assert r.loc["2020-01-02", "sent_ticker_1"] == 0.8
    assert r.loc["2020-01-03", "news_market_1"] == 1
    assert r.loc["2020-01-03", "sent_market_1"] == -0.6
    # ...and stays in the 5-session window after leaving the 1-session one.
    assert r.loc["2020-01-03", "news_ticker_1"] == 0
    assert r.loc["2020-01-03", "news_ticker_5"] == 1
    assert r.loc["2020-01-03", "sent_ticker_5"] == 0.8
    assert r.loc["2020-01-03", "has_ticker_news"] == 1


def test_market_scope_survives_csv_roundtrip(tmp_path):
    # Regression: the MARKET key is an empty string, which a CSV
    # round-trip turns into NaN — the features must still find it.
    p = tmp_path / "scored.csv"
    _toy_scored().to_csv(p, index=False)
    scored = pd.read_csv(p, parse_dates=["date"])
    out = add_sentiment_features(_toy_panel(), scored)
    r = out.set_index("date")
    assert r.loc["2020-01-03", "news_market_1"] == 1
    assert r.loc["2020-01-03", "sent_market_1"] == -0.6


def test_event_features_lag1_and_counts():
    from stockvision.news.events import add_event_features
    panel = pd.DataFrame({
        "date": pd.bdate_range("2021-03-01", periods=8), "symbol": ["HBL"] * 8})
    ann = pd.DataFrame({
        "date": pd.to_datetime(["2021-03-02", "2021-03-04"]),
        "symbol": ["HBL", "HBL"], "event": ["earn", "div"]})
    out = add_event_features(panel, ann).set_index("date")
    d = pd.Timestamp
    # The earnings announcement dated Mar 2 is NOT in Mar 2's own row...
    assert out.loc[d("2021-03-02"), "evt_earn_5"] == 0
    # ...it enters the next session's row.
    assert out.loc[d("2021-03-03"), "evt_earn_5"] == 1
    assert out.loc[d("2021-03-03"), "sessions_since_earn"] == 1
    # Dividend dated Mar 4 first counts on Mar 5.
    assert out.loc[d("2021-03-04"), "evt_div_5"] == 0
    assert out.loc[d("2021-03-05"), "evt_div_5"] == 1
    assert out.loc[d("2021-03-05"), "evt_all_5"] == 2


def test_live_log_append_dedupes(tmp_path):
    from stockvision.news.live import append_to_log
    log = tmp_path / "live_log.csv"
    rows = [{"source": "newsapi", "published_at": "2026-11-27T10:00:00",
             "title": "PSX rises", "ticker": "", "url": "http://x"}]
    assert append_to_log(rows, log, fetched_at="2026-11-28T00:00:00") == 1
    assert append_to_log(rows, log, fetched_at="2026-11-28T01:00:00") == 0
    assert len(pd.read_csv(log)) == 1
