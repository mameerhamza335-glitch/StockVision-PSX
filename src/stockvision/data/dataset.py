"""Data layer: downloading, validation and auditing of PSX OHLCV data.

Design notes (viva):
- Primary source: Yahoo Finance ``SYMBOL.KA`` because it provides an
  adjusted close series (split/dividend adjusted), which the blueprint requires.
- Every download is audited: rows, date range, missing values, duplicates and a
  SHA-256 hash are recorded. A symbol that fails is reported, never silently dropped.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class SymbolAudit:
    symbol: str
    rows: int = 0
    first_date: str | None = None
    last_date: str | None = None
    missing_cells: int = 0
    duplicate_dates: int = 0
    invalid_rows: int = 0
    status: str = "pending"
    note: str = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class DataValidator:
    """Validates one symbol's OHLCV frame. Pure functions -> easy to unit test."""

    REQUIRED = ["date", "open", "high", "low", "close", "adj_close", "volume"]

    @staticmethod
    def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, SymbolAudit, list[str]]:
        audit = SymbolAudit(symbol=str(df["symbol"].iloc[0]) if len(df) else "UNKNOWN")
        issues: list[str] = []
        if list(df.columns) and any(c not in df.columns for c in DataValidator.REQUIRED):
            issues.append("missing_required_columns")
        audit.rows = int(len(df))
        audit.missing_cells = int(df[DataValidator.REQUIRED[1:]].isna().sum().sum()) if len(df) else 0
        audit.duplicate_dates = int(df.duplicated(subset=["date"]).sum()) if len(df) else 0
        if len(df):
            audit.first_date, audit.last_date = str(df["date"].min().date()), str(df["date"].max().date())
        bad = (
            (df["close"] <= 0) | (df["open"] <= 0) |
            (df["high"] < df[["open", "close"]].max(axis=1)) |
            (df["low"] > df[["open", "close"]].min(axis=1)) |
            (df["volume"] < 0)
        )
        audit.invalid_rows = int(bad.sum())
        clean = df.loc[~bad].drop_duplicates(subset=["date"]).sort_values("date")
        clean = clean.dropna(subset=["close", "adj_close"]).reset_index(drop=True)
        audit.status = "ok" if audit.invalid_rows == 0 and audit.duplicate_dates == 0 else "cleaned"
        if audit.invalid_rows: issues.append(f"removed_{audit.invalid_rows}_invalid_ohlc_rows")
        if audit.duplicate_dates: issues.append(f"removed_{audit.duplicate_dates}_duplicate_dates")
        return clean, audit, issues


class PSXDataDownloader:
    """Downloads daily OHLCV from Yahoo Finance (.KA) with an audited manifest."""

    def __init__(self, raw_dir: Path):
        self.raw_dir = Path(raw_dir); self.raw_dir.mkdir(parents=True, exist_ok=True)

    def download_symbol(self, symbol: str, period: str = "max") -> pd.DataFrame:
        import yfinance as yf  # imported lazily so unit tests don't need network
        hist = yf.Ticker(f"{symbol}.KA").history(period=period, auto_adjust=False)
        if hist is None or hist.empty:
            return pd.DataFrame(columns=DataValidator.REQUIRED + ["symbol"])
        hist = hist.reset_index().rename(columns={
            "Date": "date", "Open": "open", "High": "high", "Low": "low",
            "Close": "close", "Adj Close": "adj_close", "Volume": "volume"})
        hist["date"] = pd.to_datetime(hist["date"]).dt.tz_localize(None).dt.normalize()
        hist["symbol"] = symbol
        keep = DataValidator.REQUIRED + ["symbol"]
        return hist[keep].sort_values("date").reset_index(drop=True)

    def download_all(self, symbols, period: str = "max") -> tuple[pd.DataFrame, dict]:
        frames, audits = [], []
        for sym in symbols:
            raw = self.download_symbol(sym, period)
            if raw.empty:
                a = SymbolAudit(symbol=sym, status="failed", note="no data returned by source")
                audits.append(a.to_dict()); continue
            clean, audit, issues = DataValidator.validate(raw)
            audit.note = "; ".join(issues)
            audits.append(audit.to_dict())
            clean.to_csv(self.raw_dir / f"{sym}.csv", index=False)
            frames.append(clean)
        panel = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if not panel.empty:
            panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)
            panel.to_csv(self.raw_dir / "psx_panel.csv", index=False)
        digest = hashlib.sha256(pd.util.hash_pandas_object(
            panel[["symbol", "date", "close"]], index=True).values.tobytes()).hexdigest() if not panel.empty else "empty"
        manifest = {"source": "Yahoo Finance (PSX .KA tickers, Adj Close)", "period_requested": period,
                    "dataset_sha256": digest, "symbols_ok": [a["symbol"] for a in audits if a["status"] != "failed"],
                    "audit": audits}
        (self.raw_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
        return panel, manifest
