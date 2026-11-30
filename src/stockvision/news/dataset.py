"""CNH-PSX cleaning — Stage 5 dataset build.

Source: CNH-PSX (Mendeley Data, DOI 10.17632/mc4s7zvx9c.1, CC BY 4.0),
headlines from The News International with a publishing DATE (no time)
and a Category that is a market label, a sector name, or a stock ticker.

Cleaning rules (deterministic, no information added):
  * the Headlines cell is a stringified Python list — parse it and
    explode to one row per headline;
  * strip the newspaper's trailing junk (',,,,,By our correspondent');
  * map Category to a scope: MARKET / SECTOR / TICKER.
"""
from __future__ import annotations

import ast
import re

import pandas as pd

SECTORS = {"Textile", "OilGas", "Cbank", "PowerGen", "TechComm", "Refinery"}

# Conservative sector membership for the project's 12 symbols: only the
# two CNH-PSX sectors with an unambiguous match are mapped. Fertiliser,
# cement, pharma and IT have no CNH-PSX sector bucket, so FFC, EFERT,
# LUCK, SYS and SEARL get market-level (and any ticker-level) signal only.
SECTOR_OF = {"HBL": "Cbank", "MCB": "Cbank", "UBL": "Cbank",
             "OGDC": "OilGas", "PPL": "OilGas", "MARI": "OilGas",
             "PSO": "OilGas"}


def _clean_text(text: str) -> str:
    text = re.sub(r",{2,}.*$", "", str(text))       # ',,,,,By our correspondent'
    text = re.sub(r"\s+", " ", text).strip(" '\"")
    return text


def _scope_of(category: str) -> tuple[str, str]:
    if category == "Market":
        return "MARKET", ""
    if category in SECTORS:
        return "SECTOR", category
    return "TICKER", category.upper()


def clean_cnh_psx(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in raw.iterrows():
        date = pd.to_datetime(r["Publishing Date"], format="%m/%d/%Y")
        try:
            headlines = ast.literal_eval(r["Headlines"])
            if isinstance(headlines, str):
                headlines = [headlines]
        except (ValueError, SyntaxError):
            headlines = [r["Headlines"]]
        scope, key = _scope_of(str(r["Category"]).strip())
        for h in headlines:
            h = _clean_text(h)
            if h:
                rows.append({"date": date, "headline": h,
                             "category": str(r["Category"]).strip(),
                             "scope": scope, "key": key})
    out = pd.DataFrame(rows)
    out = out.drop_duplicates(subset=["date", "headline", "category"])
    return out.sort_values(["date", "scope", "key"]).reset_index(drop=True)
