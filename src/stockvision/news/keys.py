"""Where the NewsAPI key comes from when the code runs standalone.

Two environments run this project's news code:

1. Inside Muse, the key lives in the registered custom.newsapi
   connection and never touches a file. That route belongs to Muse's
   own connector, not to this module.
2. On the user's PC (the final ZIP), there is no Muse connection, so
   the key is read locally, in this order:
     a. the NEWSAPI_KEY environment variable;
     b. a .env file at the project root (copy .env.example, paste the
        key on the NEWSAPI_KEY= line).
   The .env file is personal: never share it, and the packaging step
   must never include a real .env in a ZIP (only .env.example ships).
"""
from __future__ import annotations

import os
from pathlib import Path

from stockvision.config import ROOT

ENV_VAR = "NEWSAPI_KEY"


def _read_dotenv(path: Path) -> dict:
    out: dict = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def load_newsapi_key(root: Path | None = None) -> str | None:
    """Return the locally provided NewsAPI key, or None if not set."""
    v = os.environ.get(ENV_VAR, "").strip()
    if v:
        return v
    v = _read_dotenv((root or ROOT) / ".env").get(ENV_VAR, "").strip()
    return v or None
