"""Part 2 of the survey-techniques experiment: rerun variant B (cross-asset)
after fixing a merge_asof dtype mismatch (datetime64[us] vs [s]), and finish
variant D_top12, which did not complete in the first run.

Same judging rule: VALIDATION MAE only, test never touched. Results are
appended to results/survey_techniques_results.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from run_survey_techniques import evaluate, results, save  # noqa: E402
from stockvision.config import SETTINGS  # noqa: E402
from stockvision.features.engineer import (  # noqa: E402
    ChronologicalSplitter, FeatureEngineer)


def main() -> None:
    t0 = time.time()
    # Load part-1 results into the shared dict so save() does not wipe them.
    out_path = Path(__file__).resolve().parents[1] / "results" / "survey_techniques_results.json"
    if out_path.exists():
        saved = json.loads(out_path.read_text())
        results.clear()
        results.update(saved)
    panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
    panel = panel[panel.groupby("symbol")["date"].transform("count")
                  >= SETTINGS.min_rows_per_symbol]
    featured = FeatureEngineer().build_panel(panel)
    splits = ChronologicalSplitter(SETTINGS.split).split(featured)
    train, val = splits["train"], splits["validation"]
    F = FeatureEngineer.FEATURES

    # ---- B. Cross-asset (fixed dtypes) ------------------------------------
    try:
        import yfinance as yf

        cross = {}
        for ticker, prefix in (("PKR=X", "usdpkr"), ("BZ=F", "brent")):
            h = yf.Ticker(ticker).history(start="2007-01-01", auto_adjust=True)
            if len(h) == 0:
                raise RuntimeError(f"no data for {ticker}")
            s = np.log(h["Close"])
            cross[prefix] = pd.DataFrame(
                {"date": h.index.tz_localize(None).normalize().astype("datetime64[ns]"),
                 f"{prefix}_ret_1": s.diff().to_numpy(),
                 f"{prefix}_ret_5": s.diff().rolling(5).sum().to_numpy()})
        cdf = cross["usdpkr"].merge(cross["brent"], on="date", how="outer").sort_values("date")
        feat_b = featured.sort_values("date").copy()
        feat_b["date"] = feat_b["date"].astype("datetime64[ns]")
        feat_b = pd.merge_asof(feat_b, cdf, on="date", direction="backward")
        xcols = [c for c in cdf.columns if c != "date"]
        feat_b = feat_b.sort_values(["symbol", "date"])
        feat_b[xcols] = feat_b.groupby("symbol")[xcols].shift(1)  # strictly causal lag
        sp_b = ChronologicalSplitter(SETTINGS.split).split(
            feat_b.sort_values("date").reset_index(drop=True))
        evaluate("B_cross_asset", F + xcols, sp_b["train"], sp_b["validation"])
    except Exception as e:
        results["variants"]["B_cross_asset"] = {"error": str(e)}
        save()
        print(f"[B] FAILED again: {e}", flush=True)

    # ---- D_top12 (finish) ---------------------------------------------------
    ranking = results.get("feature_ranking_validation")
    if ranking:
        evaluate("D_top12", ranking[:12], train, val)
    results["part2_runtime_seconds"] = round(time.time() - t0, 1)
    save()
    print("[part2 done]", flush=True)


if __name__ == "__main__":
    main()
