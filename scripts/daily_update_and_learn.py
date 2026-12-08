"""Daily Market-Close Auto-Update & Sequential Self-Learning Loop.

No API keys required — uses Yahoo Finance (SYMBOL.KA) via yfinance.

For every new trading day `d` after the latest date in data/raw/psx_panel.csv,
this script processes ONE DAY AT A TIME in strict chronological order:
  1. Fetch & append day `d` OHLCV bars (validated, no duplicates).
  2. Grade any pending predictions (h=1, h=40, h=60) whose outcome matured on `d`
     and log hits/misses into results/daily_learning_log.csv.
  3. Learn from mistakes: boost sample weights (1.5x) on recent misclassified
     symbol-regimes, re-fit the models on matured data up to `d`.
  4. Generate fresh predictions as of day `d` and queue them in
     results/pending_predictions.csv for future grading.
  5. Rebuild results/dual_horizon_dashboard.json so the UI reflects the latest
     close and learning progress immediately.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stockvision_accuracy_upgrade_v8 as v8  # noqa: E402
import build_dual_horizon_dashboard as dash_builder  # noqa: E402

SYMBOLS = (
    "HBL", "MCB", "UBL", "OGDC", "PPL", "MARI",
    "PSO", "FFC", "EFERT", "LUCK", "SYS", "SEARL",
)
RAW_PANEL = ROOT / "data" / "raw" / "psx_panel.csv"
KSE100_PANEL = ROOT / "data" / "raw" / "kse100_panel.csv"
PENDING_PATH = ROOT / "results" / "pending_predictions.csv"
LOG_PATH = ROOT / "results" / "daily_learning_log.csv"
LEARNING_SUMMARY_PATH = ROOT / "results" / "daily_learning_summary.json"


def fetch_new_bars(since_date: pd.Timestamp) -> pd.DataFrame:
    """Fetch OHLCV bars strictly after `since_date` for all 12 PSX symbols."""
    start_str = (since_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    end_str = (pd.Timestamp.today() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    frames = []
    for sym in SYMBOLS:
        try:
            hist = yf.Ticker(f"{sym}.KA").history(start=start_str, end=end_str, auto_adjust=False)
            if hist is None or hist.empty:
                continue
            hist = hist.reset_index().rename(columns={
                "Date": "date", "Open": "open", "High": "high", "Low": "low",
                "Close": "close", "Adj Close": "adj_close", "Volume": "volume",
            })
            hist["date"] = pd.to_datetime(hist["date"]).dt.tz_localize(None).dt.normalize()
            hist["symbol"] = sym
            hist = hist[hist["date"] > since_date]
            # Validate OHLCV
            ok = (
                (hist["close"] > 0) & (hist["open"] > 0) & (hist["adj_close"] > 0)
                & (hist["volume"] >= 0)
                & (hist["high"] >= hist[["open", "close"]].max(axis=1) - 1e-6)
                & (hist["low"] <= hist[["open", "close"]].min(axis=1) + 1e-6)
            )
            hist = hist.loc[ok, ["date", "open", "high", "low", "close", "adj_close", "volume", "symbol"]]
            if not hist.empty:
                frames.append(hist)
        except Exception as e:
            print(f"  [WARN] fetch failed for {sym}: {e}")
    if not frames:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "adj_close", "volume", "symbol"])
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["date", "symbol"]).reset_index(drop=True)


def load_or_empty(path: Path, cols: list[str]) -> pd.DataFrame:
    if path.exists() and path.stat().st_size > 0:
        try:
            df = pd.read_csv(path)
            for c in cols:
                if c not in df.columns:
                    df[c] = np.nan
            return df
        except pd.errors.EmptyDataError:
            pass
    return pd.DataFrame(columns=cols)


def fit_and_predict_day(
    df: pd.DataFrame,
    as_of_date: pd.Timestamp,
    horizons: tuple[int, ...],
    error_symbols: set[str],
) -> list[dict]:
    """Fit on matured data up to `as_of_date` (boosting recent misclassified symbols)
    and return predictions as of `as_of_date`."""
    F = v8.FEAT_COLS
    preds = []
    sub_all = df[df["date"] <= as_of_date].copy()

    for h in horizons:
        # Build target column dynamically if h=1 (v8 only builds 5,10,20,40,60)
        y_col = f"y_{h}"
        end_col = f"end_{h}"
        if y_col not in sub_all.columns:
            parts = []
            for _, g in sub_all.groupby("symbol", sort=False):
                g = g.sort_values("date").copy()
                g[y_col] = np.log(g["adj_close"].shift(-h) / g["adj_close"])
                g[end_col] = g["date"].shift(-h)
                parts.append(g)
            sub_h = pd.concat(parts, ignore_index=True)
        else:
            sub_h = sub_all

        matured = sub_h.dropna(subset=[y_col, end_col, "dist_ma200"]).copy()
        matured = matured[matured[end_col] <= as_of_date]
        tr = matured[matured["date"] >= as_of_date - pd.DateOffset(years=v8.TRAIN_YEARS)].copy()
        if len(tr) < 200:
            continue
        tr["target"] = (tr[y_col] > 0).astype(int)
        if tr["target"].nunique() < 2:
            continue

        days_ago = (as_of_date - tr["date"]).dt.days.to_numpy()
        w = np.exp(-days_ago / v8.HALF_LIFE_DAYS)
        # Error-correction boost: 1.5x weight on recent 90 days for symbols with recent misses
        if error_symbols:
            recent_err = tr["symbol"].isin(error_symbols) & (days_ago <= 90)
            w = np.where(recent_err, w * 1.5, w)

        m_lgb = lgb.LGBMClassifier(
            n_estimators=100, num_leaves=10, max_depth=3, min_child_samples=80,
            learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0,
            random_state=42, n_jobs=-1, verbose=-1,
        )
        m_lgb.fit(tr[F], tr["target"], sample_weight=w)

        m_lr = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.05, max_iter=500, random_state=42),
        )
        m_lr.fit(tr[F], tr["target"], logisticregression__sample_weight=w)

        day_rows = sub_all[sub_all["date"] == as_of_date]
        for _, row in day_rows.iterrows():
            X_row = pd.DataFrame([row[F].to_numpy(dtype=float)], columns=F)
            prob_up = float(0.5 * m_lgb.predict_proba(X_row)[0, 1] + 0.5 * m_lr.predict_proba(X_row)[0, 1])
            preds.append({
                "predict_date": str(as_of_date.date()),
                "horizon": int(h),
                "symbol": row["symbol"],
                "base_close": round(float(row["adj_close"]), 4),
                "prob_up": round(prob_up, 4),
                "predicted_dir": "UP" if prob_up >= 0.5 else "DOWN",
                "margin": round(abs(prob_up - 0.5), 4),
            })
    return preds


def grade_pending(pending: pd.DataFrame, panel: pd.DataFrame, current_date: pd.Timestamp) -> tuple[pd.DataFrame, list[dict]]:
    """Grade any pending predictions whose horizon has matured by `current_date`."""
    if pending.empty:
        return pending, []

    # Build lookup of (symbol) -> sorted dates & adj_close
    sym_series = {}
    for sym, g in panel[panel["date"] <= current_date].groupby("symbol"):
        g = g.sort_values("date").reset_index(drop=True)
        sym_series[sym] = g

    still_pending = []
    graded = []
    for _, row in pending.iterrows():
        sym = row["symbol"]
        h = int(row["horizon"])
        p_date = pd.Timestamp(row["predict_date"])
        g = sym_series.get(sym)
        if g is None:
            still_pending.append(row.to_dict())
            continue
        pos = g.index[g["date"] == p_date]
        if len(pos) == 0:
            still_pending.append(row.to_dict())
            continue
        target_idx = int(pos[0]) + h
        if target_idx >= len(g):
            still_pending.append(row.to_dict())
            continue

        actual_close = float(g.loc[target_idx, "adj_close"])
        target_date = str(pd.Timestamp(g.loc[target_idx, "date"]).date())
        base_close = float(row["base_close"])
        actual_ret = float(np.log(actual_close / base_close)) if base_close > 0 else 0.0
        actual_dir = "UP" if actual_ret > 0 else "DOWN"
        correct = bool(row["predicted_dir"] == actual_dir)
        graded.append({
            "predict_date": row["predict_date"],
            "target_date": target_date,
            "horizon": h,
            "symbol": sym,
            "base_close": base_close,
            "actual_close": round(actual_close, 4),
            "actual_return": round(actual_ret, 5),
            "prob_up": row["prob_up"],
            "predicted_dir": row["predicted_dir"],
            "actual_dir": actual_dir,
            "correct": correct,
        })

    return pd.DataFrame(still_pending, columns=pending.columns), graded


def sync_kse100_panel(dry_run: bool = False) -> pd.Timestamp | None:
    """Batch-fetch any new trading bars for all 94 KSE-100 symbols into data/raw/kse100_panel.csv."""
    if not KSE100_PANEL.exists():
        return None
    kpanel = pd.read_csv(KSE100_PANEL, parse_dates=["date"])
    counts = kpanel.groupby("date")["symbol"].nunique()
    full_dates = counts[counts >= 20].index
    last_full_dt = pd.Timestamp(full_dates.max()) if len(full_dates) else kpanel["date"].max()
    syms = sorted(kpanel["symbol"].dropna().unique().tolist())
    start_str = (last_full_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    end_str = (pd.Timestamp.today() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    if start_str >= end_str:
        return last_dt
    try:
        raw = yf.download([f"{s}.KA" for s in syms], start=start_str, end=end_str, auto_adjust=False, group_by="ticker", progress=False, threads=True)
    except Exception as e:
        print(f"  [WARN] KSE-100 batch sync failed: {e}")
        return last_dt
    if raw is None or raw.empty:
        return last_dt
    frames = []
    for s in syms:
        tkr = f"{s}.KA"
        if isinstance(raw.columns, pd.MultiIndex):
            if tkr not in raw.columns.get_level_values(0):
                continue
            df_s = raw[tkr].copy()
        else:
            df_s = raw.copy()
        df_s = df_s.dropna(subset=["Close"]).reset_index().rename(columns={
            "Date": "date", "Open": "open", "High": "high", "Low": "low",
            "Close": "close", "Adj Close": "adj_close", "Volume": "volume",
        })
        if df_s.empty:
            continue
        df_s["date"] = pd.to_datetime(df_s["date"]).dt.tz_localize(None).dt.normalize()
        df_s["symbol"] = s
        if "adj_close" not in df_s.columns:
            df_s["adj_close"] = df_s["close"]
        df_s = df_s[df_s["date"] > last_full_dt]
        ok = (df_s["close"] > 0) & (df_s["open"] > 0) & (df_s["adj_close"] > 0) & (df_s["volume"] >= 0)
        df_s = df_s.loc[ok, ["date", "open", "high", "low", "close", "adj_close", "volume", "symbol"]]
        if not df_s.empty:
            frames.append(df_s)
    if frames and not dry_run:
        add_df = pd.concat(frames, ignore_index=True)
        kpanel = pd.concat([kpanel, add_df], ignore_index=True)
        kpanel = kpanel.drop_duplicates(subset=["symbol", "date"], keep="last").sort_values(["symbol", "date"]).reset_index(drop=True)
        kpanel["date"] = kpanel["date"].dt.strftime("%Y-%m-%d")
        kpanel.to_csv(KSE100_PANEL, index=False)
        print(f"  [KSE-100 Sync] Added {len(add_df)} new bars -> latest {kpanel['date'].max()}")
        return pd.Timestamp(kpanel["date"].max())
    return last_full_dt


def run_sequential_update(dry_run: bool = False) -> None:
    if not dry_run:
        try:
            import log_daily_news
            log_daily_news.main()
        except Exception as e:
            print(f"  [WARN] Live news sync skipped: {e}")
    sync_kse100_panel(dry_run=dry_run)
    panel = pd.read_csv(RAW_PANEL, parse_dates=["date"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    last_date = panel["date"].max()
    print(f"[1/4] Current psx_panel.csv latest date: {last_date.date()}")

    new_bars = fetch_new_bars(last_date)
    if new_bars.empty:
        print("  No new trading bars available yet from Yahoo Finance.")
        new_dates = []
    else:
        new_dates = sorted(new_bars["date"].unique())
        print(f"  Fetched {len(new_bars)} new rows across {len(new_dates)} session(s): {[str(pd.Timestamp(d).date()) for d in new_dates]}")

    pending_cols = ["predict_date", "horizon", "symbol", "base_close", "prob_up", "predicted_dir", "margin"]
    log_cols = ["predict_date", "target_date", "horizon", "symbol", "base_close", "actual_close",
                "actual_return", "prob_up", "predicted_dir", "actual_dir", "correct"]

    pending = load_or_empty(PENDING_PATH, pending_cols)
    learn_log = load_or_empty(LOG_PATH, log_cols)

    # Seed initial pending predictions from `last_date` if pending is empty so day 1 of replay can be graded!
    if pending.empty and new_dates:
        print(f"  Seeding baseline predictions as of {last_date.date()} before sequential replay...")
        feat_df = v8.load_and_build_panel(ROOT)
        seed_preds = fit_and_predict_day(feat_df, last_date, (1, 40, 60), set())
        pending = pd.DataFrame(seed_preds, columns=pending_cols)

    total_graded_now = 0
    for d_raw in new_dates:
        d = pd.Timestamp(d_raw)
        day_slice = new_bars[new_bars["date"] == d].copy()
        print(f"\n--- Sequential Step: {d.date()} ({len(day_slice)} symbols) ---")

        # 1. Append day `d` to panel (in-memory, and persisted unless dry_run)
        day_slice["date"] = pd.to_datetime(day_slice["date"])
        panel = pd.concat([panel, day_slice], ignore_index=True)
        panel = panel.drop_duplicates(subset=["symbol", "date"], keep="last").sort_values(["symbol", "date"]).reset_index(drop=True)
        if not dry_run:
            panel_out = panel.copy()
            panel_out["date"] = panel_out["date"].dt.strftime("%Y-%m-%d")
            panel_out.to_csv(RAW_PANEL, index=False)

        # 2. Grade pending predictions that matured on `d`
        pending, newly_graded = grade_pending(pending, panel, d)
        error_syms = set()
        if newly_graded:
            total_graded_now += len(newly_graded)
            g_df = pd.DataFrame(newly_graded)
            hits = int(g_df["correct"].sum())
            print(f"  [Graded] {hits}/{len(g_df)} correct ({hits/len(g_df)*100:.1f}%) on {d.date()}")
            error_syms = set(g_df.loc[~g_df["correct"], "symbol"].unique())
            if error_syms:
                print(f"  [Learn] Boosting recent error-correction weights for: {sorted(error_syms)}")
            learn_log = pd.concat([learn_log, g_df], ignore_index=True)
            learn_log = learn_log.drop_duplicates(subset=["predict_date", "horizon", "symbol"], keep="last")

        # 3. Rebuild features up to `d` and re-train + predict next session/horizons
        feat_df = v8.load_and_build_panel(ROOT)
        new_preds = fit_and_predict_day(feat_df, d, (1, 40, 60), error_syms)
        if new_preds:
            pending = pd.concat([pending, pd.DataFrame(new_preds)], ignore_index=True)
            pending = pending.drop_duplicates(subset=["predict_date", "horizon", "symbol"], keep="last")
            print(f"  [Predict] Queued {len(new_preds)} fresh predictions (h=1, 40, 60) as of {d.date()}")

    if not dry_run:
        PENDING_PATH.parent.mkdir(parents=True, exist_ok=True)
        pending.to_csv(PENDING_PATH, index=False)
        learn_log.to_csv(LOG_PATH, index=False)

        # Save learning summary
        summary = {
            "updated_at": datetime.now().isoformat(),
            "latest_market_date": str(panel["date"].max().date()),
            "new_sessions_processed": len(new_dates),
            "total_graded_predictions": int(len(learn_log)),
            "overall_hit_rate": round(float(learn_log["correct"].mean()), 4) if len(learn_log) else None,
            "by_horizon": {
                str(int(h)): {
                    "n": int(len(g)),
                    "correct": int(g["correct"].sum()),
                    "accuracy": round(float(g["correct"].mean()), 4),
                }
                for h, g in learn_log.groupby("horizon")
            } if len(learn_log) else {},
            "pending_predictions_count": int(len(pending)),
        }
        LEARNING_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n[3/4] Saved learning log ({len(learn_log)} graded) -> {LOG_PATH}")

        # 4. Rebuild dashboard JSON
        print("[4/4] Rebuilding dual_horizon_dashboard.json...")
        dash_builder.main()


def main():
    ap = argparse.ArgumentParser(description="Daily PSX market close update & sequential self-learning")
    ap.add_argument("--dry-run", action="store_true", help="Do not modify files on disk")
    args = ap.parse_args()
    run_sequential_update(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
