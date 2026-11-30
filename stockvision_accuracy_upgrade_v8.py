"""StockVision Accuracy Upgrade V8 — Clean, Leakage-Free Walk-Forward Evaluation.

Why previous versions (V1-V7) were stuck at 40-56%:
  1. Short horizons (h=1..15) on daily PSX OHLCV are dominated by random-walk noise.
  2. Long static training windows (2008-2022) + `class_weight='balanced'` forced a ~50%
     prior onto the 2023-2026 bull regime, hurting accuracy vs the majority baseline.
  3. Non-stationary level features (e.g. raw policy rate) caused tree splits to fail
     out-of-distribution.

What V8 does cleanly (zero leakage):
  1. Evaluates horizons h = 5, 10, 20, 40, 60 trading days.
  2. Uses stationary technicals + KSE-100 index momentum/regime + market breadth
     + relative strength (all strictly causal at day t close).
  3. Quarterly walk-forward retraining on a 2-year rolling window with exponential
     recency weighting (180-day half-life) so the model adapts to regime shifts.
  4. Blends regularized LightGBM + L2 LogisticRegression (low variance).
  5. Reports BOTH full-coverage and selective (top-50% / top-30% confidence)
     accuracy, balanced accuracy, and majority baseline honestly.
"""

import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

HORIZONS = (5, 10, 20, 40, 60)
AUDIT_START = pd.Timestamp("2023-03-21")
TRAIN_YEARS = 2
HALF_LIFE_DAYS = 180.0
LIMIT = np.log(1.30)

FEAT_COLS = [
    "r1", "r5", "r10", "r20", "r60",
    "vol5", "vol20", "vol60",
    "dist_ma20", "dist_ma50", "dist_ma200",
    "rsi_14", "vol_ma_ratio", "z20",
    "kse_r5", "kse_r20", "kse_r60", "kse_vol20", "kse_ma50_dist", "kse_ma200_dist",
    "mkt_r20", "mkt_r60", "breadth_20", "breadth_60", "rel_20",
]


def load_and_build_panel(root: Path) -> pd.DataFrame:
    p = pd.read_csv(root / "data/raw/psx_panel.csv", parse_dates=["date"])
    p = p.sort_values(["symbol", "date"]).reset_index(drop=True)
    for c in ["open", "high", "low", "close", "adj_close", "volume"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p[(p["close"] > 0) & (p["adj_close"] > 0)].copy()

    # KSE-100 index features (same-day close is known at day t close)
    kse_path = root / "data/fundamentals/kse100_index_history.csv"
    kse = pd.read_csv(kse_path, parse_dates=["date"]).sort_values("date")
    kse["kse_close"] = pd.to_numeric(kse["close"], errors="coerce")
    kse["kse_r1"] = np.log(kse["kse_close"].where(kse["kse_close"] > 0)).diff()
    kse["kse_r5"] = kse["kse_r1"].rolling(5).sum()
    kse["kse_r20"] = kse["kse_r1"].rolling(20).sum()
    kse["kse_r60"] = kse["kse_r1"].rolling(60).sum()
    kse["kse_vol20"] = kse["kse_r1"].rolling(20).std()
    kse["kse_ma50_dist"] = kse["kse_close"] / kse["kse_close"].rolling(50).mean() - 1
    kse["kse_ma200_dist"] = kse["kse_close"] / kse["kse_close"].rolling(200).mean() - 1
    p = p.merge(
        kse[["date", "kse_r5", "kse_r20", "kse_r60", "kse_vol20", "kse_ma50_dist", "kse_ma200_dist"]],
        on="date", how="left",
    )

    frames = []
    for sym, g in p.groupby("symbol"):
        d = g.sort_values("date").copy()
        px = d["adj_close"]
        lr = np.log(px / px.shift(1))
        d["jump"] = lr.abs().ge(LIMIT)
        d["r1"] = lr.where(~d["jump"])
        for w in (5, 10, 20, 60):
            d[f"r{w}"] = d["r1"].rolling(w).sum()
            d[f"vol{w}"] = d["r1"].rolling(w).std()
        d["dist_ma20"] = px / px.rolling(20).mean() - 1
        d["dist_ma50"] = px / px.rolling(50).mean() - 1
        d["dist_ma200"] = px / px.rolling(200).mean() - 1
        delta = px.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        d["rsi_14"] = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(50.0) / 100.0
        d["vol_ma_ratio"] = d["volume"] / d["volume"].rolling(20).mean().replace(0, np.nan) - 1
        d["z20"] = d["r20"] / d["vol20"].replace(0, np.nan)
        for h in HORIZONS:
            d[f"y_{h}"] = np.log(px.shift(-h) / px)
            d[f"end_{h}"] = d["date"].shift(-h)
        frames.append(d)

    df = pd.concat(frames, ignore_index=True)

    # Cross-sectional market features
    mkt = df.groupby("date").agg(
        mkt_r1=("r1", "mean"),
        breadth=("r1", lambda x: (x > 0).mean()),
    ).reset_index()
    mkt["mkt_r20"] = mkt["mkt_r1"].rolling(20).sum()
    mkt["mkt_r60"] = mkt["mkt_r1"].rolling(60).sum()
    mkt["breadth_20"] = mkt["breadth"].rolling(20).mean()
    mkt["breadth_60"] = mkt["breadth"].rolling(60).mean()
    df = df.merge(mkt, on="date", how="left")
    df["rel_20"] = df["r20"] - df["mkt_r20"]

    for c in FEAT_COLS:
        df[c] = df[c].replace([np.inf, -np.inf], np.nan)
    return df


def evaluate_horizon(df: pd.DataFrame, h: int, out_dir: Path) -> dict:
    sub = df.dropna(subset=[f"y_{h}", f"end_{h}", "dist_ma200"]).copy()
    sub["target"] = (sub[f"y_{h}"] > 0).astype(int)
    quarters = pd.date_range(AUDIT_START, sub["date"].max(), freq="QS")

    all_preds = []
    for q in quarters:
        qe = q + pd.DateOffset(months=3)
        tr = sub[(sub[f"end_{h}"] < q) & (sub["date"] >= q - pd.DateOffset(years=TRAIN_YEARS))].copy()
        ev = sub[(sub["date"] >= q) & (sub["date"] < qe)].copy()
        if len(tr) < 300 or len(ev) < 20 or tr["target"].nunique() < 2:
            continue

        days_ago = (q - tr["date"]).dt.days.to_numpy()
        w = np.exp(-days_ago / HALF_LIFE_DAYS)

        m_lgb = lgb.LGBMClassifier(
            n_estimators=100, num_leaves=10, max_depth=3, min_child_samples=80,
            learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0,
            random_state=42, n_jobs=-1, verbose=-1,
        )
        m_lgb.fit(tr[FEAT_COLS], tr["target"], sample_weight=w)

        m_lr = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.05, max_iter=500, random_state=42),
        )
        m_lr.fit(tr[FEAT_COLS], tr["target"], logisticregression__sample_weight=w)

        prob = 0.5 * m_lgb.predict_proba(ev[FEAT_COLS])[:, 1] + 0.5 * m_lr.predict_proba(ev[FEAT_COLS])[:, 1]
        ev_out = pd.DataFrame({
            "date": ev["date"].to_numpy(),
            "symbol": ev["symbol"].to_numpy(),
            "quarter": str(q.date()),
            "actual_up": ev["target"].to_numpy(),
            "prob_up": prob,
            "pred_up": (prob >= 0.5).astype(int),
        })
        all_preds.append(ev_out)

    pred_df = pd.concat(all_preds, ignore_index=True)
    pred_df.to_csv(out_dir / f"h{h:02d}_predictions.csv", index=False)

    y = pred_df["actual_up"].to_numpy()
    p = pred_df["pred_up"].to_numpy()
    prob = pred_df["prob_up"].to_numpy()
    conf = np.abs(prob - 0.5)

    m50 = conf >= np.quantile(conf, 0.50)
    m30 = conf >= np.quantile(conf, 0.70)

    def _safe_ba(yt, yp):
        return float(balanced_accuracy_score(yt, yp)) if len(np.unique(yt)) == 2 else np.nan

    res = {
        "horizon": h,
        "n": int(len(y)),
        "majority_baseline": round(float(max(y.mean(), 1 - y.mean())), 4),
        "full_accuracy": round(float(accuracy_score(y, p)), 4),
        "full_balanced_acc": round(_safe_ba(y, p), 4),
        "full_macro_f1": round(float(f1_score(y, p, average="macro", zero_division=0)), 4),
        "top50_accuracy": round(float(accuracy_score(y[m50], p[m50])), 4),
        "top50_balanced_acc": round(_safe_ba(y[m50], p[m50]), 4),
        "top30_accuracy": round(float(accuracy_score(y[m30], p[m30])), 4),
        "top30_balanced_acc": round(_safe_ba(y[m30], p[m30]), 4),
    }
    return res


def main():
    ap = argparse.ArgumentParser(description="StockVision V8 Clean Walk-Forward")
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))
    args = ap.parse_args()
    root = args.root.resolve()

    out_dir = root / "results" / "accuracy_upgrade_v8" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data & building causal features...", flush=True)
    df = load_and_build_panel(root)
    print(f"Panel ready: {len(df)} rows, {len(FEAT_COLS)} features.", flush=True)

    rows = []
    for h in args.horizons:
        if h not in HORIZONS:
            continue
        r = evaluate_horizon(df, h, out_dir)
        rows.append(r)
        print(
            f"  h={h:2d} | n={r['n']:5d} | maj={r['majority_baseline']:.3f} | "
            f"full acc={r['full_accuracy']:.3f} ba={r['full_balanced_acc']:.3f} | "
            f"top50% acc={r['top50_accuracy']:.3f} ba={r['top50_balanced_acc']:.3f} | "
            f"top30% acc={r['top30_accuracy']:.3f}",
            flush=True,
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    manifest = {
        "version": "v8_clean",
        "created": datetime.now().isoformat(),
        "audit_start": str(AUDIT_START.date()),
        "train_years": TRAIN_YEARS,
        "half_life_days": HALF_LIFE_DAYS,
        "features": FEAT_COLS,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[saved] {out_dir}", flush=True)


if __name__ == "__main__":
    main()
