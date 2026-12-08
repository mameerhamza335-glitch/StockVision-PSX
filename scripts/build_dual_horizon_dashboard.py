"""Build results/dual_horizon_dashboard.json for the StockVision Dual-Horizon Dashboard.

Combines:
  1. Already-trained short-term (h=1) risk & conformal interval results from
     results/experiment_results.json (no re-training needed).
  2. V8 walk-forward validation metrics across horizons (h=5, 10, 20, 40, 60)
     from results/accuracy_upgrade_v8/*/summary.csv & h40/h60_predictions.csv.
  3. Live latest forecasts for h=40 and h=60 using the V8 LightGBM + Logistic
     ensemble trained on the trailing 2-year window with 180-day half-life decay,
     complete with Evidence Gate confidence filtering (top-50% threshold).
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
import stockvision_accuracy_upgrade_v8 as v8  # noqa: E402


SECTORS = {
    "HBL": "Banking", "MCB": "Banking", "UBL": "Banking",
    "OGDC": "Oil & Gas Exploration", "PPL": "Oil & Gas Exploration", "MARI": "Oil & Gas Exploration",
    "PSO": "Oil Marketing", "FFC": "Fertilizer", "EFERT": "Fertilizer",
    "LUCK": "Cement", "SYS": "Technology", "SEARL": "Pharmaceutical",
}


def latest_v8_dir() -> Path:
    dirs = sorted((ROOT / "results" / "accuracy_upgrade_v8").glob("*"), reverse=True)
    for d in dirs:
        if (d / "summary.csv").is_file():
            return d
    raise FileNotFoundError("No V8 results folder found. Run stockvision_accuracy_upgrade_v8.py first.")


def fit_latest_horizon(df: pd.DataFrame, h: int, v8_dir: Path) -> tuple[dict[str, dict], dict, list[dict]]:
    """Train on the most recent 2-year window with matured targets and score latest row per symbol."""
    F = v8.FEAT_COLS
    # Historical walk-forward predictions for this horizon
    pred_df = pd.read_csv(v8_dir / f"h{h:02d}_predictions.csv")
    conf_hist = (pred_df["prob_up"] - 0.5).abs()
    conf_cutoff = float(conf_hist.quantile(0.50))

    per_symbol = []
    for sym, g in pred_df.groupby("symbol"):
        y = g["actual_up"].to_numpy()
        p = g["pred_up"].to_numpy()
        c = (g["prob_up"] - 0.5).abs().to_numpy()
        m = c >= conf_cutoff
        ba_all = float(balanced_accuracy_score(y, p)) if len(np.unique(y)) == 2 else 0.5
        ba_sel = float(balanced_accuracy_score(y[m], p[m])) if m.sum() > 0 and len(np.unique(y[m])) == 2 else None
        per_symbol.append({
            "symbol": sym,
            "sector": SECTORS.get(sym, ""),
            "n_all": int(len(y)),
            "acc_all": round(float(accuracy_score(y, p)), 4),
            "ba_all": round(ba_all, 4),
            "n_selective": int(m.sum()),
            "acc_selective": round(float(accuracy_score(y[m], p[m])), 4) if m.sum() > 0 else None,
            "ba_selective": round(ba_sel, 4) if ba_sel is not None else None,
            "majority": round(float(max(y.mean(), 1 - y.mean())), 4),
        })

    # Fit on latest 2-year matured window for live forecasts
    as_of_date = df["date"].max()
    matured = df.dropna(subset=[f"y_{h}", f"end_{h}", "dist_ma200"]).copy()
    matured = matured[matured[f"end_{h}"] <= as_of_date]
    tr = matured[matured["date"] >= as_of_date - pd.DateOffset(years=v8.TRAIN_YEARS)].copy()
    tr["target"] = (tr[f"y_{h}"] > 0).astype(int)

    days_ago = (as_of_date - tr["date"]).dt.days.to_numpy()
    w = np.exp(-days_ago / v8.HALF_LIFE_DAYS)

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

    # Empirical 90% return range from recent matured observations (last 250 sessions)
    recent_rets = tr.tail(12 * 250)[f"y_{h}"].dropna().to_numpy()
    q_lo, q_hi = np.quantile(recent_rets, [0.05, 0.95])

    live = {}
    for sym, g in df.groupby("symbol"):
        last = g.sort_values("date").iloc[-1]
        X_row = pd.DataFrame([last[F].to_numpy(dtype=float)], columns=F)
        prob_up = float(0.5 * m_lgb.predict_proba(X_row)[0, 1] + 0.5 * m_lr.predict_proba(X_row)[0, 1])
        conf = abs(prob_up - 0.5)
        direction = "UP" if prob_up >= 0.5 else "DOWN"
        certainty = max(prob_up, 1.0 - prob_up)
        gate_pass = conf >= conf_cutoff
        tier = "HIGH_CONFIDENCE" if gate_pass else ("CAUTIOUS" if conf >= 0.10 else "ABSTAIN")
        px = float(last["adj_close"])
        live[sym] = {
            "as_of": str(pd.Timestamp(last["date"]).date()),
            "last_close_pkr": round(px, 2),
            "prob_up": round(prob_up, 4),
            "certainty": round(certainty, 4),
            "confidence_margin": round(conf, 4),
            "direction": direction,
            "gate_status": "SIGNAL_ACTIVE" if gate_pass else ("CAUTIOUS_WATCH" if conf >= 0.10 else "LOW_CONFIDENCE_ABSTAIN"),
            "gate_tier": tier,
            "gate_passed": bool(gate_pass),
            "hist_range_90_return": [round(float(q_lo), 4), round(float(q_hi), 4)],
            "hist_range_90_pkr": [round(px * float(np.exp(q_lo)), 2), round(px * float(np.exp(q_hi)), 2)],
        }

    meta = {
        "horizon_days": h,
        "conf_cutoff_top50": round(conf_cutoff, 4),
        "train_rows": int(len(tr)),
        "train_window": f"{tr['date'].min().date()} to {tr['date'].max().date()}",
    }
    return live, meta, per_symbol


def main():
    v8_dir = latest_v8_dir()
    v8_summary = pd.read_csv(v8_dir / "summary.csv")
    exp_path = ROOT / "results" / "experiment_results.json"
    exp = json.loads(exp_path.read_text())

    print(f"Using V8 results from: {v8_dir}")
    print("Loading panel and fitting live h=40 and h=60 models...")
    df = v8.load_and_build_panel(ROOT)

    live_40, meta_40, sym_40 = fit_latest_horizon(df, 40, v8_dir)
    live_60, meta_60, sym_60 = fit_latest_horizon(df, 60, v8_dir)

    # Combine h=1 from existing experiment_results.json
    tm = exp["test_metrics"]
    h1_row = {
        "horizon": 1,
        "n": tm["n"],
        "majority_baseline": round(float(tm["majority_baseline_accuracy"]), 4),
        "full_accuracy": round(float(tm["direction_accuracy_classifier"]), 4),
        "full_balanced_acc": round(float(tm["balanced_accuracy_classifier"]), 4),
        "full_macro_f1": round(float(tm["macro_f1"]), 4),
        "top50_accuracy": None,
        "top50_balanced_acc": None,
        "top30_accuracy": None,
        "top30_balanced_acc": None,
        "note": "Existing 1-day risk baseline (Stacking + Isotonic)",
    }

    horizon_rows = [h1_row] + v8_summary.where(pd.notna(v8_summary), None).to_dict(orient="records")

    # Combine h=1 from existing experiment_results.json + latest h=1 from pending_predictions.csv if present
    pending_h1 = {}
    pending_path = ROOT / "results" / "pending_predictions.csv"
    if pending_path.exists():
        pend = pd.read_csv(pending_path)
        pend1 = pend[pend["horizon"] == 1].sort_values("predict_date")
        for sym, g in pend1.groupby("symbol"):
            pending_h1[sym] = g.iloc[-1].to_dict()

    h1_forecasts = {f["symbol"]: f for f in exp.get("forecasts", [])}
    h1_perf = {r["symbol"]: r for r in exp.get("per_symbol_test", [])}
    sym40_map = {r["symbol"]: r for r in sym_40}
    sym60_map = {r["symbol"]: r for r in sym_60}

    symbols_out = []
    for sym in sorted(SECTORS):
        f1 = h1_forecasts.get(sym, {})
        p1 = h1_perf.get(sym, {})
        ph1 = pending_h1.get(sym, {})
        l40 = live_40.get(sym, {})
        l60 = live_60.get(sym, {})
        px = l40.get("last_close_pkr") or f1.get("last_close_pkr")
        iv1 = f1.get("interval_90_return", [-0.024, 0.029])
        h1_prob = ph1.get("prob_up", f1.get("prob_up"))
        h1_dir = ph1.get("predicted_dir", f1.get("direction"))
        symbols_out.append({
            "symbol": sym,
            "sector": SECTORS[sym],
            "as_of": l40.get("as_of") or f1.get("as_of"),
            "last_close_pkr": px,
            "h40": {**l40, "test_perf": sym40_map.get(sym, {})},
            "h60": {**l60, "test_perf": sym60_map.get(sym, {})},
            "h1_risk": {
                "predicted_return": f1.get("predicted_return"),
                "predicted_price_pkr": f1.get("predicted_price_pkr"),
                "direction": h1_dir,
                "prob_up": h1_prob,
                "interval_90_return": iv1,
                "interval_90_pkr": [
                    round(px * float(np.exp(iv1[0])), 2) if px else None,
                    round(px * float(np.exp(iv1[1])), 2) if px else None,
                ],
                "gate_status": f1.get("status"),
                "test_mae_return": round(float(p1["mae_return"]), 5) if "mae_return" in p1 else None,
            },
        })

    payload = {
        "generated_at": datetime.now().isoformat(),
        "project": {
            "name": "StockVision PSX",
            "subtitle": "Dual-Horizon Direction & Uncertainty-Gated Decision Support for Pakistan Stock Exchange",
            "universe": sorted(SECTORS),
            "universe_count": len(SECTORS),
            "data_range": f"{df['date'].min().date()} to {df['date'].max().date()}",
            "total_rows": int(len(df)),
            "test_period": "2023-03-21 to 2026-11-20",
            "problem_statement": (
                "Retail investors and analysts in emerging markets like the Pakistan Stock Exchange (PSX) "
                "face high volatility, regime shifts, and noisy daily price movements, while existing ML "
                "forecasting tools often rely on overfitted backtests, report point predictions without "
                "uncertainty bounds, and suffer from data leakage. This project builds a strictly causal, "
                "leakage-free, walk-forward forecasting and decision-support system for PSX equities that "
                "combines technical, index (KSE-100), and market-breadth signals with probability calibration "
                "and an Evidence Gate to suppress low-confidence forecasts."
            ),
        },
        "horizon_comparison": horizon_rows,
        "short_term_risk": {
            "winner_model": exp.get("winner_model"),
            "n_test": tm["n"],
            "mae_return": round(float(tm["mae_return"]), 5),
            "mae_price_pkr": round(float(tm["mae_price_pkr"]), 2),
            "direction_accuracy_classifier": round(float(tm["direction_accuracy_classifier"]), 4),
            "balanced_accuracy_classifier": round(float(tm["balanced_accuracy_classifier"]), 4),
            "interval_coverage_90": round(float(tm["interval_coverage"]), 4),
            "mean_interval_width": round(float(tm["mean_interval_width"]), 4),
        },
        "models_meta": {"h40": meta_40, "h60": meta_60},
        "symbols": symbols_out,
        "per_symbol_h40": sym_40,
        "per_symbol_h60": sym_60,
    }

    out_path = ROOT / "results" / "dual_horizon_dashboard.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[saved] {out_path}")

    # Quick summary print
    active_40 = sum(1 for s in symbols_out if s["h40"]["gate_passed"])
    active_60 = sum(1 for s in symbols_out if s["h60"]["gate_passed"])
    print(f"Live signals: h=40 active={active_40}/12, h=60 active={active_60}/12")


if __name__ == "__main__":
    main()
