"""Benchmark KSE-30 vs KSE-50 vs KSE-100 stocks separately + KSE-100 Index forecasting.

Strictly causal, leakage-free quarterly walk-forward evaluation (2023-03-21 to 2026-12-01):
  - Ranks symbols into KSE-30 (top 30), KSE-50 (top 50), and KSE-100 (all 94) using
    pre-audit (< 2023-03-21) median daily PKR turnover (zero future leakage).
  - Evaluates horizons h = 5, 10, 20, 40, 60 with 2-year rolling window & 180-day decay.
  - Also evaluates KSE-100 Index direction & return forecasting separately.
  - Saves full comparison to results/v2_universe_benchmark.json.
"""
from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
AUDIT_START = pd.Timestamp("2023-03-21")
HORIZONS = (5, 10, 20, 40, 60)
TRAIN_YEARS = 2
HALF_LIFE = 180.0
LIMIT = np.log(1.30)

FEAT_COLS = [
    "r1", "r5", "r10", "r20", "r60",
    "vol5", "vol20", "vol60",
    "dist_ma20", "dist_ma50", "dist_ma200",
    "rsi_14", "vol_ma_ratio", "z20",
    "mkt_r5", "mkt_r20", "mkt_r60", "mkt_vol20",
    "breadth_5", "breadth_20", "breadth_60",
    "rel_20",
]


def build_panel_features(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.sort_values(["symbol", "date"]).reset_index(drop=True)
    for c in ["open", "high", "low", "close", "adj_close", "volume"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw[(raw["close"] > 0) & (raw["adj_close"] > 0)].copy()

    frames = []
    for sym, g in raw.groupby("symbol"):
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

    # Cross-sectional market features (computed within this universe)
    mkt = df.groupby("date").agg(
        mkt_r1=("r1", "mean"),
        breadth=("r1", lambda x: (x > 0).mean()),
    ).reset_index()
    mkt["mkt_r5"] = mkt["mkt_r1"].rolling(5).sum()
    mkt["mkt_r20"] = mkt["mkt_r1"].rolling(20).sum()
    mkt["mkt_r60"] = mkt["mkt_r1"].rolling(60).sum()
    mkt["mkt_vol20"] = mkt["mkt_r1"].rolling(20).std()
    mkt["breadth_5"] = mkt["breadth"].rolling(5).mean()
    mkt["breadth_20"] = mkt["breadth"].rolling(20).mean()
    mkt["breadth_60"] = mkt["breadth"].rolling(60).mean()
    df = df.merge(mkt, on="date", how="left")
    df["rel_20"] = df["r20"] - df["mkt_r20"]

    for c in FEAT_COLS:
        df[c] = df[c].replace([np.inf, -np.inf], np.nan)
    return df


def eval_universe(name: str, raw_sub: pd.DataFrame) -> list[dict]:
    df = build_panel_features(raw_sub)
    results = []
    for h in HORIZONS:
        sub = df.dropna(subset=[f"y_{h}", f"end_{h}", "dist_ma200"]).copy()
        sub["target"] = (sub[f"y_{h}"] > 0).astype(int)
        quarters = pd.date_range(AUDIT_START, sub["date"].max(), freq="QS")

        yt, pt = [], []
        for q in quarters:
            qe = q + pd.DateOffset(months=3)
            tr = sub[(sub[f"end_{h}"] < q) & (sub["date"] >= q - pd.DateOffset(years=TRAIN_YEARS))].copy()
            ev = sub[(sub["date"] >= q) & (sub["date"] < qe)].copy()
            if len(tr) < 300 or len(ev) < 20 or tr["target"].nunique() < 2:
                continue
            days_ago = (q - tr["date"]).dt.days.to_numpy()
            w = np.exp(-days_ago / HALF_LIFE)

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
            yt.append(ev["target"].to_numpy())
            pt.append(prob)

        y = np.concatenate(yt)
        p = np.concatenate(pt)
        pred = (p >= 0.5).astype(int)
        conf = np.abs(p - 0.5)
        m50 = conf >= np.quantile(conf, 0.50)

        ba_all = float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) == 2 else 0.5
        ba_50 = float(balanced_accuracy_score(y[m50], pred[m50])) if len(np.unique(y[m50])) == 2 else 0.5
        row = {
            "universe": name,
            "horizon": h,
            "n_symbols": int(raw_sub["symbol"].nunique()),
            "n_test": int(len(y)),
            "majority": round(float(max(y.mean(), 1 - y.mean())), 4),
            "full_acc": round(float(accuracy_score(y, pred)), 4),
            "full_ba": round(ba_all, 4),
            "sel50_acc": round(float(accuracy_score(y[m50], pred[m50])), 4),
            "sel50_ba": round(ba_50, 4),
        }
        results.append(row)
        print(
            f"  [{name:8s}] h={h:2d} | syms={row['n_symbols']:2d} | maj={row['majority']:.3f} | "
            f"full={row['full_acc']:.3f} (ba={row['full_ba']:.3f}) | "
            f"sel50={row['sel50_acc']:.3f} (ba={row['sel50_ba']:.3f})",
            flush=True,
        )
    return results


def eval_kse100_index() -> list[dict]:
    """Evaluate KSE-100 Index direction & level return forecasting."""
    p1 = ROOT / "data" / "news" / "psxpert" / "kse100_index_history_2002_2026.csv"
    p2 = ROOT / "data" / "fundamentals" / "kse100_index_history.csv"
    path = p1 if p1.exists() else p2
    k = pd.read_csv(path, parse_dates=["date"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)
    k["close"] = pd.to_numeric(k["close"], errors="coerce")
    k = k[k["close"] > 0].copy()
    px = k["close"]
    k["r1"] = np.log(px / px.shift(1))
    for w in (5, 10, 20, 60):
        k[f"r{w}"] = k["r1"].rolling(w).sum()
        k[f"vol{w}"] = k["r1"].rolling(w).std()
    k["dist_ma20"] = px / px.rolling(20).mean() - 1
    k["dist_ma50"] = px / px.rolling(50).mean() - 1
    k["dist_ma200"] = px / px.rolling(200).mean() - 1
    delta = px.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    k["rsi_14"] = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(50.0) / 100.0
    k["z20"] = k["r20"] / k["vol20"].replace(0, np.nan)
    idx_feats = ["r1", "r5", "r10", "r20", "r60", "vol5", "vol20", "vol60", "dist_ma20", "dist_ma50", "dist_ma200", "rsi_14", "z20"]

    out = []
    for h in HORIZONS:
        d = k.copy()
        d["y_ret"] = np.log(px.shift(-h) / px)
        d["end_d"] = d["date"].shift(-h)
        d = d.dropna(subset=["y_ret", "end_d", "dist_ma200"]).copy()
        d["target"] = (d["y_ret"] > 0).astype(int)
        quarters = pd.date_range(AUDIT_START, d["date"].max(), freq="QS")

        yt, pt, yr_true, yr_pred = [], [], [], []
        for q in quarters:
            qe = q + pd.DateOffset(months=3)
            tr = d[(d["end_d"] < q) & (d["date"] >= q - pd.DateOffset(years=4))].copy()
            ev = d[(d["date"] >= q) & (d["date"] < qe)].copy()
            if len(tr) < 200 or len(ev) < 5 or tr["target"].nunique() < 2:
                continue
            w = np.exp(-(q - tr["date"]).dt.days.to_numpy() / 240.0)
            clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.05, max_iter=500))
            clf.fit(tr[idx_feats], tr["target"], logisticregression__sample_weight=w)
            reg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=100.0))
            reg.fit(tr[idx_feats], tr["y_ret"], ridge__sample_weight=w)

            yt.append(ev["target"].to_numpy())
            pt.append(clf.predict_proba(ev[idx_feats])[:, 1])
            yr_true.append(ev["y_ret"].to_numpy())
            yr_pred.append(reg.predict(ev[idx_feats]))

        if not yt:
            continue
        y = np.concatenate(yt)
        p = np.concatenate(pt)
        pred = (p >= 0.5).astype(int)
        rt = np.concatenate(yr_true)
        rp = np.concatenate(yr_pred)
        mae_pct = float(np.mean(np.abs(np.expm1(rt) - np.expm1(rp))) * 100)
        pers_pct = float(np.mean(np.abs(np.expm1(rt))) * 100)
        ba = float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) == 2 else 0.5
        row = {
            "horizon": h,
            "n_test": int(len(y)),
            "majority": round(float(max(y.mean(), 1 - y.mean())), 4),
            "dir_acc": round(float(accuracy_score(y, pred)), 4),
            "bal_acc": round(ba, 4),
            "mae_pct": round(mae_pct, 2),
            "pers_mae_pct": round(pers_pct, 2),
        }
        out.append(row)
        print(
            f"  [KSE100-IDX] h={h:2d} | n={row['n_test']:3d} | maj={row['majority']:.3f} | "
            f"dir_acc={row['dir_acc']:.3f} (ba={row['bal_acc']:.3f}) | MAE={row['mae_pct']:.2f}% (pers={row['pers_mae_pct']:.2f}%)",
            flush=True,
        )
    return out


def main():
    panel = pd.read_csv(ROOT / "data/raw/kse100_panel.csv", parse_dates=["date"])
    # Rank by pre-audit median daily PKR turnover (strictly causal!)
    pre = panel[panel["date"] < AUDIT_START].copy()
    pre["turnover"] = pd.to_numeric(pre["volume"], errors="coerce") * pd.to_numeric(pre["close"], errors="coerce")
    ranked = pre.groupby("symbol")["turnover"].median().sort_values(ascending=False).index.tolist()

    kse30_syms = ranked[:30]
    kse50_syms = ranked[:50]
    kse100_syms = ranked  # all 94

    print("Evaluating KSE-30, KSE-50, KSE-100 separately (2023-03-21 to 2026-12-01)...", flush=True)
    res_30 = eval_universe("KSE-30", panel[panel["symbol"].isin(kse30_syms)])
    res_50 = eval_universe("KSE-50", panel[panel["symbol"].isin(kse50_syms)])
    res_100 = eval_universe("KSE-100", panel[panel["symbol"].isin(kse100_syms)])

    print("\nEvaluating KSE-100 Index Forecasting...", flush=True)
    res_idx = eval_kse100_index()

    all_stock_res = res_30 + res_50 + res_100
    # Pick best universe at h=40 & h=60 combined by sel50_acc & sel50_ba
    scores = {}
    for u in ("KSE-30", "KSE-50", "KSE-100"):
        u_rows = [r for r in all_stock_res if r["universe"] == u and r["horizon"] in (40, 60)]
        scores[u] = {
            "mean_sel50_acc": round(float(np.mean([r["sel50_acc"] for r in u_rows])), 4),
            "mean_sel50_ba": round(float(np.mean([r["sel50_ba"] for r in u_rows])), 4),
            "mean_full_acc": round(float(np.mean([r["full_acc"] for r in u_rows])), 4),
        }
    winner_universe = max(scores, key=lambda u: (scores[u]["mean_sel50_acc"], scores[u]["mean_sel50_ba"]))

    out = {
        "winner_universe": winner_universe,
        "universe_scores_40_60": scores,
        "symbols_by_universe": {
            "KSE-30": kse30_syms,
            "KSE-50": kse50_syms,
            "KSE-100": kse100_syms,
        },
        "stock_results": all_stock_res,
        "kse100_index_results": res_idx,
    }
    out_path = ROOT / "results" / "v2_universe_benchmark.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWINNER UNIVERSE: {winner_universe} -> {scores[winner_universe]}")
    print(f"[saved] {out_path}")

    # Save fitted winner models (40d/60d LGBM+LR + KSE-100/50/30 Index LogReg+Ridge)
    save_winner_models(panel, out)


def save_winner_models(panel: pd.DataFrame, out: dict) -> None:
    """Save final fitted 40d/60d stock models and KSE-100/50/30 index models with benchmark metadata."""
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    df = build_panel_features(panel)
    as_of = df["date"].max()
    stock_models = {}
    for h in (40, 60):
        matured = df.dropna(subset=[f"y_{h}", f"end_{h}", "dist_ma200"]).copy()
        matured = matured[matured[f"end_{h}"] <= as_of]
        tr = matured[matured["date"] >= as_of - pd.DateOffset(years=TRAIN_YEARS)].copy()
        tr["target"] = (tr[f"y_{h}"] > 0).astype(int)
        w = np.exp(-(as_of - tr["date"]).dt.days.to_numpy() / HALF_LIFE)
        m_lgb = lgb.LGBMClassifier(
            n_estimators=100, num_leaves=10, max_depth=3, min_child_samples=80,
            learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0,
            random_state=42, n_jobs=-1, verbose=-1,
        )
        m_lgb.fit(tr[FEAT_COLS], tr["target"], sample_weight=w)
        m_lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.05, max_iter=500, random_state=42))
        m_lr.fit(tr[FEAT_COLS], tr["target"], logisticregression__sample_weight=w)
        q_lo, q_hi = np.quantile(tr.tail(3000)[f"y_{h}"].dropna().to_numpy(), [0.05, 0.95])
        stock_models[h] = {"lgb": m_lgb, "lr": m_lr, "q_lo": float(q_lo), "q_hi": float(q_hi)}

    idx_feats = ["r1", "r5", "r10", "r20", "r60", "vol5", "vol20", "vol60", "dist_ma20", "dist_ma50", "dist_ma200", "rsi_14", "z20"]

    def _fit_idx_series(k_df: pd.DataFrame) -> dict:
        px = k_df["close"]
        k_df["r1"] = np.log(px / px.shift(1))
        for w in (5, 10, 20, 60):
            k_df[f"r{w}"] = k_df["r1"].rolling(w).sum()
            k_df[f"vol{w}"] = k_df["r1"].rolling(w).std()
        k_df["dist_ma20"] = px / px.rolling(20).mean() - 1
        k_df["dist_ma50"] = px / px.rolling(50).mean() - 1
        k_df["dist_ma200"] = px / px.rolling(200).mean() - 1
        delta = px.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        k_df["rsi_14"] = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(50.0) / 100.0
        k_df["z20"] = k_df["r20"] / k_df["vol20"].replace(0, np.nan)
        res = {"horizons": {}}
        for h in (20, 60):
            d = k_df.copy()
            d["y_ret"] = np.log(px.shift(-h) / px)
            d = d.dropna(subset=["y_ret", "dist_ma200"]).copy()
            d["target"] = (d["y_ret"] > 0).astype(int)
            tr = d[d["date"] >= d["date"].max() - pd.DateOffset(years=4)].copy()
            w = np.exp(-(tr["date"].max() - tr["date"]).dt.days.to_numpy() / 240.0)
            clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.05, max_iter=500))
            clf.fit(tr[idx_feats], tr["target"], logisticregression__sample_weight=w)
            reg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=100.0))
            reg.fit(tr[idx_feats], tr["y_ret"], ridge__sample_weight=w)
            resids = tr["y_ret"].to_numpy() - reg.predict(tr[idx_feats])
            lo, hi = np.quantile(resids[-250:], [0.05, 0.95])
            res["horizons"][h] = {"clf": clf, "reg": reg, "lo": float(lo), "hi": float(hi)}
        return res

    p1 = ROOT / "data" / "news" / "psxpert" / "kse100_index_history_2002_2026.csv"
    p2 = ROOT / "data" / "fundamentals" / "kse100_index_history.csv"
    k100 = pd.read_csv(p1 if p1.exists() else p2, parse_dates=["date"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)
    k100["close"] = pd.to_numeric(k100["close"], errors="coerce")
    k100 = k100[k100["close"] > 0].copy()

    index_models = {"KSE-100": _fit_idx_series(k100)}
    for u, base in (("KSE-50", 25000.0), ("KSE-30", 35000.0)):
        syms = out["symbols_by_universe"][u]
        sub = panel[panel["symbol"].isin(syms)].sort_values(["symbol", "date"]).copy()
        sub["r1"] = np.log(pd.to_numeric(sub["adj_close"], errors="coerce")).groupby(sub["symbol"]).diff()
        idx_ret = sub.groupby("date")["r1"].mean().dropna()
        ku = pd.DataFrame({"date": idx_ret.index, "close": base * np.exp(idx_ret.cumsum()).to_numpy()})
        index_models[u] = _fit_idx_series(ku)

    bundle = {
        "winner_universe": out["winner_universe"],
        "universe_scores_40_60": out["universe_scores_40_60"],
        "kse100_index_results": out["kse100_index_results"],
        "feat_cols": FEAT_COLS,
        "idx_feats": idx_feats,
        "stock_models": stock_models,
        "index_models": index_models,
    }
    pkl_path = models_dir / "v2_medium_term_winners.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"[saved] {pkl_path}")


if __name__ == "__main__":
    main()
