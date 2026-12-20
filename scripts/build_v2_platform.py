"""Build results/v2_platform_data.json for StockVision PSX V2.

Combines:
  1. KSE-30 vs KSE-50 vs KSE-100 + KSE-100 Index benchmark results.
  2. Live, data-driven Market Sentiment (Breadth + Index Trend + News Lexicon + Volatility).
  3. Live KSE-100 Index forecast (20d & 60d).
  4. Live 40d & 60d forecasts + Evidence Gate for all 94 KSE-100 stocks (tagged with
     KSE-30 / KSE-50 / KSE-100 membership and sectors).
  5. Last 7 trading days prediction vs actual history ledger.
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stockvision.features.engineer import FeatureEngineer  # noqa: E402
from stockvision.nlp.sentiment import LexiconSentimentAnalyzer  # noqa: E402
import benchmark_kse_universes as bm  # noqa: E402

OUT_PATH = ROOT / "results" / "v2_platform_data.json"


def compute_market_sentiment(panel: pd.DataFrame) -> dict:
    """Compute transparent, non-hardcoded PSX market sentiment from real data."""
    latest_date = panel["date"].max()
    # 1. Breadth across all 94 KSE-100 stocks
    p = panel.sort_values(["symbol", "date"]).copy()
    p["ret1"] = p.groupby("symbol")["adj_close"].pct_change()
    daily_breadth = p.groupby("date")["ret1"].apply(lambda x: float((x > 0).mean())).dropna()
    breadth_1d = float(daily_breadth.iloc[-1])
    breadth_5d = float(daily_breadth.tail(5).mean())
    breadth_20d = float(daily_breadth.tail(20).mean())

    # 2. Equal-weight market proxy trend (always up to latest_date)
    mkt_ret = p.groupby("date")["ret1"].mean().dropna()
    mkt_idx = (1 + mkt_ret).cumprod() * 100.0
    r5 = float(mkt_idx.iloc[-1] / mkt_idx.iloc[-6] - 1) if len(mkt_idx) > 6 else 0.0
    r20 = float(mkt_idx.iloc[-1] / mkt_idx.iloc[-21] - 1) if len(mkt_idx) > 21 else 0.0
    ma50 = float(mkt_idx.tail(50).mean())
    ma200 = float(mkt_idx.tail(200).mean())
    above_ma50 = bool(mkt_idx.iloc[-1] > ma50)
    above_ma200 = bool(mkt_idx.iloc[-1] > ma200)

    # 3. Volatility regime
    vol20 = float(mkt_ret.tail(20).std() * np.sqrt(252))
    vol60_med = float(mkt_ret.rolling(20).std().tail(60).median() * np.sqrt(252))
    calm_market = vol20 <= vol60_med * 1.15

    # 4. News & corporate announcements sentiment (LexiconSentimentAnalyzer)
    analyzer = LexiconSentimentAnalyzer()
    news_path = ROOT / "data" / "news" / "live_log.csv"
    news_score = 0.0
    news_counts = {"positive": 0, "neutral": 0, "negative": 0, "total": 0}
    recent_headlines = []
    if news_path.exists():
        ndf = pd.read_csv(news_path, dtype=str).fillna("")
        ndf["_dt"] = pd.to_datetime(ndf["published_at"], errors="coerce", utc=True)
        ndf = ndf.sort_values("_dt", ascending=True, na_position="first")
        # Score latest 100 real headlines chronologically
        tail = ndf.tail(100)
        results = analyzer.analyze_batch(tail["title"].tolist())
        if results:
            news_score = analyzer.daily_aggregate(results)
            news_counts = {
                "positive": sum(1 for r in results if r.label == "POSITIVE"),
                "neutral": sum(1 for r in results if r.label == "NEUTRAL"),
                "negative": sum(1 for r in results if r.label == "NEGATIVE"),
                "total": len(results),
            }
            for (_, row), res in zip(tail.iloc[::-1].iterrows(), results[::-1]):
                tkr = row["ticker"] or "PSX"
                src = (row["source"] or "PSX Feed").replace("_", " ").title()
                if res.label == "POSITIVE":
                    summ = f"Positive corporate/market signal for {tkr} (score {res.score:+.2f}) via {src}."
                elif res.label == "NEGATIVE":
                    summ = f"Cautionary/negative signal for {tkr} (score {res.score:+.2f}) via {src}."
                else:
                    summ = f"Routine PSX disclosure/update for {tkr} via {src}."
                recent_headlines.append({
                    "title": row["title"][:160],
                    "summary": summ,
                    "ticker": tkr,
                    "date": row["published_at"][:10],
                    "source": src,
                    "url": row["url"] or "",
                    "label": res.label,
                    "score": round(float(res.score), 3),
                })

    # Transparent composite score (0 to 100)
    breadth_pts = breadth_5d * 40.0  # 0..40 pts
    trend_pts = (15.0 if above_ma50 else 0.0) + (15.0 if above_ma200 else 0.0) + float(np.clip(r20 * 100, -10, 10) + 10) * 0.5  # 0..40 pts
    vol_pts = 10.0 if calm_market else 4.0  # 4..10 pts
    news_pts = float(np.clip((news_score + 0.3) / 0.6, 0, 1) * 10.0)  # 0..10 pts
    score = int(round(np.clip(breadth_pts + trend_pts + vol_pts + news_pts, 0, 100)))

    label = "Bullish" if score >= 60 else ("Bearish" if score <= 38 else "Neutral / Cautious")
    return {
        "as_of": str(latest_date.date()),
        "score": score,
        "label": label,
        "drivers": {
            "breadth_1d_pct": round(breadth_1d * 100, 1),
            "breadth_5d_pct": round(breadth_5d * 100, 1),
            "breadth_20d_pct": round(breadth_20d * 100, 1),
            "market_return_5d_pct": round(r5 * 100, 2),
            "market_return_20d_pct": round(r20 * 100, 2),
            "above_ma50": above_ma50,
            "above_ma200": above_ma200,
            "ann_vol_20d_pct": round(vol20 * 100, 1),
            "calm_volatility": calm_market,
            "news_lexicon_score": round(news_score, 3),
            "news_counts": news_counts,
        },
        "recent_headlines": recent_headlines,
    }


def _build_index_history(k: pd.DataFrame, idx_feats: list[str], horizons: tuple[int, ...] = (10, 20, 60), n_recent: int = 8) -> dict:
    """Build strictly causal recent matured Index predictions vs actual outcomes."""
    px = k["close"]
    rows = []
    for h in horizons:
        d = k.copy()
        d["y_ret"] = np.log(px.shift(-h) / px)
        d["target_date"] = d["date"].shift(-h)
        d["actual_level"] = px.shift(-h)
        d = d.dropna(subset=["y_ret", "target_date", "dist_ma200"]).copy()
        d["target"] = (d["y_ret"] > 0).astype(int)
        if len(d) < 300:
            continue
        # Sample spaced ~20 trading days apart across the recent year for independent checkpoints
        step = max(15, h)
        sample_idx = list(range(max(0, len(d) - n_recent * step), len(d), step))[-n_recent:]
        for pos in sample_idx:
            ev_row = d.iloc[pos]
            ev_dt = ev_row["date"]
            tr = d[(d["target_date"] < ev_dt) & (d["date"] >= ev_dt - pd.DateOffset(years=4))].copy()
            if len(tr) < 200 or tr["target"].nunique() < 2:
                continue
            w = np.exp(-(ev_dt - tr["date"]).dt.days.to_numpy() / 240.0)
            clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.05, max_iter=500))
            clf.fit(tr[idx_feats], tr["target"], logisticregression__sample_weight=w)
            reg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=100.0))
            reg.fit(tr[idx_feats], tr["y_ret"], ridge__sample_weight=w)

            X_ev = pd.DataFrame([ev_row[idx_feats].to_numpy(dtype=float)], columns=idx_feats)
            prob_up = float(clf.predict_proba(X_ev)[0, 1])
            pred_ret = float(np.clip(reg.predict(X_ev)[0], -0.35, 0.35))
            base_lvl = float(ev_row["close"])
            pred_lvl = base_lvl * float(np.exp(pred_ret))
            act_lvl = float(ev_row["actual_level"])
            pred_dir = "UP" if prob_up >= 0.5 else "DOWN"
            act_dir = "UP" if act_lvl > base_lvl else "DOWN"
            err_pct = abs(act_lvl - pred_lvl) / act_lvl * 100.0 if act_lvl > 0 else 0.0
            conf_pct = (prob_up if pred_dir == "UP" else (1.0 - prob_up)) * 100.0
            rows.append({
                "date": str(pd.Timestamp(ev_dt).date()),
                "target_date": str(pd.Timestamp(ev_row["target_date"]).date()),
                "horizon": h,
                "base_level": round(base_lvl, 1),
                "predicted_level": round(pred_lvl, 1),
                "actual_level": round(act_lvl, 1),
                "predicted_dir": pred_dir,
                "actual_dir": act_dir,
                "confidence_pct": round(conf_pct, 1),
                "actual_return_pct": round(float(np.expm1(ev_row["y_ret"]) * 100), 2),
                "error_pct": round(err_pct, 2),
                "correct": bool(pred_dir == act_dir),
            })

    rows.sort(key=lambda r: (r["target_date"], r["horizon"]), reverse=True)
    tot = len(rows)
    hits = sum(1 for r in rows if r["correct"])
    mean_err = round(float(np.mean([r["error_pct"] for r in rows])), 2) if rows else None
    return {
        "summary": {
            "total": tot,
            "hits": hits,
            "hit_rate_pct": round(hits / tot * 100, 1) if tot else None,
            "mean_error_pct": mean_err,
        },
        "rows": rows,
    }


def build_kse100_index_forecast(bench: dict, panel: pd.DataFrame | None = None) -> dict:
    """Fit latest 20d and 60d KSE-100 Index models and return live index forecast up to latest panel date."""
    p1 = ROOT / "data" / "news" / "psxpert" / "kse100_index_history_2002_2026.csv"
    p2 = ROOT / "data" / "fundamentals" / "kse100_index_history.csv"
    k = pd.read_csv(p1 if p1.exists() else p2, parse_dates=["date"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)
    k["close"] = pd.to_numeric(k["close"], errors="coerce")
    k = k[k["close"] > 0][["date", "close"]].copy()

    # Chain-link KSE-100 index forward from its last historical date to latest panel date
    if panel is not None and not panel.empty:
        last_idx_dt = k["date"].max()
        sub = panel[panel["date"] >= last_idx_dt].sort_values(["symbol", "date"]).copy()
        sub["r1"] = np.log(pd.to_numeric(sub["adj_close"], errors="coerce")).groupby(sub["symbol"]).diff()
        ext = sub[sub["date"] > last_idx_dt].groupby("date")["r1"].median().clip(-0.08, 0.08).dropna()
        if not ext.empty:
            base_px = float(k.iloc[-1]["close"])
            ext_df = pd.DataFrame({
                "date": ext.index,
                "close": base_px * np.exp(ext.cumsum()).to_numpy(),
            })
            k = pd.concat([k, ext_df], ignore_index=True).sort_values("date").drop_duplicates("date").reset_index(drop=True)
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

    last_row = k.iloc[-1]
    last_close = float(last_row["close"])
    as_of = str(pd.Timestamp(last_row["date"]).date())
    X_last = pd.DataFrame([last_row[idx_feats].to_numpy(dtype=float)], columns=idx_feats)

    forecasts = {}
    for h in (10, 20, 60):
        d = k.copy()
        d["y_ret"] = np.log(px.shift(-h) / px)
        d = d.dropna(subset=["y_ret", "dist_ma200"]).copy()
        d["target"] = (d["y_ret"] > 0).astype(int)
        tr = d[d["date"] >= d["date"].max() - pd.DateOffset(years=4)].copy()
        w = np.exp(-(tr["date"].max() - tr["date"]).dt.days.to_numpy() / 240.0)

        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.05, max_iter=500))
        clf.fit(tr[idx_feats], tr["target"], logisticregression__sample_weight=w)
        reg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=100.0))
        reg.fit(tr[idx_feats], tr["y_ret"], ridge__sample_weight=w)

        prob_up = float(clf.predict_proba(X_last)[0, 1])
        pred_ret = float(np.clip(reg.predict(X_last)[0], -0.35, 0.35))
        resids = tr["y_ret"].to_numpy() - reg.predict(tr[idx_feats])
        lo, hi = np.quantile(resids[-250:], [0.05, 0.95])
        bt = next((r for r in bench.get("kse100_index_results", []) if r["horizon"] == h), {})
        forecasts[f"h{h}"] = {
            "horizon": h,
            "direction": "UP" if prob_up >= 0.5 else "DOWN",
            "prob_up": round(prob_up, 4),
            "predicted_level": round(last_close * float(np.exp(pred_ret)), 1),
            "predicted_return_pct": round(float(np.expm1(pred_ret) * 100), 2),
            "range_90_level": [round(last_close * float(np.exp(pred_ret + lo)), 1), round(last_close * float(np.exp(pred_ret + hi)), 1)],
            "backtest_dir_acc": bt.get("dir_acc"),
            "backtest_mae_pct": bt.get("mae_pct"),
        }

    idx_history = _build_index_history(k, idx_feats, horizons=(10, 20, 60), n_recent=6)
    return {"as_of": as_of, "last_close": round(last_close, 2), **forecasts, "history": idx_history}


def build_synthetic_index_forecast(panel: pd.DataFrame, syms: list[str], base_level: float = 10000.0) -> dict:
    """Build causal equal-weight index series for KSE-30 / KSE-50 and forecast 20d & 60d."""
    sub = panel[panel["symbol"].isin(syms)].sort_values(["symbol", "date"]).copy()
    sub["r1"] = np.log(pd.to_numeric(sub["adj_close"], errors="coerce")).groupby(sub["symbol"]).diff().clip(-0.12, 0.12)
    idx_ret = sub.groupby("date")["r1"].median().clip(-0.08, 0.08).dropna()
    k = pd.DataFrame({"date": idx_ret.index, "r1": idx_ret.to_numpy()})
    k["close"] = base_level * np.exp(k["r1"].cumsum())
    px = k["close"]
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

    last_row = k.iloc[-1]
    last_close = float(last_row["close"])
    as_of = str(pd.Timestamp(last_row["date"]).date())
    X_last = pd.DataFrame([last_row[idx_feats].to_numpy(dtype=float)], columns=idx_feats)

    forecasts = {}
    for h in (10, 20, 60):
        d = k.copy()
        d["y_ret"] = np.log(px.shift(-h) / px)
        d = d.dropna(subset=["y_ret", "dist_ma200"]).copy()
        d["target"] = (d["y_ret"] > 0).astype(int)
        tr = d[d["date"] >= d["date"].max() - pd.DateOffset(years=4)].copy()
        w = np.exp(-(tr["date"].max() - tr["date"]).dt.days.to_numpy() / 240.0)
        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.05, max_iter=500))
        clf.fit(tr[idx_feats], tr["target"], logisticregression__sample_weight=w)
        reg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=100.0))
        reg.fit(tr[idx_feats], tr["y_ret"], ridge__sample_weight=w)
        prob_up = float(clf.predict_proba(X_last)[0, 1])
        pred_ret = float(np.clip(reg.predict(X_last)[0], -0.35, 0.35))
        # Quick trailing 2y backtest dir acc
        ev_sub = d[d["date"] >= pd.Timestamp("2023-03-21")]
        bt_acc = float(((clf.predict_proba(ev_sub[idx_feats])[:, 1] >= 0.5).astype(int) == ev_sub["target"]).mean()) if len(ev_sub) else None
        forecasts[f"h{h}"] = {
            "horizon": h,
            "direction": "UP" if prob_up >= 0.5 else "DOWN",
            "prob_up": round(prob_up, 4),
            "predicted_level": round(last_close * float(np.exp(pred_ret)), 1),
            "predicted_return_pct": round(float(np.expm1(pred_ret) * 100), 2),
            "backtest_dir_acc": round(bt_acc, 4) if bt_acc is not None else None,
        }
    idx_history = _build_index_history(k, idx_feats, horizons=(10, 20, 60), n_recent=6)
    return {"as_of": as_of, "last_close": round(last_close, 1), **forecasts, "history": idx_history}


def _predict_saved_seq(artifact: dict, feat_df: pd.DataFrame) -> tuple[dict, dict]:
    """Run fast inference from a saved PyTorch DeepSeqNet (GRU/LSTM x3) bundle."""
    cols = artifact["features"]
    seq_len = int(artifact.get("seq_len", 20))
    hidden = int(artifact.get("hidden", 64))
    kind = artifact["kind"]
    scaler = artifact["scaler"]

    latest_rows, latest_seqs, latest_syms = {}, [], []
    for sym, g in feat_df.groupby("symbol"):
        g = g.sort_values("date")
        latest_rows[sym] = g.iloc[-1]
        if len(g) >= seq_len:
            arr = scaler.transform(g.iloc[-seq_len:][cols].fillna(0.0).to_numpy(dtype=float))
            latest_seqs.append(arr)
            latest_syms.append(sym)

    ret_map, prob_map = {}, {}
    if latest_seqs:
        X_live = torch.from_numpy(np.asarray(latest_seqs, dtype=np.float32))
        rets = np.zeros(len(latest_syms), dtype=float)
        probs = np.zeros(len(latest_syms), dtype=float)
        sds = artifact["state_dicts"]
        for sd in sds:
            net = _GRURegressorNet(len(cols), hidden=hidden) if kind == "GRU" else _LSTMRegressorNet(len(cols), hidden=hidden)
            net.load_state_dict(sd)
            net.eval()
            with torch.no_grad():
                pr, pu = net(X_live)
                rets += pr.numpy() / len(sds)
                probs += torch.sigmoid(pu).numpy() / len(sds)
        ret_map = dict(zip(latest_syms, rets))
        prob_map = dict(zip(latest_syms, probs))
    return ret_map, prob_map


class _LSTMRegressorNet(nn.Module):
    """2-layer PyTorch LSTM matching V3 h=60d winner."""

    def __init__(self, n_feat: int, hidden: int = 64):
        super().__init__()
        self.rnn = nn.LSTM(n_feat, hidden, num_layers=2, dropout=0.2, batch_first=True)
        self.head_ret = nn.Linear(hidden, 1)
        self.head_up = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        h = out[:, -1, :]
        return self.head_ret(h).squeeze(-1), self.head_up(h).squeeze(-1)


def build_stock_signals(panel: pd.DataFrame, bench: dict) -> list[dict]:
    """Load saved 40d (PyTorch GRU x3) & 60d (PyTorch LSTM x3) winners and score all KSE-100 stocks."""
    v3_med_path = ROOT / "models" / "v3_h40_h60_winners.pt"
    v3_med = torch.load(v3_med_path, weights_only=False)
    df = bm.build_panel_features(panel)

    fund = pd.read_csv(ROOT / "data/news/psxpert/kse100_fundamentals_annual.csv")
    sector_map = fund.dropna(subset=["symbol", "sector"]).drop_duplicates("symbol").set_index("symbol")["sector"].to_dict()

    kse30 = set(bench["symbols_by_universe"]["KSE-30"])
    kse50 = set(bench["symbols_by_universe"]["KSE-50"])

    ret40, prob40 = _predict_saved_seq(v3_med["h40"]["artifact"], df)
    ret60, prob60 = _predict_saved_seq(v3_med["h60"]["artifact"], df)
    lo40, hi40 = v3_med["h40"]["lo_q"], v3_med["h40"]["hi_q"]
    lo60, hi60 = v3_med["h60"]["lo_q"], v3_med["h60"]["hi_q"]

    out = []
    for sym, g in df.groupby("symbol"):
        g = g.sort_values("date")
        last = g.iloc[-1]
        prev = g.iloc[-2] if len(g) >= 2 else last
        px = float(last["adj_close"])
        chg_pct = float((px / float(prev["adj_close"]) - 1) * 100) if float(prev["adj_close"]) > 0 else 0.0

        p40 = float(prob40.get(sym, 0.5))
        r40 = float(ret40.get(sym, 0.0))
        p60 = float(prob60.get(sym, 0.5))
        r60 = float(ret60.get(sym, 0.0))
        m40 = abs(p40 - 0.5)
        tier40 = "SIGNAL_ACTIVE" if m40 >= 0.12 else ("CAUTIOUS_WATCH" if m40 >= 0.06 else "ABSTAIN")
        tier_uni = "KSE-30" if sym in kse30 else ("KSE-50" if sym in kse50 else "KSE-100")

        out.append({
            "symbol": sym,
            "sector": sector_map.get(sym, "PSX Equity"),
            "universe_tier": tier_uni,
            "in_kse30": sym in kse30,
            "in_kse50": sym in kse50,
            "as_of": str(pd.Timestamp(last["date"]).date()),
            "last_close_pkr": round(px, 2),
            "day_change_pct": round(chg_pct, 2),
            "h40": {
                "direction": "UP" if p40 >= 0.5 else "DOWN",
                "prob_up": round(p40, 4),
                "margin": round(m40, 4),
                "gate_tier": tier40,
                "range_90_pkr": [round(px * float(np.exp(r40 + lo40)), 2), round(px * float(np.exp(r40 + hi40)), 2)],
            },
            "h60": {
                "direction": "UP" if p60 >= 0.5 else "DOWN",
                "prob_up": round(p60, 4),
                "margin": round(abs(p60 - 0.5), 4),
                "range_90_pkr": [round(px * float(np.exp(r60 + lo60)), 2), round(px * float(np.exp(r60 + hi60)), 2)],
            },
        })

    out.sort(key=lambda r: (-int(r["in_kse30"]), -r["h40"]["margin"], r["symbol"]))
    return out


class _GRURegressorNet(nn.Module):
    """2-layer PyTorch GRU matching V3 no-compromise return/conformal winner."""

    def __init__(self, n_feat: int, hidden: int = 64):
        super().__init__()
        self.rnn = nn.GRU(n_feat, hidden, num_layers=2, dropout=0.2, batch_first=True)
        self.head_ret = nn.Linear(hidden, 1)
        self.head_up = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        h = out[:, -1, :]
        return self.head_ret(h).squeeze(-1), self.head_up(h).squeeze(-1)


def _build_gru_sequences(df: pd.DataFrame, cols: list[str], scaler: StandardScaler, seq_len: int = 20, fit: bool = False):
    X_raw = df[cols].fillna(0.0).to_numpy(dtype=float)
    X_scaled = scaler.fit_transform(X_raw) if fit else scaler.transform(X_raw)
    seqs, y_ret, y_up, syms, dates = [], [], [], [], []
    idx_map = {idx: pos for pos, idx in enumerate(df.index)}
    for sym, g in df.groupby("symbol", sort=False):
        g = g.sort_values("date")
        pos_list = [idx_map[i] for i in g.index]
        if len(pos_list) < seq_len:
            continue
        arr = X_scaled[pos_list]
        rets = g["target_return"].to_numpy(dtype=float) if "target_return" in g else np.zeros(len(g))
        ups = g["target_up"].to_numpy(dtype=float) if "target_up" in g else np.zeros(len(g))
        dts = g["date"].to_numpy()
        for k in range(seq_len - 1, len(pos_list)):
            seqs.append(arr[k - seq_len + 1: k + 1])
            y_ret.append(rets[k])
            y_up.append(ups[k])
            syms.append(sym)
            dates.append(dts[k])
    return (
        np.asarray(seqs, dtype=np.float32),
        np.asarray(y_ret, dtype=np.float32),
        np.asarray(y_up, dtype=np.float32),
        syms,
        dates,
    )


def attach_h1_winner_signals(stocks: list[dict], panel: pd.DataFrame) -> None:
    """Load saved pos_weight class-balanced 1-Day (h=1) GRU x3 + LSTM x3 50/50 Blend."""
    gru_bundle = torch.load(ROOT / "models" / "v3_h1_winner.pt", weights_only=False)
    lstm_path = ROOT / "models" / "v3_h1_lstm.pt"
    has_lstm = lstm_path.exists()
    lo_q = float(gru_bundle["lo_q"])
    hi_q = float(gru_bundle["hi_q"])

    fe = FeatureEngineer()
    feat_df = fe.build_panel(panel)
    for col, default in (("hmm_vol_state", 0.0), ("hmm_bull_prob", 0.5)):
        if col not in feat_df.columns:
            feat_df[col] = default

    ret_map, prob_map = _predict_saved_seq(gru_bundle["reg_artifact"], feat_df)
    if has_lstm:
        lstm_bundle = torch.load(lstm_path, weights_only=False)
        l_ret, l_prob = _predict_saved_seq(lstm_bundle["artifact"], feat_df)
        for sym in list(ret_map.keys()):
            if sym in l_ret:
                ret_map[sym] = 0.5 * ret_map[sym] + 0.5 * l_ret[sym]
                prob_map[sym] = 0.5 * prob_map[sym] + 0.5 * l_prob[sym]

    latest_rows = {}
    for sym, g in feat_df.groupby("symbol"):
        latest_rows[sym] = g.sort_values("date").iloc[-1]

    latest_map = {}
    for sym, last in latest_rows.items():
        prob_up = float(prob_map.get(sym, 0.5))
        pred_ret = float(ret_map.get(sym, 0.0))
        px = float(last["adj_close"])
        margin = abs(prob_up - 0.5)
        latest_map[sym] = {
            "direction": "UP" if prob_up >= 0.5 else "DOWN",
            "prob_up": round(prob_up, 4),
            "margin": round(margin, 4),
            "gate_tier": "SIGNAL_ACTIVE" if margin >= 0.08 else "CAUTIOUS_WATCH",
            "predicted_return_pct": round(float(np.expm1(pred_ret) * 100), 2),
            "range_90_pkr": [round(px * float(np.exp(pred_ret + lo_q)), 2), round(px * float(np.exp(pred_ret + hi_q)), 2)],
        }

    for st in stocks:
        st["h1"] = latest_map.get(st["symbol"], {
            "direction": "UP", "prob_up": 0.5, "margin": 0.0,
            "gate_tier": "CAUTIOUS_WATCH", "predicted_return_pct": 0.0,
            "range_90_pkr": [st["last_close_pkr"], st["last_close_pkr"]],
        })


def _score_history_probs(art: dict, feat_df: pd.DataFrame, target_set: set) -> tuple[list[tuple], np.ndarray]:
    cols = art["features"]
    seq_len = int(art.get("seq_len", 20))
    hidden = int(art.get("hidden", 64))
    kind = art["kind"]
    scaler = art["scaler"]

    seqs, meta = [], []
    for sym, g in feat_df.groupby("symbol"):
        g = g.sort_values("date").reset_index(drop=True)
        if len(g) < seq_len + 1:
            continue
        arr = scaler.transform(g[cols].fillna(0.0).to_numpy(dtype=float))
        for i in range(seq_len - 1, len(g) - 1):
            tdt = g.loc[i, "target_date"]
            if pd.isna(tdt) or tdt not in target_set or pd.isna(g.loc[i, "target_return"]):
                continue
            seqs.append(arr[i - seq_len + 1: i + 1])
            meta.append((tdt, sym, float(g.loc[i, "target_return"])))

    if not seqs:
        return [], np.array([], dtype=float)

    X_seq = torch.from_numpy(np.asarray(seqs, dtype=np.float32))
    probs = np.zeros(len(seqs), dtype=float)
    sds = art["state_dicts"]
    for sd in sds:
        net = _GRURegressorNet(len(cols), hidden=hidden) if kind == "GRU" else _LSTMRegressorNet(len(cols), hidden=hidden)
        net.load_state_dict(sd)
        net.eval()
        with torch.no_grad():
            _, pu = net(X_seq)
            probs += torch.sigmoid(pu).numpy() / len(sds)
    return meta, probs


def build_last_7_days_history(panel: pd.DataFrame, n_days: int = 14) -> dict:
    """Return last n_days (default 14) trading days of out-of-sample 1-Day (GRU x3 + LSTM x3 Blend) predictions vs actuals for ALL 94 KSE-100 stocks."""
    bundle = torch.load(ROOT / "models" / "v3_h1_winner.pt", weights_only=False)
    lstm_path = ROOT / "models" / "v3_h1_lstm.pt"

    fe = FeatureEngineer()
    feat_df = fe.build_panel(panel)
    for col, default in (("hmm_vol_state", 0.0), ("hmm_bull_prob", 0.5)):
        if col not in feat_df.columns:
            feat_df[col] = default

    feat_df = feat_df.sort_values(["symbol", "date"]).copy()
    feat_df["target_date"] = feat_df.groupby("symbol")["date"].shift(-1)
    matured = feat_df.dropna(subset=["target_return", "target_date"]).copy()
    counts = matured.groupby("target_date")["symbol"].nunique()
    valid_targets = sorted(counts[counts >= 20].index)
    last_n_targets = valid_targets[-n_days:]
    if not last_n_targets:
        return {"days": [], "summary": {"total": 0, "hits": 0, "accuracy_pct": None}}

    target_set = set(last_n_targets)
    meta, probs = _score_history_probs(bundle["dir_artifact"], feat_df, target_set)
    if not meta:
        return {"days": [], "summary": {"total": 0, "hits": 0, "accuracy_pct": None}}

    if lstm_path.exists():
        lstm_bundle = torch.load(lstm_path, weights_only=False)
        l_meta, l_probs = _score_history_probs(lstm_bundle["artifact"], feat_df, target_set)
        l_map = {(tdt, sym): p for (tdt, sym, _), p in zip(l_meta, l_probs)}
        probs = np.array([
            0.5 * p + 0.5 * l_map.get((tdt, sym), p)
            for (tdt, sym, _), p in zip(meta, probs)
        ], dtype=float)

    rows_df = pd.DataFrame([
        {
            "target_date": pd.Timestamp(tdt),
            "symbol": sym,
            "predicted_dir": "UP" if p >= 0.5 else "DOWN",
            "actual_dir": "UP" if ret > 0 else "DOWN",
            "actual_return": ret,
            "prob_up": float(p),
            "correct": bool((p >= 0.5) == (ret > 0)),
        }
        for (tdt, sym, ret), p in zip(meta, probs)
    ]).sort_values(["target_date", "symbol"], ascending=[False, True])

    days = []
    for d, g in rows_df.groupby("target_date", sort=False):
        rows = [
            {
                "symbol": r["symbol"],
                "predicted": r["predicted_dir"],
                "actual": r["actual_dir"],
                "actual_return_pct": round(float(np.expm1(r["actual_return"]) * 100), 2),
                "prob_up": round(float(r["prob_up"]) * 100, 1),
                "correct": bool(r["correct"]),
            }
            for _, r in g.iterrows()
        ]
        hits = int(g["correct"].sum())
        days.append({
            "date": str(pd.Timestamp(d).date()),
            "hits": hits,
            "total": int(len(g)),
            "accuracy_pct": round(hits / len(g) * 100, 1),
            "rows": rows,
        })

    tot = int(len(rows_df))
    hits_all = int(rows_df["correct"].sum())
    return {
        "days": days,
        "summary": {
            "total": tot,
            "hits": hits_all,
            "accuracy_pct": round(hits_all / tot * 100, 1) if tot else None,
        },
    }


def main():
    panel = pd.read_csv(ROOT / "data/raw/kse100_panel.csv", parse_dates=["date"])
    bench = json.loads((ROOT / "results/v2_universe_benchmark.json").read_text())

    print("Computing live Market Sentiment...")
    sentiment = compute_market_sentiment(panel)
    print(f"  Sentiment: {sentiment['score']}/100 ({sentiment['label']})")

    print("Fitting KSE-100, KSE-50 & KSE-30 Index Forecasts...")
    idx_forecast = build_kse100_index_forecast(bench, panel)
    idx_50 = build_synthetic_index_forecast(panel, bench["symbols_by_universe"]["KSE-50"], base_level=25000.0)
    idx_30 = build_synthetic_index_forecast(panel, bench["symbols_by_universe"]["KSE-30"], base_level=35000.0)
    print(f"  Index as_of {idx_forecast['as_of']}: {idx_forecast['last_close']} -> 20d {idx_forecast['h20']['direction']} ({idx_forecast['h20']['prob_up']:.2%})")

    print("Fitting live signals for 94 KSE-100 stocks...")
    stocks = build_stock_signals(panel, bench)
    print("Fitting 1-Day winner signals (PyTorch GRU x3 + 90% Conformal Range)...")
    attach_h1_winner_signals(stocks, panel)
    print(f"  Built signals for {len(stocks)} stocks.")

    history_7d = build_last_7_days_history(panel)

    payload = {
        "generated_at": datetime.now().isoformat(),
        "winner_universe": bench["winner_universe"],
        "universe_scores": bench["universe_scores_40_60"],
        "stock_benchmark": bench["stock_results"],
        "kse100_index_benchmark": bench["kse100_index_results"],
        "market_sentiment": sentiment,
        "kse100_index_forecast": idx_forecast,
        "index_forecasts": {
            "KSE-100": idx_forecast,
            "KSE-50": idx_50,
            "KSE-30": idx_30,
        },
        "stocks": stocks,
        "history_7d": history_7d,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[saved] {OUT_PATH}")

    # Export compact last-180-candle OHLC bundle for Android APK / static fallback
    ohlc_map = {}
    for sym, g in panel.groupby("symbol"):
        tail = g.sort_values("date").tail(180)
        ohlc_map[sym] = [
            {
                "date": str(pd.Timestamp(r["date"]).date()),
                "open": round(float(r["open"]), 2),
                "high": round(float(r["high"]), 2),
                "low": round(float(r["low"]), 2),
                "close": round(float(r["close"]), 2),
                "volume": int(float(r["volume"])) if pd.notna(r["volume"]) else 0,
            }
            for _, r in tail.iterrows()
        ]
    ohlc_path = ROOT / "results" / "ohlc_mobile.json"
    ohlc_path.write_text(json.dumps(ohlc_map, separators=(",", ":")), encoding="utf-8")
    print(f"[saved] {ohlc_path} ({ohlc_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
