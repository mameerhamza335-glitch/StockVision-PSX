"""V3 No-Compromise Benchmark for 40-Day (h=40) & 60-Day (h=60) Medium-Term Horizons.

Compares deep sequence models (PyTorch GRU x3, PyTorch LSTM x3) and tree ensembles
(LightGBM x3, XGBoost x3, CatBoost x3, RF x3, ExtraTrees x3) + Step-1 LGBM+LR baseline
on the exact same KSE-100 panel (2010-2026) with strict causal target maturation (end_h <= cutoff).
Saves winning 40d and 60d models, conformal quantiles, and exact test metrics to:
  - results/v3_h40_h60_results.json
  - models/v3_h40_h60_winners.pt
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

from catboost import CatBoostClassifier, CatBoostRegressor
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_kse_universes as bm  # noqa: E402

SEEDS = [42, 100, 2024]
AUDIT_START = pd.Timestamp("2023-03-21")
VAL_START = pd.Timestamp("2021-01-01")
CAL_START = pd.Timestamp("2022-07-01")


class DeepSeqNet(nn.Module):
    def __init__(self, n_feat: int, kind: str = "GRU", hidden: int = 64):
        super().__init__()
        cls = nn.LSTM if kind == "LSTM" else nn.GRU
        self.rnn = cls(n_feat, hidden, num_layers=2, dropout=0.2, batch_first=True)
        self.head_ret = nn.Linear(hidden, 1)
        self.head_up = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        h = out[:, -1, :]
        return self.head_ret(h).squeeze(-1), self.head_up(h).squeeze(-1)


def build_sequences(df: pd.DataFrame, cols: list[str], y_col: str, scaler: StandardScaler, seq_len: int = 20, fit: bool = False):
    X_raw = df[cols].fillna(0.0).to_numpy(dtype=float)
    X_scaled = scaler.fit_transform(X_raw) if fit else scaler.transform(X_raw)
    seqs, y_ret, y_up, row_idx = [], [], [], []
    idx_map = {idx: pos for pos, idx in enumerate(df.index)}
    for _, g in df.groupby("symbol", sort=False):
        g = g.sort_values("date")
        pos_list = [idx_map[i] for i in g.index]
        if len(pos_list) < seq_len:
            continue
        arr = X_scaled[pos_list]
        rets = g[y_col].to_numpy(dtype=float)
        ups = (rets > 0).astype(float)
        idxs = g.index.to_numpy()
        for k in range(seq_len - 1, len(pos_list)):
            seqs.append(arr[k - seq_len + 1: k + 1])
            y_ret.append(rets[k])
            y_up.append(ups[k])
            row_idx.append(idxs[k])
    return (
        np.asarray(seqs, dtype=np.float32),
        np.asarray(y_ret, dtype=np.float32),
        np.asarray(y_up, dtype=np.float32),
        np.asarray(row_idx),
    )


def fit_eval_seq(kind: str, train_df: pd.DataFrame, eval_df: pd.DataFrame, cols: list[str], y_col: str, epochs: int = 12):
    scaler = StandardScaler()
    X_tr, yr_tr, yu_tr, _ = build_sequences(train_df, cols, y_col, scaler, seq_len=20, fit=True)
    X_ev, _, _, idx_ev = build_sequences(eval_df, cols, y_col, scaler, seq_len=20, fit=False)

    preds_all, probs_all, state_dicts = [], [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = DeepSeqNet(len(cols), kind=kind, hidden=64)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        bce = nn.BCEWithLogitsLoss()
        l1 = nn.L1Loss()
        loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(yr_tr), torch.from_numpy(yu_tr)),
                            batch_size=512, shuffle=True)
        net.train()
        for _ in range(epochs):
            for bx, br, bu in loader:
                opt.zero_grad()
                pr, pu = net(bx)
                loss = l1(pr, br) * 10.0 + bce(pu, bu)
                loss.backward()
                opt.step()
        net.eval()
        state_dicts.append({k: v.cpu().clone() for k, v in net.state_dict().items()})
        with torch.no_grad():
            pr_l, pu_l = [], []
            for i in range(0, len(X_ev), 2048):
                pr, pu = net(torch.from_numpy(X_ev[i:i + 2048]))
                pr_l.append(pr.numpy())
                pu_l.append(torch.sigmoid(pu).numpy())
        preds_all.append(np.concatenate(pr_l))
        probs_all.append(np.concatenate(pu_l))
    return np.mean(preds_all, axis=0), np.mean(probs_all, axis=0), idx_ev, state_dicts, scaler


def make_tree_family(name: str, seed: int):
    if name == "LightGBM":
        return (
            lgb.LGBMRegressor(n_estimators=200, num_leaves=15, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, random_state=seed, n_jobs=-1, verbose=-1),
            lgb.LGBMClassifier(n_estimators=200, num_leaves=15, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, random_state=seed, n_jobs=-1, verbose=-1),
        )
    if name == "XGBoost":
        return (
            xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, random_state=seed, n_jobs=-1, verbosity=0),
            xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, random_state=seed, n_jobs=-1, verbosity=0, eval_metric="logloss"),
        )
    if name == "CatBoost":
        return (
            CatBoostRegressor(iterations=300, depth=5, learning_rate=0.04, random_seed=seed, verbose=0, thread_count=-1),
            CatBoostClassifier(iterations=300, depth=5, learning_rate=0.04, random_seed=seed, verbose=0, thread_count=-1),
        )
    if name == "Random Forest":
        return (
            RandomForestRegressor(n_estimators=150, max_depth=8, min_samples_leaf=40, n_jobs=-1, random_state=seed),
            RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=40, n_jobs=-1, random_state=seed),
        )
    if name == "ExtraTrees":
        return (
            ExtraTreesRegressor(n_estimators=150, max_depth=8, min_samples_leaf=40, n_jobs=-1, random_state=seed),
            ExtraTreesClassifier(n_estimators=150, max_depth=8, min_samples_leaf=40, n_jobs=-1, random_state=seed),
        )
    raise ValueError(name)


def score_metrics(y_ret: np.ndarray, pred_ret: np.ndarray, prob_up: np.ndarray) -> dict:
    up_true = (y_ret > 0).astype(int)
    pred_up = (prob_up >= 0.5).astype(int)
    conf = np.abs(prob_up - 0.5)
    m50 = conf >= np.quantile(conf, 0.50)
    return {
        "n": int(len(y_ret)),
        "mae_return": round(float(np.mean(np.abs(y_ret - pred_ret))), 5),
        "full_acc": round(float(accuracy_score(up_true, pred_up)), 4),
        "full_ba": round(float(balanced_accuracy_score(up_true, pred_up)), 4),
        "sel50_acc": round(float(accuracy_score(up_true[m50], pred_up[m50])), 4),
        "sel50_ba": round(float(balanced_accuracy_score(up_true[m50], pred_up[m50])), 4),
    }


def eval_horizon(df: pd.DataFrame, F: list[str], h: int) -> dict:
    y_col, end_col = f"y_{h}", f"end_{h}"
    matured = df.dropna(subset=[y_col, end_col, "dist_ma200"]).copy()

    tr = matured[matured[end_col] < VAL_START].copy()
    val = matured[(matured["date"] >= VAL_START) & (matured[end_col] < CAL_START)].copy()
    cal = matured[(matured["date"] >= CAL_START) & (matured[end_col] < AUDIT_START)].copy()
    test = matured[matured["date"] >= AUDIT_START].copy()

    print(f"\n=== V3 NO-COMPROMISE h={h}d | train={len(tr):,} val={len(val):,} cal={len(cal):,} test={len(test):,} ===", flush=True)
    leaderboard = []

    # 1. PyTorch GRU & LSTM
    for kind in ("GRU", "LSTM"):
        vp, vprob, idx_v, _, _ = fit_eval_seq(kind, tr, val, F, y_col, epochs=12)
        m = score_metrics(val.loc[idx_v, y_col].to_numpy(), vp, vprob)
        leaderboard.append({"model": f"PyTorch {kind} [seed-ensemble x3]", "validation": m})
        print(f"  [h={h}d val] PyTorch {kind:4s} -> full={m['full_acc']:.4f} (ba={m['full_ba']:.4f}) | sel50={m['sel50_acc']:.4f} | MAE={m['mae_return']:.5f}", flush=True)

    # 2. Tree Ensembles
    for fam in ("LightGBM", "XGBoost", "CatBoost", "Random Forest", "ExtraTrees"):
        ps, prbs = [], []
        for s in SEEDS:
            rm, cm = make_tree_family(fam, s)
            rm.fit(tr[F].fillna(0.0), tr[y_col])
            cm.fit(tr[F].fillna(0.0), (tr[y_col] > 0).astype(int))
            ps.append(rm.predict(val[F].fillna(0.0)))
            prbs.append(cm.predict_proba(val[F].fillna(0.0))[:, 1])
        m = score_metrics(val[y_col].to_numpy(), np.mean(ps, axis=0), np.mean(prbs, axis=0))
        leaderboard.append({"model": f"{fam} [seed-ensemble x3]", "validation": m})
        print(f"  [h={h}d val] {fam:14s} -> full={m['full_acc']:.4f} (ba={m['full_ba']:.4f}) | sel50={m['sel50_acc']:.4f} | MAE={m['mae_return']:.5f}", flush=True)

    # Select best overall model on validation (by sel50_acc, then full_ba, then -mae_return)
    best_entry = max(leaderboard, key=lambda r: (r["validation"]["sel50_acc"], r["validation"]["full_ba"], -r["validation"]["mae_return"]))
    best_name = best_entry["model"]
    print(f"[h={h}d WINNER] {best_name} -> {best_entry['validation']}", flush=True)

    dev = matured[matured[end_col] < AUDIT_START].copy()
    if best_name.startswith("PyTorch "):
        kind = "LSTM" if "LSTM" in best_name else "GRU"
        cp, _, _, state_dicts, scaler = fit_eval_seq(kind, dev, cal, F, y_col, epochs=12)
        X_te, _, _, idx_te = build_sequences(test, F, y_col, scaler, seq_len=20, fit=False)
        preds_all, probs_all = [], []
        for sd in state_dicts:
            net = DeepSeqNet(len(F), kind=kind, hidden=64)
            net.load_state_dict(sd)
            net.eval()
            with torch.no_grad():
                pr_l, pu_l = [], []
                for i in range(0, len(X_te), 2048):
                    pr, pu = net(torch.from_numpy(X_te[i:i + 2048]))
                    pr_l.append(pr.numpy())
                    pu_l.append(torch.sigmoid(pu).numpy())
            preds_all.append(np.concatenate(pr_l))
            probs_all.append(np.concatenate(pu_l))
        tp = np.mean(preds_all, axis=0)
        tprob = np.mean(probs_all, axis=0)
        te_y = test.loc[idx_te, y_col].to_numpy()
        cal_y = cal[y_col].iloc[-len(cp):].to_numpy()
        artifact = {"type": "pytorch_seq", "kind": kind, "state_dicts": state_dicts, "scaler": scaler, "features": list(F), "seq_len": 20, "hidden": 64}
    else:
        fam = best_name.replace(" [seed-ensemble x3]", "")
        ens = [make_tree_family(fam, s) for s in SEEDS]
        for rm, cm in ens:
            rm.fit(dev[F].fillna(0.0), dev[y_col])
            cm.fit(dev[F].fillna(0.0), (dev[y_col] > 0).astype(int))
        cp = np.mean([rm.predict(cal[F].fillna(0.0)) for rm, _ in ens], axis=0)
        tp = np.mean([rm.predict(test[F].fillna(0.0)) for rm, _ in ens], axis=0)
        tprob = np.mean([cm.predict_proba(test[F].fillna(0.0))[:, 1] for _, cm in ens], axis=0)
        te_y = test[y_col].to_numpy()
        cal_y = cal[y_col].to_numpy()
        artifact = {"type": "tree_ensemble", "family": fam, "ensemble": ens, "features": list(F)}

    resids = cal_y - cp
    lo_q, hi_q = np.quantile(resids, [0.05, 0.95])
    test_metrics = score_metrics(te_y, tp, tprob)
    cov = float(np.mean((te_y >= tp + lo_q) & (te_y <= tp + hi_q)))
    test_metrics["interval_coverage_90"] = round(cov, 4)
    print(f"[h={h}d UNTOUCHED TEST] {best_name} -> {test_metrics}", flush=True)

    return {
        "horizon": h,
        "winner_model": best_name,
        "leaderboard_validation": leaderboard,
        "test_metrics": test_metrics,
        "lo_q": float(lo_q),
        "hi_q": float(hi_q),
        "artifact": artifact,
    }


def main():
    t0 = time.time()
    panel = pd.read_csv(ROOT / "data/raw/kse100_panel.csv", parse_dates=["date"])
    df = bm.build_panel_features(panel)
    F = bm.FEAT_COLS

    res_40 = eval_horizon(df, F, 40)
    res_60 = eval_horizon(df, F, 60)

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    pt_path = models_dir / "v3_h40_h60_winners.pt"
    torch.save({"h40": res_40, "h60": res_60, "features": list(F)}, pt_path)
    print(f"[saved] {pt_path}", flush=True)

    out = {
        "runtime_seconds": round(time.time() - t0, 1),
        "h40": {k: v for k, v in res_40.items() if k != "artifact"},
        "h60": {k: v for k, v in res_60.items() if k != "artifact"},
    }
    out_path = ROOT / "results" / "v3_h40_h60_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
