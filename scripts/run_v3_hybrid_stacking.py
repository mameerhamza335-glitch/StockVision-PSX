"""StockVision PSX V3 — Hybrid Deep + Tree Stacking with Multi-Seed Sweep:
Tests ensemble sizes k in (1, 3, 5, 7, 10, 12, 15, 18) across ALL 7 diverse families:
  [PyTorch LSTM, PyTorch GRU, Random Forest, ExtraTrees, XGBoost, LightGBM, CatBoost]

Smart single-pass design:
  - Trains 18 seeds ONCE per family on TRAIN (with causal HMM features), storing per-seed
    predictions on Validation, Calibration, and Test.
  - Slices [:k] for k in (1, 3, 5, 7, 10, 12, 15, 18), fits Ridge (return) + LogisticRegression
    (direction) meta-learners on Validation, logs every k's Validation score, picks best k on
    Validation only, and evaluates ONCE on Untouched Test!
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer  # noqa: E402
from stockvision.models import evaluator as ev  # noqa: E402
from stockvision.reliability.gate import RollingCalibrator  # noqa: E402
import run_v3_no_compromise as nc  # noqa: E402

F = nc.F
SEED_POOL = (42, 123, 456, 789, 1024, 2025, 7, 99, 314, 512, 777, 888, 999, 1337, 2048, 3001, 4096, 5555)
SEED_SWEEP = (1, 3, 5, 7, 10, 12, 15, 18)


def seq_per_seed_predictions(kind: str, train: pd.DataFrame, val_df: pd.DataFrame, cal_df: pd.DataFrame, test_df: pd.DataFrame, epochs: int = 12):
    scaler = StandardScaler()
    X_tr, yr_tr, yu_tr, _ = nc.build_sequences(train, scaler, seq_len=20, fit_scaler=True)
    X_va, _, _, idx_va = nc.build_sequences(val_df, scaler, seq_len=20, fit_scaler=False)
    X_ca, _, _, idx_ca = nc.build_sequences(cal_df, scaler, seq_len=20, fit_scaler=False)
    X_te, _, _, idx_te = nc.build_sequences(test_df, scaler, seq_len=20, fit_scaler=False)

    def _pred_batched(net, X_arr):
        pr_l, pu_l = [], []
        with torch.no_grad():
            for i in range(0, len(X_arr), 2048):
                pr, pu = net(torch.from_numpy(X_arr[i:i + 2048]))
                pr_l.append(pr.numpy())
                pu_l.append(torch.sigmoid(pu).numpy())
        return np.concatenate(pr_l), np.concatenate(pu_l)

    va_r, va_c, ca_r, ca_c, te_r, te_c = [], [], [], [], [], []
    for seed in SEED_POOL:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = nc.DeepSeqNet(len(F), kind=kind, hidden=64)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        bce, l1 = nn.BCEWithLogitsLoss(), nn.L1Loss()
        loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(yr_tr), torch.from_numpy(yu_tr)),
                            batch_size=512, shuffle=True)
        net.train()
        for _ in range(epochs):
            for bx, br, bu in loader:
                opt.zero_grad()
                pr, pu = net(bx)
                (l1(pr, br) * 20.0 + bce(pu, bu)).backward()
                opt.step()
        net.eval()
        r1, c1 = _pred_batched(net, X_va); va_r.append(r1); va_c.append(c1)
        r2, c2 = _pred_batched(net, X_ca); ca_r.append(r2); ca_c.append(c2)
        r3, c3 = _pred_batched(net, X_te); te_r.append(r3); te_c.append(c3)

    return {
        "va_r": np.array(va_r), "va_c": np.array(va_c),
        "ca_r": np.array(ca_r), "ca_c": np.array(ca_c),
        "te_r": np.array(te_r), "te_c": np.array(te_c),
        "idx": (idx_va, idx_ca, idx_te),
    }


def tree_per_seed_predictions(fam: str, train: pd.DataFrame, val_s: pd.DataFrame, cal_s: pd.DataFrame, test_s: pd.DataFrame):
    va_r, va_c, ca_r, ca_c, te_r, te_c = [], [], [], [], [], []
    X_tr, yr_tr, yu_tr = train[F], train["target_return"], train["target_up"]
    for seed in SEED_POOL:
        reg, clf = nc.make_family(fam, seed)
        reg.fit(X_tr, yr_tr)
        clf.fit(X_tr, yu_tr)
        va_r.append(reg.predict(val_s[F])); va_c.append(clf.predict_proba(val_s[F])[:, 1])
        ca_r.append(reg.predict(cal_s[F])); ca_c.append(clf.predict_proba(cal_s[F])[:, 1])
        te_r.append(reg.predict(test_s[F])); te_c.append(clf.predict_proba(test_s[F])[:, 1])
    return {
        "va_r": np.array(va_r), "va_c": np.array(va_c),
        "ca_r": np.array(ca_r), "ca_c": np.array(ca_c),
        "te_r": np.array(te_r), "te_c": np.array(te_c),
    }


def main():
    t0 = time.time()
    raw_path = ROOT / "data" / "raw" / "kse100_panel.csv"
    print(f"[HYBRID SWEEP] Loading {raw_path}", flush=True)
    raw = pd.read_csv(raw_path, parse_dates=["date"])
    for c in ["open", "high", "low", "close", "adj_close", "volume"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw[(raw["close"] > 0) & (raw["adj_close"] > 0) & (raw["open"] > 0)].copy()

    panel = FeatureEngineer().build_panel(raw)
    splits = ChronologicalSplitter((0.60, 0.15, 0.05, 0.20)).split(panel)
    train, val, cal = splits["train"].copy(), splits["validation"].copy(), splits["calibration"].copy()
    test = splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
    nc.add_hmm_features(train, val, cal, test)

    all_preds = {}
    print("[HYBRID SWEEP] Training 18 seeds for PyTorch LSTM & GRU...", flush=True)
    all_preds["PyTorch LSTM"] = seq_per_seed_predictions("LSTM", train, val, cal, test, epochs=12)
    idx_va, idx_ca, idx_te = all_preds["PyTorch LSTM"]["idx"]
    all_preds["PyTorch GRU"] = seq_per_seed_predictions("GRU", train, val, cal, test, epochs=12)

    val_s = val.loc[idx_va]
    cal_s = cal.loc[idx_ca]
    test_s = test.loc[idx_te]

    tree_families = ["Random Forest", "ExtraTrees", "XGBoost", "LightGBM", "CatBoost"]
    for fam in tree_families:
        print(f"  [fitting 18 seeds] {fam}...", flush=True)
        all_preds[fam] = tree_per_seed_predictions(fam, train, val_s, cal_s, test_s)

    model_names = ["PyTorch LSTM", "PyTorch GRU"] + tree_families
    y_va_ret = val_s["target_return"].to_numpy()
    y_va_up = (y_va_ret > 0).astype(int)
    pers_va_mae = float(np.mean(np.abs(y_va_ret)))

    sweep_results = []
    best_k, best_score = 3, (-1.0, 1e9)
    best_meta = None

    for k in SEED_SWEEP:
        X_va_r = np.column_stack([all_preds[m]["va_r"][:k].mean(axis=0) for m in model_names])
        X_va_c = np.column_stack([all_preds[m]["va_c"][:k].mean(axis=0) for m in model_names])
        meta_reg = Ridge(alpha=10.0).fit(X_va_r, y_va_ret)
        meta_clf = LogisticRegression(C=1.0, max_iter=500).fit(X_va_c, y_va_up)

        vp = meta_reg.predict(X_va_r)
        vprob = meta_clf.predict_proba(X_va_c)[:, 1]
        mae = float(np.mean(np.abs(y_va_ret - vp)))
        acc = float(accuracy_score(y_va_up, (vprob > 0.5).astype(int)))
        ba = float(balanced_accuracy_score(y_va_up, (vprob > 0.5).astype(int)))
        skill = 1.0 - mae / pers_va_mae
        row = {"k_seeds": k, "val_mae": round(mae, 5), "val_skill": round(skill, 4), "val_clf_acc": round(acc, 4), "val_bal_acc": round(ba, 4)}
        sweep_results.append(row)
        print(f"  [sweep k={k:2d}] val_MAE={mae:.5f} skill={skill:+.4f} clfAcc={acc:.4f} balAcc={ba:.4f}", flush=True)
        if (ba, -mae) > best_score:
            best_score = (ba, -mae)
            best_k = k
            best_meta = (meta_reg, meta_clf)

    # Evaluate winning k ONCE on untouched Test
    meta_reg, meta_clf = best_meta
    X_ca_r = np.column_stack([all_preds[m]["ca_r"][:best_k].mean(axis=0) for m in model_names])
    X_te_r = np.column_stack([all_preds[m]["te_r"][:best_k].mean(axis=0) for m in model_names])
    X_te_c = np.column_stack([all_preds[m]["te_c"][:best_k].mean(axis=0) for m in model_names])

    cal_pred = meta_reg.predict(X_ca_r)
    calibrator = RollingCalibrator(0.90, 500).fit(cal_s["target_return"].to_numpy() - cal_pred)
    test_pred = meta_reg.predict(X_te_r)
    test_prob = meta_clf.predict_proba(X_te_c)[:, 1]

    y_te_ret = test_s["target_return"].to_numpy()
    up_true = (y_te_ret > 0).astype(int)
    test_metrics = ev.regression_metrics(y_te_ret, test_pred, test_s["adj_close"], test_s["adj_close"] * np.exp(y_te_ret))
    test_metrics.update(ev.direction_metrics(y_te_ret, test_pred, test_prob))
    test_metrics["direction_accuracy_classifier"] = float(accuracy_score(up_true, (test_prob > 0.5).astype(int)))
    test_metrics["balanced_accuracy_classifier"] = float(balanced_accuracy_score(up_true, (test_prob > 0.5).astype(int)))
    pers_test = ev.regression_metrics(y_te_ret, np.zeros(len(y_te_ret)))
    test_metrics["skill_vs_persistence"] = ev.skill_vs_persistence(test_metrics["mae_return"], pers_test["mae_return"])

    lows, highs = [], []
    for p in test_pred:
        lo, hi, _ = calibrator.interval(float(p))
        lows.append(lo); highs.append(hi)
    test_metrics.update(ev.interval_metrics(y_te_ret, lows, highs))

    conf = np.abs(test_prob - 0.5)
    m50 = conf >= np.quantile(conf, 0.50)
    test_metrics["h1_top50_selective_acc"] = float(accuracy_score(up_true[m50], (test_prob[m50] > 0.5).astype(int)))
    test_metrics["h1_top50_selective_ba"] = float(balanced_accuracy_score(up_true[m50], (test_prob[m50] > 0.5).astype(int)))

    out = {
        "version": "v3_hybrid_deep_plus_tree_seed_sweep",
        "runtime_seconds": round(time.time() - t0, 1),
        "best_k_seeds": best_k,
        "seed_sweep_validation": sweep_results,
        "meta_regressor_weights": {n: round(float(w), 4) for n, w in zip(model_names, meta_reg.coef_)},
        "meta_classifier_weights": {n: round(float(w), 4) for n, w in zip(model_names, meta_clf.coef_[0])},
        "test_metrics": test_metrics,
    }
    out_path = ROOT / "results" / "v3_hybrid_stacking_results.json"
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\n===== HYBRID STACKING SEED SWEEP WINNER: k={best_k} seeds =====", flush=True)
    print(json.dumps(test_metrics, indent=2), flush=True)
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
