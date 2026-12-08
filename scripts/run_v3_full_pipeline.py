"""StockVision PSX V3 — Full 94-Stock Protocol across ALL Model Families:
  Persistence, AR(5)/ARIMA-style, Random Forest, ExtraTrees, XGBoost, LightGBM,
  CatBoost, Stacking (RF+ET+XGB+LGBM), PyTorch LSTM, and PyTorch GRU,
  with SeedEnsembles (42, 123, 456), Shrinkage, and Conformal Calibration.

Zero leakage: ChronologicalSplitter (60/15/5/20 purged by target_date).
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
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer  # noqa: E402
from stockvision.models import evaluator as ev  # noqa: E402
from stockvision.reliability.gate import RollingCalibrator  # noqa: E402

F = FeatureEngineer.FEATURES
SEEDS = (42, 123, 456)


class SoftVotingClf:
    def __init__(self, members):
        self.members = [m for _, m in members]
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        for m in self.members:
            m.fit(X, y)
        return self

    def predict_proba(self, X):
        ps = [m.predict_proba(X)[:, 1] for m in self.members]
        up = np.mean(ps, axis=0)
        return np.column_stack([1.0 - up, up])


class SeqNet(nn.Module):
    def __init__(self, n_feat: int, kind: str = "LSTM", hidden: int = 48):
        super().__init__()
        cls = nn.LSTM if kind == "LSTM" else nn.GRU
        self.rnn = cls(n_feat, hidden, num_layers=1, batch_first=True)
        self.head_ret = nn.Linear(hidden, 1)
        self.head_up = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        h = out[:, -1, :]
        return self.head_ret(h).squeeze(-1), self.head_up(h).squeeze(-1)


def build_sequences(df: pd.DataFrame, scaler: StandardScaler, seq_len: int = 20, fit_scaler: bool = False):
    X_raw = df[F].to_numpy(dtype=float)
    X_scaled = scaler.fit_transform(X_raw) if fit_scaler else scaler.transform(X_raw)
    df_s = df[["symbol", "date", "target_return", "target_up"]].copy()
    seqs, y_ret, y_up, row_idx = [], [], [], []
    # Map scaled features back to row indices per symbol
    idx_map = {idx: pos for pos, idx in enumerate(df.index)}
    for _, g in df_s.groupby("symbol", sort=False):
        g = g.sort_values("date")
        pos_list = [idx_map[i] for i in g.index]
        if len(pos_list) <= seq_len:
            continue
        arr = X_scaled[pos_list]
        rets = g["target_return"].to_numpy(dtype=float)
        ups = g["target_up"].to_numpy(dtype=float)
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


def eval_seq_model(kind: str, train: pd.DataFrame, val: pd.DataFrame, seed: int = 42, epochs: int = 6):
    torch.manual_seed(seed)
    np.random.seed(seed)
    scaler = StandardScaler()
    X_tr, yr_tr, yu_tr, _ = build_sequences(train, scaler, seq_len=20, fit_scaler=True)
    X_va, yr_va, yu_va, idx_va = build_sequences(val, scaler, seq_len=20, fit_scaler=False)

    net = SeqNet(len(F), kind=kind, hidden=48)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()

    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(yr_tr), torch.from_numpy(yu_tr)),
                        batch_size=1024, shuffle=True)
    net.train()
    for _ in range(epochs):
        for bx, br, bu in loader:
            opt.zero_grad()
            pr, pu = net(bx)
            loss = l1(pr, br) * 20.0 + bce(pu, bu)
            loss.backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        pr_list, pu_list = [], []
        for i in range(0, len(X_va), 2048):
            pr, pu = net(torch.from_numpy(X_va[i:i + 2048]))
            pr_list.append(pr.numpy())
            pu_list.append(torch.sigmoid(pu).numpy())
    vp = np.concatenate(pr_list)
    vprob = np.concatenate(pu_list)
    val_sub = val.loc[idx_va]
    vm = ev.regression_metrics(val_sub["target_return"], vp, val_sub["adj_close"], val_sub["adj_close"] * np.exp(val_sub["target_return"]))
    vm.update(ev.direction_metrics(val_sub["target_return"], vp, vprob))
    vm["direction_accuracy_classifier"] = float(accuracy_score((val_sub["target_return"] > 0).astype(int), (vprob > 0.5).astype(int)))
    vm["balanced_accuracy_classifier"] = float(balanced_accuracy_score((val_sub["target_return"] > 0).astype(int), (vprob > 0.5).astype(int)))
    return vm


def eval_arima_ar5(train: pd.DataFrame, val: pd.DataFrame):
    """Fast pooled AR(5) linear time-series baseline (ARIMA(5,0,0) equivalent)."""
    lags = ["ret_1", "ret_2", "ret_3", "ret_5"]
    reg = Ridge(alpha=10.0).fit(train[lags], train["target_return"])
    vp = reg.predict(val[lags])
    vm = ev.regression_metrics(val["target_return"], vp, val["adj_close"], val["adj_close"] * np.exp(val["target_return"]))
    vm.update(ev.direction_metrics(val["target_return"], vp))
    vm["direction_accuracy_classifier"] = vm["direction_accuracy"]
    vm["balanced_accuracy_classifier"] = vm["balanced_accuracy"]
    return vm


def make_family(name: str, seed: int):
    if name == "Random Forest":
        return (
            RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_leaf=20, n_jobs=-1, random_state=seed),
            RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=20, n_jobs=-1, random_state=seed),
        )
    if name == "ExtraTrees":
        return (
            ExtraTreesRegressor(n_estimators=200, max_depth=10, min_samples_leaf=20, n_jobs=-1, random_state=seed),
            ExtraTreesClassifier(n_estimators=200, max_depth=10, min_samples_leaf=20, n_jobs=-1, random_state=seed),
        )
    if name == "XGBoost":
        return (
            XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, n_jobs=-1, random_state=seed),
            XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, n_jobs=-1, random_state=seed, eval_metric="logloss"),
        )
    if name == "LightGBM":
        return (
            LGBMRegressor(n_estimators=300, num_leaves=23, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, n_jobs=-1, random_state=seed, verbose=-1),
            LGBMClassifier(n_estimators=300, num_leaves=23, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, n_jobs=-1, random_state=seed, verbose=-1),
        )
    if name == "CatBoost":
        return (
            CatBoostRegressor(iterations=400, depth=6, learning_rate=0.03, random_seed=seed, verbose=0, thread_count=-1),
            CatBoostClassifier(iterations=400, depth=6, learning_rate=0.03, random_seed=seed, verbose=0, thread_count=-1),
        )
    if name == "Stacking (RF+ET+XGB+LGBM)":
        reg_members = [
            ("rf", RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=20, n_jobs=-1, random_state=seed)),
            ("et", ExtraTreesRegressor(n_estimators=150, max_depth=10, min_samples_leaf=20, n_jobs=-1, random_state=seed)),
            ("xgb", XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, n_jobs=-1, random_state=seed)),
            ("lgbm", LGBMRegressor(n_estimators=250, num_leaves=23, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, n_jobs=-1, random_state=seed, verbose=-1)),
        ]
        clf_members = [
            ("rf", RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=20, n_jobs=-1, random_state=seed)),
            ("et", ExtraTreesClassifier(n_estimators=150, max_depth=10, min_samples_leaf=20, n_jobs=-1, random_state=seed)),
            ("xgb", XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, n_jobs=-1, random_state=seed, eval_metric="logloss")),
            ("lgbm", LGBMClassifier(n_estimators=250, num_leaves=23, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, n_jobs=-1, random_state=seed, verbose=-1)),
        ]
        return (
            StackingRegressor(reg_members, final_estimator=Ridge(alpha=10.0), cv=3, passthrough=False, n_jobs=1),
            SoftVotingClf(clf_members),
        )
    raise ValueError(name)


def fit_seed_ensemble(name: str, X, y_ret, y_up):
    models = []
    for s in SEEDS:
        reg, clf = make_family(name, s)
        reg.fit(X, y_ret)
        clf.fit(X, y_up)
        models.append((reg, clf))
    return models


def predict_seed_ensemble(models, X):
    pred = np.mean([r.predict(X) for r, _ in models], axis=0)
    prob = np.mean([c.predict_proba(X)[:, 1] for _, c in models], axis=0)
    return pred, prob


def main():
    t0 = time.time()
    raw_path = ROOT / "data" / "raw" / "kse100_panel.csv"
    print(f"[V3] Loading full KSE-100 panel: {raw_path}", flush=True)
    raw = pd.read_csv(raw_path, parse_dates=["date"])
    for c in ["open", "high", "low", "close", "adj_close", "volume"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw[(raw["close"] > 0) & (raw["adj_close"] > 0) & (raw["open"] > 0)].copy()

    fe = FeatureEngineer()
    panel = fe.build_panel(raw)
    splits = ChronologicalSplitter((0.60, 0.15, 0.05, 0.20)).split(panel)
    train, val, cal = splits["train"], splits["validation"], splits["calibration"]
    test = splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
    print(f"[V3] Splits -> train={len(train)}, val={len(val)}, cal={len(cal)}, test={len(test)}", flush=True)

    X_tr, y_ret_tr, y_up_tr = train[F], train["target_return"], train["target_up"]
    X_va, y_ret_va = val[F], val["target_return"]
    y_up_va = (y_ret_va > 0).astype(int)

    pers_val = ev.regression_metrics(y_ret_va, np.zeros(len(val)))
    leaderboard = [{"model": "Persistence (baseline)", "validation": {**pers_val, "skill_vs_persistence": 0.0}}]

    # 1. ARIMA / AR(5)
    t_ar = time.time()
    vm_ar = eval_arima_ar5(train, val)
    vm_ar["skill_vs_persistence"] = ev.skill_vs_persistence(vm_ar["mae_return"], pers_val["mae_return"])
    vm_ar["fit_seconds"] = round(time.time() - t_ar, 1)
    leaderboard.append({"model": "ARIMA / AR(5) baseline", "validation": vm_ar})
    print(f"  [val] {'ARIMA / AR(5)':28s} MAE={vm_ar['mae_return']:.5f} skill={vm_ar['skill_vs_persistence']:+.4f} clfAcc={vm_ar['direction_accuracy_classifier']:.3f} balAcc={vm_ar['balanced_accuracy_classifier']:.3f} ({vm_ar['fit_seconds']}s)", flush=True)

    # 2. PyTorch LSTM & GRU
    for seq_kind in ("LSTM", "GRU"):
        ts = time.time()
        print(f"  [fitting] PyTorch {seq_kind} (seq_len=20)...", flush=True)
        vm_s = eval_seq_model(seq_kind, train, val, seed=42, epochs=5)
        vm_s["skill_vs_persistence"] = ev.skill_vs_persistence(vm_s["mae_return"], pers_val["mae_return"])
        vm_s["fit_seconds"] = round(time.time() - ts, 1)
        leaderboard.append({"model": f"PyTorch {seq_kind} (seq=20)", "validation": vm_s})
        print(f"  [val] {('PyTorch ' + seq_kind):28s} MAE={vm_s['mae_return']:.5f} skill={vm_s['skill_vs_persistence']:+.4f} clfAcc={vm_s['direction_accuracy_classifier']:.3f} balAcc={vm_s['balanced_accuracy_classifier']:.3f} ({vm_s['fit_seconds']}s)", flush=True)

    # 3. Tree & Stacking Seed Ensembles
    families = [
        "Random Forest",
        "ExtraTrees",
        "XGBoost",
        "LightGBM",
        "CatBoost",
        "Stacking (RF+ET+XGB+LGBM)",
    ]

    val_preds = {}
    for fam in families:
        tf = time.time()
        print(f"  [fitting] {fam} [seed-ensemble x3]...", flush=True)
        ens = fit_seed_ensemble(fam, X_tr, y_ret_tr, y_up_tr)
        vp, vprob = predict_seed_ensemble(ens, X_va)
        vm = ev.regression_metrics(y_ret_va, vp, val["adj_close"], val["adj_close"] * np.exp(y_ret_va))
        vm.update(ev.direction_metrics(y_ret_va, vp, vprob))
        vm["direction_accuracy_classifier"] = float(accuracy_score(y_up_va, (vprob > 0.5).astype(int)))
        vm["balanced_accuracy_classifier"] = float(balanced_accuracy_score(y_up_va, (vprob > 0.5).astype(int)))
        vm["skill_vs_persistence"] = ev.skill_vs_persistence(vm["mae_return"], pers_val["mae_return"])
        vm["fit_seconds"] = round(time.time() - tf, 1)
        leaderboard.append({"model": f"{fam} [seed-ensemble x3]", "validation": vm})
        val_preds[fam] = (vp, vprob)
        print(
            f"  [val] {fam:28s} MAE={vm['mae_return']:.5f} skill={vm['skill_vs_persistence']:+.4f} "
            f"clfAcc={vm['direction_accuracy_classifier']:.3f} balAcc={vm['balanced_accuracy_classifier']:.3f} ({vm['fit_seconds']}s)",
            flush=True,
        )

    best_fam = max(families, key=lambda f: (
        next(r["validation"]["balanced_accuracy_classifier"] for r in leaderboard if r["model"].startswith(f)),
        -next(r["validation"]["mae_return"] for r in leaderboard if r["model"].startswith(f)),
    ))
    best_mae_fam = min(families, key=lambda f: next(r["validation"]["mae_return"] for r in leaderboard if r["model"].startswith(f)))

    best_factor, best_shrunk_mae = 1.0, next(r["validation"]["mae_return"] for r in leaderboard if r["model"].startswith(best_mae_fam))
    for factor in (0.25, 0.5, 0.75, 1.0):
        m = ev.regression_metrics(y_ret_va, factor * val_preds[best_mae_fam][0])
        if m["mae_return"] < best_shrunk_mae:
            best_shrunk_mae = m["mae_return"]
            best_factor = factor

    winner_label = f"{best_fam} [seed-ensemble x3] (reg: {best_mae_fam} x{best_factor})"
    print(f"[selection] Best Direction: {best_fam} | Best Reg: {best_mae_fam} x{best_factor} (MAE={best_shrunk_mae:.5f})", flush=True)

    # Refit winner(s) on train + validation
    dev = pd.concat([train, val], ignore_index=True)
    X_dev, y_ret_dev, y_up_dev = dev[F], dev["target_return"], dev["target_up"]
    clf_ens = fit_seed_ensemble(best_fam, X_dev, y_ret_dev, y_up_dev)
    reg_ens = clf_ens if best_mae_fam == best_fam else fit_seed_ensemble(best_mae_fam, X_dev, y_ret_dev, y_up_dev)

    cal_pred = best_factor * predict_seed_ensemble(reg_ens, cal[F])[0]
    calibrator = RollingCalibrator(0.90, 500).fit(cal["target_return"] - cal_pred)

    # Evaluate ONCE on untouched test
    test_pred = best_factor * predict_seed_ensemble(reg_ens, test[F])[0]
    test_prob = predict_seed_ensemble(clf_ens, test[F])[1]

    up_true = (test["target_return"] > 0).astype(int)
    test_metrics = ev.regression_metrics(test["target_return"], test_pred, test["adj_close"], test["adj_close"] * np.exp(test["target_return"]))
    test_metrics.update(ev.direction_metrics(test["target_return"], test_pred, test_prob))
    test_metrics["direction_accuracy_classifier"] = float(accuracy_score(up_true, (test_prob > 0.5).astype(int)))
    test_metrics["balanced_accuracy_classifier"] = float(balanced_accuracy_score(up_true, (test_prob > 0.5).astype(int)))

    pers_test = ev.regression_metrics(test["target_return"], np.zeros(len(test)))
    test_metrics["skill_vs_persistence"] = ev.skill_vs_persistence(test_metrics["mae_return"], pers_test["mae_return"])

    lows, highs = [], []
    for p in test_pred:
        lo, hi, _ = calibrator.interval(float(p))
        lows.append(lo); highs.append(hi)
    test_metrics.update(ev.interval_metrics(test["target_return"], lows, highs))

    conf = np.abs(test_prob - 0.5)
    m50 = conf >= np.quantile(conf, 0.50)
    test_metrics["h1_top50_selective_acc"] = float(accuracy_score(up_true[m50], (test_prob[m50] > 0.5).astype(int)))
    test_metrics["h1_top50_selective_ba"] = float(balanced_accuracy_score(up_true[m50], (test_prob[m50] > 0.5).astype(int)))

    per_symbol = []
    for sym, g in test.groupby("symbol"):
        pos = test.index.get_indexer(g.index)
        pm = ev.regression_metrics(g["target_return"], test_pred[pos])
        pm.update(ev.direction_metrics(g["target_return"], test_pred[pos], test_prob[pos]))
        pm["direction_accuracy_classifier"] = float(accuracy_score((g["target_return"] > 0).astype(int), (test_prob[pos] > 0.5).astype(int)))
        pp = ev.regression_metrics(g["target_return"], np.zeros(len(g)))
        pm["skill_vs_persistence"] = ev.skill_vs_persistence(pm["mae_return"], pp["mae_return"])
        per_symbol.append({"symbol": sym, **pm})

    old_exp_path = ROOT / "results" / "experiment_results.json"
    old_tm = json.loads(old_exp_path.read_text()).get("test_metrics", {}) if old_exp_path.exists() else {}

    v3_out = {
        "version": "v3_full_94_stocks_all_families",
        "runtime_seconds": round(time.time() - t0, 1),
        "n_symbols": int(panel["symbol"].nunique()),
        "total_panel_rows": int(len(panel)),
        "split_cutoffs": splits["_cutoffs"],
        "winner_model": winner_label,
        "leaderboard_validation": leaderboard,
        "test_metrics": test_metrics,
        "persistence_test_mae": pers_test["mae_return"],
        "per_symbol_test": per_symbol,
        "comparison_vs_old_12_stocks": {
            "old_12_stocks_n_test": old_tm.get("n"),
            "old_12_stocks_clf_acc": old_tm.get("direction_accuracy_classifier"),
            "old_12_stocks_bal_acc": old_tm.get("balanced_accuracy_classifier"),
            "old_12_stocks_mae_return": old_tm.get("mae_return"),
            "v3_94_stocks_n_test": test_metrics["n"],
            "v3_94_stocks_clf_acc": round(test_metrics["direction_accuracy_classifier"], 4),
            "v3_94_stocks_bal_acc": round(test_metrics["balanced_accuracy_classifier"], 4),
            "v3_94_stocks_top50_acc": round(test_metrics["h1_top50_selective_acc"], 4),
            "v3_94_stocks_mae_return": round(test_metrics["mae_return"], 5),
        },
    }

    out_path = ROOT / "results" / "v3_experiment_results.json"
    out_path.write_text(json.dumps(v3_out, indent=2, default=str), encoding="utf-8")
    print("\n===== V3 FULL ALL-FAMILIES TEST RESULTS =====", flush=True)
    print(json.dumps(v3_out["comparison_vs_old_12_stocks"], indent=2), flush=True)
    print(f"90% Conformal Interval Coverage: {test_metrics['interval_coverage']:.3f} (width={test_metrics['mean_interval_width']:.4f})", flush=True)
    print(f"Total runtime: {v3_out['runtime_seconds']}s | [saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
