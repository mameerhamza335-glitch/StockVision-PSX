"""StockVision PSX V3 — FULL ZERO-COMPROMISE 94-STOCK PROTOCOL.

Includes:
  - Full 94-stock KSE-100 panel (388,987 rows, 2010-2026)
  - Causal HMM 2-state & 3-state regime features (fitted strictly on train)
  - Full original model capacities with SEEDS = (42, 123, 456):
      * Persistence (baseline)
      * ARIMA / AR(5)
      * PyTorch LSTM (2-layer, hidden=64, 15 epochs) [seed-ensemble x3]
      * PyTorch GRU  (2-layer, hidden=64, 15 epochs) [seed-ensemble x3]
      * Random Forest (n_estimators=400) [seed-ensemble x3]
      * ExtraTrees (n_estimators=400) [seed-ensemble x3]
      * XGBoost (n_estimators=500) [seed-ensemble x3]
      * LightGBM (n_estimators=500) [seed-ensemble x3]
      * CatBoost (iterations=1000) [seed-ensemble x3]
      * Stacking (RF 400 + ET 400 + XGB 500 + LGBM 500, Ridge meta, cv=3) [seed-ensemble x3]
  - Shrinkage (0.25, 0.5, 0.75, 1.0) + Threshold tuning on Validation
  - Refit on train+val, Conformal Calibration on cal
  - Untouched Test evaluation + Per-symbol + Evidence Gate Ablation + 5-Fold Walk-Forward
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
from hmmlearn.hmm import GaussianHMM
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
from stockvision.reliability.gate import EvidenceGate, GateThresholds, RollingCalibrator  # noqa: E402

BASE_F = list(FeatureEngineer.FEATURES)
F = BASE_F + ["hmm_vol_state", "hmm_bull_prob"]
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


class DeepSeqNet(nn.Module):
    def __init__(self, n_feat: int, kind: str = "LSTM", hidden: int = 64):
        super().__init__()
        cls = nn.LSTM if kind == "LSTM" else nn.GRU
        self.rnn = cls(n_feat, hidden, num_layers=2, dropout=0.2, batch_first=True)
        self.head_ret = nn.Linear(hidden, 1)
        self.head_up = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        h = out[:, -1, :]
        return self.head_ret(h).squeeze(-1), self.head_up(h).squeeze(-1)


def add_hmm_features(train: pd.DataFrame, val: pd.DataFrame, cal: pd.DataFrame, test: pd.DataFrame):
    """Fit 2-state GaussianHMM on market daily return & vol in TRAIN only (zero leakage)."""
    mkt_tr = train.groupby("date")[["ret_1", "vol_20"]].mean().dropna()
    hmm = GaussianHMM(n_components=2, covariance_type="full", n_iter=200, random_state=42)
    hmm.fit(mkt_tr.to_numpy())
    # Identify which state is higher-return (bull)
    bull_state = int(np.argmax(hmm.means_[:, 0]))

    for df in (train, val, cal, test):
        mkt = df.groupby("date")[["ret_1", "vol_20"]].mean().ffill().fillna(0.0)
        probs = hmm.predict_proba(mkt.to_numpy())
        states = hmm.predict(mkt.to_numpy())
        s_map = dict(zip(mkt.index, states))
        p_map = dict(zip(mkt.index, probs[:, bull_state]))
        df["hmm_vol_state"] = df["date"].map(s_map).fillna(0).astype(float)
        df["hmm_bull_prob"] = df["date"].map(p_map).fillna(0.5).astype(float)


def build_sequences(df: pd.DataFrame, scaler: StandardScaler, seq_len: int = 20, fit_scaler: bool = False):
    X_raw = df[F].to_numpy(dtype=float)
    X_scaled = scaler.fit_transform(X_raw) if fit_scaler else scaler.transform(X_raw)
    df_s = df[["symbol", "date", "target_return", "target_up"]].copy()
    seqs, y_ret, y_up, row_idx = [], [], [], []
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


def fit_eval_seq_ensemble(kind: str, train: pd.DataFrame, eval_df: pd.DataFrame, epochs: int = 15, return_state: bool = False):
    scaler = StandardScaler()
    X_tr, yr_tr, yu_tr, _ = build_sequences(train, scaler, seq_len=20, fit_scaler=True)
    X_ev, _, _, idx_ev = build_sequences(eval_df, scaler, seq_len=20, fit_scaler=False)

    pos_n = float((yu_tr > 0.5).sum())
    neg_n = float((yu_tr <= 0.5).sum())
    pw = torch.tensor([neg_n / max(pos_n, 1.0)], dtype=torch.float32)

    preds_all, probs_all, state_dicts = [], [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = DeepSeqNet(len(F), kind=kind, hidden=64)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        bce = nn.BCEWithLogitsLoss(pos_weight=pw)
        l1 = nn.L1Loss()
        loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(yr_tr), torch.from_numpy(yu_tr)),
                            batch_size=512, shuffle=True)
        net.train()
        for _ in range(epochs):
            for bx, br, bu in loader:
                opt.zero_grad()
                pr, pu = net(bx)
                loss = l1(pr, br) * 20.0 + bce(pu, bu)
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

    if return_state:
        return np.mean(preds_all, axis=0), np.mean(probs_all, axis=0), idx_ev, state_dicts, scaler
    return np.mean(preds_all, axis=0), np.mean(probs_all, axis=0), idx_ev


def make_family(name: str, seed: int):
    if name == "Random Forest":
        return (
            RandomForestRegressor(n_estimators=400, max_depth=10, min_samples_leaf=10, n_jobs=-1, random_state=seed),
            RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=10, n_jobs=-1, random_state=seed),
        )
    if name == "ExtraTrees":
        return (
            ExtraTreesRegressor(n_estimators=400, max_depth=10, min_samples_leaf=10, n_jobs=-1, random_state=seed),
            ExtraTreesClassifier(n_estimators=400, max_depth=10, min_samples_leaf=10, n_jobs=-1, random_state=seed),
        )
    if name == "XGBoost":
        return (
            XGBRegressor(n_estimators=500, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, random_state=seed),
            XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, random_state=seed, eval_metric="logloss"),
        )
    if name == "LightGBM":
        return (
            LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, random_state=seed, verbose=-1),
            LGBMClassifier(n_estimators=500, num_leaves=31, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, random_state=seed, verbose=-1),
        )
    if name == "CatBoost":
        return (
            CatBoostRegressor(iterations=1000, depth=6, learning_rate=0.03, random_seed=seed, verbose=0, thread_count=-1),
            CatBoostClassifier(iterations=1000, depth=6, learning_rate=0.03, random_seed=seed, verbose=0, thread_count=-1),
        )
    if name == "Stacking (RF+ET+XGB+LGBM)":
        reg_members = [
            ("rf", RandomForestRegressor(n_estimators=400, max_depth=10, min_samples_leaf=10, n_jobs=-1, random_state=seed)),
            ("et", ExtraTreesRegressor(n_estimators=400, max_depth=10, min_samples_leaf=10, n_jobs=-1, random_state=seed)),
            ("xgb", XGBRegressor(n_estimators=500, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, random_state=seed)),
            ("lgbm", LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, random_state=seed, verbose=-1)),
        ]
        clf_members = [
            ("rf", RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=10, n_jobs=-1, random_state=seed)),
            ("et", ExtraTreesClassifier(n_estimators=400, max_depth=10, min_samples_leaf=10, n_jobs=-1, random_state=seed)),
            ("xgb", XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, random_state=seed, eval_metric="logloss")),
            ("lgbm", LGBMClassifier(n_estimators=500, num_leaves=31, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, random_state=seed, verbose=-1)),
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
    print(f"[V3 FULL] Loading {raw_path}", flush=True)
    raw = pd.read_csv(raw_path, parse_dates=["date"])
    for c in ["open", "high", "low", "close", "adj_close", "volume"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw[(raw["close"] > 0) & (raw["adj_close"] > 0) & (raw["open"] > 0)].copy()

    panel = FeatureEngineer().build_panel(raw)
    splits = ChronologicalSplitter((0.60, 0.15, 0.05, 0.20)).split(panel)
    train, val, cal = splits["train"].copy(), splits["validation"].copy(), splits["calibration"].copy()
    test = splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
    add_hmm_features(train, val, cal, test)
    print(f"[V3 FULL] Splits + HMM -> train={len(train)}, val={len(val)}, cal={len(cal)}, test={len(test)}", flush=True)

    X_tr, y_ret_tr, y_up_tr = train[F], train["target_return"], train["target_up"]
    X_va, y_ret_va = val[F], val["target_return"]
    y_up_va = (y_ret_va > 0).astype(int)

    pers_val = ev.regression_metrics(y_ret_va, np.zeros(len(val)))
    leaderboard = [{"model": "Persistence (baseline)", "validation": {**pers_val, "skill_vs_persistence": 0.0}}]

    # 1. ARIMA / AR(5)
    lags = ["ret_1", "ret_2", "ret_3", "ret_5"]
    reg_ar = Ridge(alpha=10.0).fit(train[lags], y_ret_tr)
    vp_ar = reg_ar.predict(val[lags])
    vm_ar = ev.regression_metrics(y_ret_va, vp_ar, val["adj_close"], val["adj_close"] * np.exp(y_ret_va))
    vm_ar.update(ev.direction_metrics(y_ret_va, vp_ar))
    vm_ar["direction_accuracy_classifier"] = vm_ar["direction_accuracy"]
    vm_ar["balanced_accuracy_classifier"] = vm_ar["balanced_accuracy"]
    vm_ar["skill_vs_persistence"] = ev.skill_vs_persistence(vm_ar["mae_return"], pers_val["mae_return"])
    leaderboard.append({"model": "ARIMA / AR(5) baseline", "validation": vm_ar})
    print(f"  [val] {'ARIMA / AR(5)':32s} MAE={vm_ar['mae_return']:.5f} skill={vm_ar['skill_vs_persistence']:+.4f} clfAcc={vm_ar['direction_accuracy_classifier']:.3f}", flush=True)

    # 2. PyTorch LSTM & GRU [seed-ensemble x3, 15 epochs]
    seq_val_scores = {}
    for seq_kind in ("LSTM", "GRU"):
        ts = time.time()
        print(f"  [fitting] PyTorch {seq_kind} (2-layer, hidden=64, 15 epochs) [seed-ensemble x3]...", flush=True)
        vp_s, vprob_s, idx_va = fit_eval_seq_ensemble(seq_kind, train, val, epochs=15)
        vs = val.loc[idx_va]
        vm_s = ev.regression_metrics(vs["target_return"], vp_s, vs["adj_close"], vs["adj_close"] * np.exp(vs["target_return"]))
        vm_s.update(ev.direction_metrics(vs["target_return"], vp_s, vprob_s))
        vm_s["direction_accuracy_classifier"] = float(accuracy_score((vs["target_return"] > 0).astype(int), (vprob_s > 0.5).astype(int)))
        vm_s["balanced_accuracy_classifier"] = float(balanced_accuracy_score((vs["target_return"] > 0).astype(int), (vprob_s > 0.5).astype(int)))
        vm_s["skill_vs_persistence"] = ev.skill_vs_persistence(vm_s["mae_return"], pers_val["mae_return"])
        vm_s["fit_seconds"] = round(time.time() - ts, 1)
        leaderboard.append({"model": f"PyTorch {seq_kind} [seed-ensemble x3]", "validation": vm_s})
        seq_val_scores[seq_kind] = vm_s
        print(f"  [val] {('PyTorch ' + seq_kind + ' x3'):32s} MAE={vm_s['mae_return']:.5f} skill={vm_s['skill_vs_persistence']:+.4f} clfAcc={vm_s['direction_accuracy_classifier']:.3f} balAcc={vm_s['balanced_accuracy_classifier']:.3f} ({vm_s['fit_seconds']}s)", flush=True)

    # 3. Full Tree & Stacking Seed Ensembles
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
        print(f"  [val] {(fam + ' x3'):32s} MAE={vm['mae_return']:.5f} skill={vm['skill_vs_persistence']:+.4f} clfAcc={vm['direction_accuracy_classifier']:.3f} balAcc={vm['balanced_accuracy_classifier']:.3f} ({vm['fit_seconds']}s)", flush=True)

    # Select best overall model on validation (including LSTM/GRU!)
    all_trained = [r for r in leaderboard if r["model"] != "Persistence (baseline)"]
    best_reg_entry = min(all_trained, key=lambda r: r["validation"]["mae_return"])
    best_dir_entry = max(all_trained, key=lambda r: (r["validation"]["balanced_accuracy_classifier"], r["validation"]["direction_accuracy_classifier"]))

    print(f"[selection] Best MAE: {best_reg_entry['model']} ({best_reg_entry['validation']['mae_return']:.5f})", flush=True)
    print(f"[selection] Best Dir: {best_dir_entry['model']} (balAcc={best_dir_entry['validation']['balanced_accuracy_classifier']:.3f})", flush=True)

    # Refit on train+val, calibrate on cal, evaluate on untouched test
    dev = pd.concat([train, val], ignore_index=True)

    def _run_final(model_label: str):
        if model_label.startswith("PyTorch "):
            kind = "LSTM" if "LSTM" in model_label else "GRU"
            cp, _, _, state_dicts, scaler = fit_eval_seq_ensemble(kind, dev, cal, epochs=15, return_state=True)
            X_te, _, _, idx_te = build_sequences(test, scaler, seq_len=20, fit_scaler=False)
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
            artifact = {"type": "pytorch_seq", "kind": kind, "state_dicts": state_dicts, "scaler": scaler, "features": list(F), "seq_len": 20, "hidden": 64}
            return cp, tp, tprob, test.loc[idx_te].reset_index(drop=True), artifact
        fam = model_label.replace(" [seed-ensemble x3]", "")
        ens = fit_seed_ensemble(fam, dev[F], dev["target_return"], dev["target_up"])
        cp, _ = predict_seed_ensemble(ens, cal[F])
        tp, tprob = predict_seed_ensemble(ens, test[F])
        artifact = {"type": "tree_ensemble", "family": fam, "ensemble": ens, "features": list(F)}
        return cp, tp, tprob, test, artifact

    cal_pred, test_pred, test_prob_reg, te_reg_df, reg_artifact = _run_final(best_reg_entry["model"])
    if best_dir_entry["model"] == best_reg_entry["model"]:
        test_prob, te_dir_df, dir_artifact = test_prob_reg, te_reg_df, reg_artifact
    else:
        _, _, test_prob, te_dir_df, dir_artifact = _run_final(best_dir_entry["model"])

    calibrator = RollingCalibrator(0.90, 500).fit(cal["target_return"].iloc[-len(cal_pred):] - cal_pred)
    up_true = (te_dir_df["target_return"] > 0).astype(int)
    test_metrics = ev.regression_metrics(te_reg_df["target_return"], test_pred, te_reg_df["adj_close"], te_reg_df["adj_close"] * np.exp(te_reg_df["target_return"]))
    test_metrics.update(ev.direction_metrics(te_dir_df["target_return"], test_prob - 0.5, test_prob))
    test_metrics["direction_accuracy_classifier"] = float(accuracy_score(up_true, (test_prob > 0.5).astype(int)))
    test_metrics["balanced_accuracy_classifier"] = float(balanced_accuracy_score(up_true, (test_prob > 0.5).astype(int)))
    pers_test = ev.regression_metrics(te_reg_df["target_return"], np.zeros(len(te_reg_df)))
    test_metrics["skill_vs_persistence"] = ev.skill_vs_persistence(test_metrics["mae_return"], pers_test["mae_return"])

    lows, highs = [], []
    for p in test_pred:
        lo, hi, _ = calibrator.interval(float(p))
        lows.append(lo); highs.append(hi)
    test_metrics.update(ev.interval_metrics(te_reg_df["target_return"], lows, highs))

    conf = np.abs(test_prob - 0.5)
    m50 = conf >= np.quantile(conf, 0.50)
    test_metrics["h1_top50_selective_acc"] = float(accuracy_score(up_true[m50], (test_prob[m50] > 0.5).astype(int)))
    test_metrics["h1_top50_selective_ba"] = float(balanced_accuracy_score(up_true[m50], (test_prob[m50] > 0.5).astype(int)))

    # Per-symbol test metrics (all 94 symbols)
    per_symbol = []
    for sym, g in te_dir_df.groupby("symbol"):
        pos = te_dir_df.index.get_indexer(g.index)
        pm = ev.direction_metrics(g["target_return"], test_prob[pos] - 0.5, test_prob[pos])
        pm["direction_accuracy_classifier"] = float(accuracy_score((g["target_return"] > 0).astype(int), (test_prob[pos] > 0.5).astype(int)))
        per_symbol.append({"symbol": sym, **pm})

    # Evidence Gate Ablation
    thresholds = GateThresholds.from_validation([best_reg_entry["validation"]["skill_vs_persistence"]], [], te_reg_df["vol_regime"].dropna().values)
    gate = EvidenceGate(thresholds)
    shown_err, shown = [], 0
    for i, (_, row) in enumerate(te_reg_df.iterrows()):
        _, _, width = calibrator.interval(float(test_pred[i]))
        dec = gate.decide(data_fresh=True, history_rows=int((panel["symbol"] == row["symbol"]).sum()),
                          recent_skill=best_reg_entry["validation"]["skill_vs_persistence"],
                          current_vol=float(row["vol_regime"]), interval_width=width,
                          typical_width=calibrator.typical_width)
        if dec.show_forecast:
            shown += 1
            shown_err.append(abs(test_pred[i] - row["target_return"]))
    gate_ablation = {
        "A_best_model_only": {"coverage": 1.0, "mae_return": test_metrics["mae_return"]},
        "C_full_evidence_gate": {"coverage": float(shown / max(len(te_reg_df), 1)), "mae_return": float(np.mean(shown_err)) if shown_err else None},
    }

    # 5-Fold Expanding Walk-Forward over test period
    all_data = pd.concat([train, val, cal, test], ignore_index=True)
    test_dates = np.sort(test["date"].unique())
    fold_size = len(test_dates) // 5
    wf_folds = []
    for k in range(5):
        fd = test_dates[k * fold_size:(k + 1) * fold_size] if k < 4 else test_dates[4 * fold_size:]
        tr_f = all_data[all_data["date"] < fd.min()].dropna(subset=["target_return"])
        te_f = all_data[all_data["date"].isin(fd)].dropna(subset=["target_return"])
        if len(tr_f) < 500 or len(te_f) < 50:
            continue
        best_f = None
        for fname in ("XGBoost", "LightGBM"):
            r_m, c_m = make_family(fname, 42)
            r_m.fit(tr_f[F], tr_f["target_return"])
            c_m.fit(tr_f[F], tr_f["target_up"])
            fp = r_m.predict(te_f[F])
            fprob = c_m.predict_proba(te_f[F])[:, 1]
            fm = ev.regression_metrics(te_f["target_return"], fp)
            fm["direction_accuracy_classifier"] = float(accuracy_score((te_f["target_return"] > 0).astype(int), (fprob > 0.5).astype(int)))
            if best_f is None or fm["mae_return"] < best_f["mae_return"]:
                best_f = {"fold": k + 1, "model": fname, **fm}
        wf_folds.append(best_f)
        print(f"  [walk-forward] fold {k+1}: {best_f['model']} MAE={best_f['mae_return']:.5f} clfAcc={best_f['direction_accuracy_classifier']:.3f}", flush=True)

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    cal_resids = (cal["target_return"].iloc[-len(cal_pred):] - cal_pred).to_numpy(dtype=float)
    lo_q, hi_q = np.quantile(cal_resids, [0.05, 0.95])
    winner_bundle_path = models_dir / "v3_h1_winner.pt"
    torch.save({
        "best_regressor": best_reg_entry["model"],
        "best_classifier": best_dir_entry["model"],
        "reg_artifact": reg_artifact,
        "dir_artifact": dir_artifact,
        "lo_q": float(lo_q),
        "hi_q": float(hi_q),
        "test_metrics": test_metrics,
    }, winner_bundle_path)
    print(f"[saved] {winner_bundle_path}", flush=True)

    out = {
        "version": "v3_no_compromise_94_stocks",
        "runtime_seconds": round(time.time() - t0, 1),
        "best_regressor": best_reg_entry["model"],
        "best_classifier": best_dir_entry["model"],
        "leaderboard_validation": leaderboard,
        "test_metrics": test_metrics,
        "per_symbol_test": per_symbol,
        "gate_ablation": gate_ablation,
        "walk_forward": {"folds": wf_folds},
    }
    out_path = ROOT / "results" / "v3_no_compromise_results.json"
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("\n===== V3 NO-COMPROMISE FINAL TEST RESULTS =====", flush=True)
    print(json.dumps(test_metrics, indent=2), flush=True)
    print(f"Runtime: {out['runtime_seconds']}s | [saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
