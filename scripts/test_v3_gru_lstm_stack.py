"""Evaluate PyTorch GRU x3 (loaded from saved models/v3_h1_winner.pt) + PyTorch LSTM x3
and their Blend / Meta-Stacking on the exact V3 No-Compromise cal & untouched test splits.

Saves:
  - models/v3_h1_lstm.pt
  - results/v3_gru_lstm_stack_results.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v3_no_compromise as v3nc  # noqa: E402
from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer  # noqa: E402
from stockvision.models import evaluator as ev  # noqa: E402
from stockvision.reliability.gate import RollingCalibrator  # noqa: E402


def eval_seq_from_artifact(art: dict, df: pd.DataFrame):
    cols = art["features"]
    seq_len = int(art.get("seq_len", 20))
    hidden = int(art.get("hidden", 64))
    kind = art["kind"]
    scaler = art["scaler"]

    # Temporarily ensure v3nc.F matches cols for build_sequences
    v3nc.F = cols
    X_ev, _, _, idx_ev = v3nc.build_sequences(df, scaler, seq_len=seq_len, fit_scaler=False)
    preds_all, probs_all = [], []
    for sd in art["state_dicts"]:
        net = v3nc.DeepSeqNet(len(cols), kind=kind, hidden=hidden)
        net.load_state_dict(sd)
        net.eval()
        with torch.no_grad():
            pr_l, pu_l = [], []
            for i in range(0, len(X_ev), 2048):
                pr, pu = net(torch.from_numpy(X_ev[i:i + 2048]))
                pr_l.append(pr.numpy())
                pu_l.append(torch.sigmoid(pu).numpy())
        preds_all.append(np.concatenate(pr_l))
        probs_all.append(np.concatenate(pu_l))
    return np.mean(preds_all, axis=0), np.mean(probs_all, axis=0), idx_ev


def score_full(df_sub: pd.DataFrame, pred_ret: np.ndarray, prob_up: np.ndarray, cal_resids: np.ndarray) -> dict:
    up_true = (df_sub["target_return"] > 0).astype(int)
    m = ev.regression_metrics(df_sub["target_return"], pred_ret, df_sub["adj_close"], df_sub["adj_close"] * np.exp(df_sub["target_return"]))
    m.update(ev.direction_metrics(df_sub["target_return"], prob_up - 0.5, prob_up))
    m["direction_accuracy_classifier"] = float(accuracy_score(up_true, (prob_up > 0.5).astype(int)))
    m["balanced_accuracy_classifier"] = float(balanced_accuracy_score(up_true, (prob_up > 0.5).astype(int)))
    calibrator = RollingCalibrator(0.90, 500).fit(cal_resids)
    lows, highs = [], []
    for p in pred_ret:
        lo, hi, _ = calibrator.interval(float(p))
        lows.append(lo)
        highs.append(hi)
    m.update(ev.interval_metrics(df_sub["target_return"], lows, highs))
    conf = np.abs(prob_up - 0.5)
    m50 = conf >= np.quantile(conf, 0.50)
    m["h1_top50_selective_acc"] = float(accuracy_score(up_true[m50], (prob_up[m50] > 0.5).astype(int)))
    m["h1_top50_selective_ba"] = float(balanced_accuracy_score(up_true[m50], (prob_up[m50] > 0.5).astype(int)))
    return m


def main():
    t0 = time.time()
    panel = pd.read_csv(ROOT / "data/raw/kse100_panel.csv", parse_dates=["date"])
    fe = FeatureEngineer()
    df = fe.build_panel(panel)

    # Exact same splits as run_v3_no_compromise.py
    splits = ChronologicalSplitter((0.60, 0.15, 0.05, 0.20)).split(df)
    train = splits["train"].copy()
    val = splits["validation"].copy()
    cal = splits["calibration"].copy()
    test = splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
    v3nc.add_hmm_features(train, val, cal, test)
    dev = pd.concat([train, val], ignore_index=True)

    # 1. Load saved PyTorch GRU x3
    print("[1/3] Loading saved PyTorch GRU x3 from models/v3_h1_winner.pt...", flush=True)
    gru_bundle = torch.load(ROOT / "models" / "v3_h1_winner.pt", weights_only=False)
    gru_art = gru_bundle["reg_artifact"]
    gru_cal_ret, gru_cal_prob, idx_cal = eval_seq_from_artifact(gru_art, cal)
    gru_te_ret, gru_te_prob, idx_te = eval_seq_from_artifact(gru_art, test)

    # 2. Train PyTorch LSTM x3 on dev & save models/v3_h1_lstm.pt
    print("[2/3] Fitting PyTorch LSTM x3 on dev (train+val)...", flush=True)
    v3nc.F = gru_art["features"]
    lstm_cal_ret, lstm_cal_prob, idx_cal_l, lstm_sds, lstm_scaler = v3nc.fit_eval_seq_ensemble("LSTM", dev, cal, epochs=15, return_state=True)
    lstm_art = {"type": "pytorch_seq", "kind": "LSTM", "state_dicts": lstm_sds, "scaler": lstm_scaler, "features": list(gru_art["features"]), "seq_len": 20, "hidden": 64}
    lstm_te_ret, lstm_te_prob, idx_te_l = eval_seq_from_artifact(lstm_art, test)
    assert np.array_equal(idx_cal, idx_cal_l) and np.array_equal(idx_te, idx_te_l)

    cal_sub = cal.loc[idx_cal].reset_index(drop=True)
    te_sub = test.loc[idx_te].reset_index(drop=True)

    cal_y = cal_sub["target_return"].to_numpy()
    cal_up = (cal_y > 0).astype(int)

    torch.save({
        "model": "PyTorch LSTM [seed-ensemble x3]",
        "artifact": lstm_art,
        "cal_resids": cal_y - lstm_cal_ret,
    }, ROOT / "models" / "v3_h1_lstm.pt")
    print("[saved] models/v3_h1_lstm.pt", flush=True)

    # 3. Compare GRU, LSTM, 50/50 Blend, and Cal-fitted Meta-Stacker
    print("[3/3] Evaluating GRU, LSTM, Blend 50/50, and Meta-Stacker on untouched test...", flush=True)
    blend_cal_ret = 0.5 * gru_cal_ret + 0.5 * lstm_cal_ret
    blend_cal_prob = 0.5 * gru_cal_prob + 0.5 * lstm_cal_prob
    blend_te_ret = 0.5 * gru_te_ret + 0.5 * lstm_te_ret
    blend_te_prob = 0.5 * gru_te_prob + 0.5 * lstm_te_prob

    X_meta_cal = np.column_stack([gru_cal_prob, lstm_cal_prob, gru_cal_ret, lstm_cal_ret])
    X_meta_te = np.column_stack([gru_te_prob, lstm_te_prob, gru_te_ret, lstm_te_ret])
    meta_clf = LogisticRegression(C=0.5, max_iter=500).fit(X_meta_cal, cal_up)
    meta_reg = Ridge(alpha=10.0).fit(X_meta_cal[:, 2:], cal_y)
    stack_cal_prob = meta_clf.predict_proba(X_meta_cal)[:, 1]
    stack_te_prob = meta_clf.predict_proba(X_meta_te)[:, 1]
    stack_cal_ret = meta_reg.predict(X_meta_cal[:, 2:])
    stack_te_ret = meta_reg.predict(X_meta_te[:, 2:])

    results = {
        "PyTorch GRU x3 (saved)": score_full(te_sub, gru_te_ret, gru_te_prob, cal_y - gru_cal_ret),
        "PyTorch LSTM x3": score_full(te_sub, lstm_te_ret, lstm_te_prob, cal_y - lstm_cal_ret),
        "GRU + LSTM Blend (50/50)": score_full(te_sub, blend_te_ret, blend_te_prob, cal_y - blend_cal_ret),
        "GRU + LSTM Meta-Stack": score_full(te_sub, stack_te_ret, stack_te_prob, cal_y - stack_cal_ret),
    }

    for k, m in results.items():
        print(f"  {k:26s} | MAE={m['mae_return']:.5f} | dirAcc={m['direction_accuracy_classifier']:.4f} | balAcc={m['balanced_accuracy_classifier']:.4f} | top50={m['h1_top50_selective_acc']:.4f} | cov90={m['interval_coverage']:.4f}", flush=True)

    out = {"runtime_seconds": round(time.time() - t0, 1), "results": results}
    out_path = ROOT / "results" / "v3_gru_lstm_stack_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
