"""Train & save pos_weight-balanced PyTorch GRU x3 (models/v3_h1_winner.pt) and
PyTorch LSTM x3 (models/v3_h1_lstm.pt), verify on untouched test, and rebuild platform."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v3_no_compromise as v3nc  # noqa: E402
from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer  # noqa: E402
from stockvision.models import evaluator as ev  # noqa: E402
from stockvision.reliability.gate import RollingCalibrator  # noqa: E402


def eval_saved(art: dict, df: pd.DataFrame):
    X_ev, _, _, idx_ev = v3nc.build_sequences(df, art["scaler"], seq_len=20, fit_scaler=False)
    preds, probs = [], []
    for sd in art["state_dicts"]:
        net = v3nc.DeepSeqNet(len(art["features"]), kind=art["kind"], hidden=64)
        net.load_state_dict(sd)
        net.eval()
        with torch.no_grad():
            pr_l, pu_l = [], []
            for i in range(0, len(X_ev), 2048):
                pr, pu = net(torch.from_numpy(X_ev[i:i + 2048]))
                pr_l.append(pr.numpy())
                pu_l.append(torch.sigmoid(pu).numpy())
        preds.append(np.concatenate(pr_l))
        probs.append(np.concatenate(pu_l))
    return np.mean(preds, axis=0), np.mean(probs, axis=0), idx_ev


def main():
    raw = pd.read_csv(ROOT / "data/raw/kse100_panel.csv", parse_dates=["date"])
    df = FeatureEngineer().build_panel(raw)
    splits = ChronologicalSplitter((0.60, 0.15, 0.05, 0.20)).split(df)
    train, val, cal = splits["train"].copy(), splits["validation"].copy(), splits["calibration"].copy()
    test = splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
    v3nc.add_hmm_features(train, val, cal, test)
    dev = pd.concat([train, val], ignore_index=True)

    print("[1/3] Training pos_weight PyTorch GRU x3 on dev...", flush=True)
    gru_cp, _, idx_cal, gru_sds, gru_sc = v3nc.fit_eval_seq_ensemble("GRU", dev, cal, epochs=15, return_state=True)
    gru_art = {"type": "pytorch_seq", "kind": "GRU", "state_dicts": gru_sds, "scaler": gru_sc, "features": list(v3nc.F), "seq_len": 20, "hidden": 64}

    print("[2/3] Training pos_weight PyTorch LSTM x3 on dev...", flush=True)
    lstm_cp, _, idx_cal_l, lstm_sds, lstm_sc = v3nc.fit_eval_seq_ensemble("LSTM", dev, cal, epochs=15, return_state=True)
    lstm_art = {"type": "pytorch_seq", "kind": "LSTM", "state_dicts": lstm_sds, "scaler": lstm_sc, "features": list(v3nc.F), "seq_len": 20, "hidden": 64}

    gru_tp, gru_tprob, idx_te = eval_saved(gru_art, test)
    lstm_tp, lstm_tprob, _ = eval_saved(lstm_art, test)

    cal_y = cal.loc[idx_cal, "target_return"].to_numpy()
    te_sub = test.loc[idx_te].reset_index(drop=True)
    ty = (te_sub["target_return"] > 0).astype(int).to_numpy()

    lo_q, hi_q = np.quantile(cal_y - gru_cp, [0.05, 0.95])
    torch.save({
        "best_regressor": "PyTorch GRU [seed-ensemble x3, pos_weight]",
        "best_classifier": "PyTorch GRU [seed-ensemble x3, pos_weight]",
        "reg_artifact": gru_art,
        "dir_artifact": gru_art,
        "lo_q": float(lo_q),
        "hi_q": float(hi_q),
    }, ROOT / "models" / "v3_h1_winner.pt")

    torch.save({
        "model": "PyTorch LSTM [seed-ensemble x3, pos_weight]",
        "artifact": lstm_art,
        "cal_resids": cal_y - lstm_cp,
    }, ROOT / "models" / "v3_h1_lstm.pt")
    print("[saved] models/v3_h1_winner.pt & models/v3_h1_lstm.pt", flush=True)

    # Evaluate GRU, LSTM, and 50/50 Blend on untouched test
    print("[3/3] Evaluating pos_weight models on untouched test...", flush=True)
    for name, cp, tp, prob in (
        ("GRU x3 (pos_weight)", gru_cp, gru_tp, gru_tprob),
        ("LSTM x3 (pos_weight)", lstm_cp, lstm_tp, lstm_tprob),
        ("GRU+LSTM Blend (pos_weight)", 0.5 * gru_cp + 0.5 * lstm_cp, 0.5 * gru_tp + 0.5 * lstm_tp, 0.5 * gru_tprob + 0.5 * lstm_tprob),
    ):
        yp = (prob >= 0.5).astype(int)
        conf = np.abs(prob - 0.5)
        m50 = conf >= np.quantile(conf, 0.50)
        calibrator = RollingCalibrator(0.90, 500).fit(cal_y - cp)
        lows, highs = [], []
        for p in tp:
            lo, hi, _ = calibrator.interval(float(p))
            lows.append(lo)
            highs.append(hi)
        cov = ev.interval_metrics(te_sub["target_return"], lows, highs)["interval_coverage"]
        mae = float(np.mean(np.abs(te_sub["target_return"] - tp)))
        print(f"  {name:30s} | MAE={mae:.5f} | cov90={cov:.4f} | predUP={yp.mean():.3f} | fullAcc={accuracy_score(ty, yp):.4f} | fullBA={balanced_accuracy_score(ty, yp):.4f} | top50Acc={accuracy_score(ty[m50], yp[m50]):.4f} | top50BA={balanced_accuracy_score(ty[m50], yp[m50]):.4f}", flush=True)


if __name__ == "__main__":
    main()
