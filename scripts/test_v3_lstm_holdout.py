"""Evaluate PyTorch LSTM [seed-ensemble x3] on the exact same V3 No-Compromise Untouched Test."""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer  # noqa: E402
from stockvision.models import evaluator as ev  # noqa: E402
from stockvision.reliability.gate import RollingCalibrator  # noqa: E402
import run_v3_no_compromise as nc  # noqa: E402


def main():
    t0 = time.time()
    raw = pd.read_csv(ROOT / "data/raw/kse100_panel.csv", parse_dates=["date"])
    for c in ["open", "high", "low", "close", "adj_close", "volume"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw[(raw["close"] > 0) & (raw["adj_close"] > 0) & (raw["open"] > 0)].copy()

    panel = FeatureEngineer().build_panel(raw)
    splits = ChronologicalSplitter((0.60, 0.15, 0.05, 0.20)).split(panel)
    train, val, cal = splits["train"].copy(), splits["validation"].copy(), splits["calibration"].copy()
    test = splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
    nc.add_hmm_features(train, val, cal, test)

    dev = pd.concat([train, val], ignore_index=True)
    print("[LSTM Test] Fitting PyTorch LSTM [seed-ensemble x3] on train+val (277k rows)...", flush=True)
    cal_pred, _, _ = nc.fit_eval_seq_ensemble("LSTM", dev, cal, epochs=15)
    test_pred, test_prob, idx_te = nc.fit_eval_seq_ensemble("LSTM", dev, test, epochs=15)
    te_df = test.loc[idx_te].reset_index(drop=True)

    calibrator = RollingCalibrator(0.90, 500).fit(cal["target_return"].iloc[-len(cal_pred):] - cal_pred)
    up_true = (te_df["target_return"] > 0).astype(int)
    m = ev.regression_metrics(te_df["target_return"], test_pred, te_df["adj_close"], te_df["adj_close"] * np.exp(te_df["target_return"]))
    m.update(ev.direction_metrics(te_df["target_return"], test_prob - 0.5, test_prob))
    m["direction_accuracy_classifier"] = float(accuracy_score(up_true, (test_prob > 0.5).astype(int)))
    m["balanced_accuracy_classifier"] = float(balanced_accuracy_score(up_true, (test_prob > 0.5).astype(int)))
    pers = ev.regression_metrics(te_df["target_return"], np.zeros(len(te_df)))
    m["skill_vs_persistence"] = ev.skill_vs_persistence(m["mae_return"], pers["mae_return"])

    lows, highs = [], []
    for p in test_pred:
        lo, hi, _ = calibrator.interval(float(p))
        lows.append(lo); highs.append(hi)
    m.update(ev.interval_metrics(te_df["target_return"], lows, highs))

    conf = np.abs(test_prob - 0.5)
    m50 = conf >= np.quantile(conf, 0.50)
    m["h1_top50_selective_acc"] = float(accuracy_score(up_true[m50], (test_prob[m50] > 0.5).astype(int)))
    m["h1_top50_selective_ba"] = float(balanced_accuracy_score(up_true[m50], (test_prob[m50] > 0.5).astype(int)))
    m["runtime_seconds"] = round(time.time() - t0, 1)

    out_path = ROOT / "results" / "v3_lstm_test_results.json"
    out_path.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print("\n===== PYTORCH LSTM x3 UNTOUCHED TEST RESULTS =====", flush=True)
    print(json.dumps(m, indent=2), flush=True)


if __name__ == "__main__":
    main()
