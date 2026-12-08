"""Parity check: manual stacking vs the real StackingForecaster.

Fits BOTH implementations on the SAME small subsample — the first 3,000
rows of the recent-split train set (results/recent_split/chunks/
split_train.pkl) — and compares predict_return / predict_up_probability
on the first 500 validation rows (split_validation.pkl). The manual
implementation in scripts/stacking_manual.py is only trustworthy as a
drop-in replacement for the memory-killed Stacking fits if the max
absolute difference is < 1e-9 (in practice it should be exactly 0.0:
same members, same seeds, same rows, same Ridge).

Deliberately SMALL: 3,000 train rows keep every member fit at a few
seconds and a few tens of MB, so this check itself cannot be
memory-killed. Never raise N_TRAIN to the full 44k/47k rows here.

Usage (from project root, inside .venv):
    python scripts/verify_manual_stacking.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from stockvision.config import ROOT
from stockvision.features.engineer import FeatureEngineer
from stockvision.models.forecasters import StackingForecaster
from stacking_manual import fit_manual_stacking

F = FeatureEngineer.FEATURES
CH = ROOT / "results" / "recent_split" / "chunks"
SEED = 42
N_TRAIN = 3000
N_VAL = 500
TOL = 1e-9


def main() -> int:
    train = pd.read_pickle(CH / "split_train.pkl").iloc[:N_TRAIN].reset_index(drop=True)
    val = pd.read_pickle(CH / "split_validation.pkl").iloc[:N_VAL].reset_index(drop=True)
    X_tr, y_ret, y_up = train[F], train["target_return"], train["target_up"]
    X_val = val[F]
    print(f"subsample: train {len(train)} rows, validation {len(val)} rows, seed {SEED}")

    t0 = time.time()
    real = StackingForecaster(SEED).fit(X_tr, y_ret, y_up)
    t1 = time.time()
    print(f"real StackingForecaster fitted in {t1 - t0:.1f}s")

    manual = fit_manual_stacking(SEED, X_tr, y_ret, y_up)
    t2 = time.time()
    print(f"manual stacking fitted in {t2 - t1:.1f}s")

    pred_real = real.predict_return(X_val)
    pred_manual = manual.predict_return(X_val)
    prob_real = real.predict_up_probability(X_val)
    prob_manual = manual.predict_up_probability(X_val)

    d_ret = float(np.max(np.abs(pred_real - pred_manual)))
    d_prob = float(np.max(np.abs(prob_real - prob_manual)))
    d_base = abs(float(real.base_rate_) - float(manual.base_rate_))

    print(f"base_rate_: real={real.base_rate_:.12f} manual={manual.base_rate_:.12f} diff={d_base:.3e}")
    print(f"max |diff| predict_return         = {d_ret:.3e}")
    print(f"max |diff| predict_up_probability = {d_prob:.3e}")
    ok = max(d_ret, d_prob) < TOL and d_base < TOL
    print(f"RESULT: {'PASS' if ok else 'FAIL'} (tolerance {TOL:.0e})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
