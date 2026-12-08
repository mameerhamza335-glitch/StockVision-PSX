"""Direction rule — the classifier owns direction (post-Cycle 3 fix).

Before this fix, direction came from the regressor's predicted-return sign
while the probability came from a separate classifier with a fixed 0.5
cutoff. On the untouched test the two agreed on only 30.1% of rows, and the
classifier at 0.5 said UP only 2.8% of the time — its headline 53.2%
"accuracy" was mostly majority-class harvest (balanced accuracy 50.4%).

The fixed rule, with every choice made on development data only:
  1. Probabilities are isotonic-calibrated, the calibrator fitted on the
     CALIBRATION split only (see ai.extras.ProbabilityCalibrator).
  2. The decision threshold is tuned on VALIDATION: a fine grid
     (0.300-0.700 in 0.001 steps) maximising balanced accuracy — the metric
     a majority-harvesting rule cannot fake.
  3. Stability guardrail: instead of the single argmax point (which can be
     a lucky spike), the threshold used is the CENTRE of the widest plateau
     of thresholds scoring within `plateau_tol` of the best.

The regressor still owns magnitude (predicted return / price). When the
regressor's sign and the classifier's direction disagree, the forecast is
flagged MIXED SIGNALS by the caller instead of showing a signed return
next to a contradicting direction.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score


def balanced_accuracy(y_up, pred_up) -> float:
    y_up = np.asarray(y_up).astype(int)
    pred_up = np.asarray(pred_up).astype(int)
    if len(np.unique(y_up)) < 2:
        return 0.5
    return float(balanced_accuracy_score(y_up, pred_up))


def tune_threshold(prob, y_up, lo: float = 0.300, hi: float = 0.700,
                   step: float = 0.001, plateau_tol: float = 0.002) -> dict:
    """Fine-grid threshold search on (calibrated) probabilities.

    Returns the argmax threshold AND the centre of the widest near-best
    plateau; callers should use `plateau_centre` as the operating
    threshold so the choice is a stable region, not a lucky point.
    """
    prob = np.asarray(prob, dtype=float)
    y_up = np.asarray(y_up).astype(int)
    grid = np.round(np.arange(lo, hi + step / 2, step), 3)
    scores = np.array([balanced_accuracy(y_up, (prob >= t).astype(int)) for t in grid])
    best_i = int(np.argmax(scores))
    ok = scores >= scores[best_i] - plateau_tol
    runs, start = [], None
    for i, v in enumerate(ok):
        if v and start is None:
            start = i
        if (not v or i == len(ok) - 1) and start is not None:
            runs.append((start, i - 1 if not v else i))
            start = None
    s, e = max(runs, key=lambda r: r[1] - r[0])
    centre = float(grid[(s + e) // 2])
    return {
        "argmax_threshold": float(grid[best_i]),
        "argmax_balanced_accuracy": float(scores[best_i]),
        "plateau_from": float(grid[s]),
        "plateau_to": float(grid[e]),
        "plateau_centre": centre,
        "centre_balanced_accuracy": balanced_accuracy(y_up, (prob >= centre).astype(int)),
    }


def direction_from_prob(prob_cal, threshold: float) -> np.ndarray:
    """UP when the calibrated P(up) reaches the tuned threshold, else DOWN."""
    return np.where(np.asarray(prob_cal, dtype=float) >= threshold, "UP", "DOWN")


def certainty_from_prob(prob_cal, direction) -> np.ndarray:
    """The model's own probability for the direction it actually stated."""
    prob_cal = np.asarray(prob_cal, dtype=float)
    return np.where(np.asarray(direction) == "UP", prob_cal, 1.0 - prob_cal)


def three_class_labels(y_ret, tau: float) -> np.ndarray:
    """UP / SIDEWAYS / DOWN labels for a return series at band ±tau.

    Returns an int array: 2 = UP (r > tau), 1 = SIDEWAYS (|r| <= tau),
    0 = DOWN (r < -tau). NaN returns map to -1 so callers drop them.
    Three-class accuracy is a DIFFERENT task from binary direction and
    the two are never compared as if they were the same number.
    """
    r = np.asarray(y_ret, dtype=float)
    lab = np.where(r > tau, 2, np.where(r < -tau, 0, 1))
    return np.where(np.isnan(r), -1, lab).astype(int)
