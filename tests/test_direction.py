"""Direction-rule tests (post-Cycle 3 fix): the classifier owns direction,
the threshold is tuned on validation balanced accuracy with a plateau
guardrail, and certainty is the probability of the stated direction.
Run: pytest tests/ -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from stockvision.reliability.direction import (certainty_from_prob,
                                               direction_from_prob,
                                               tune_threshold)


def test_tune_threshold_finds_the_separating_region():
    prob = np.array([0.05, 0.15, 0.25, 0.35, 0.55, 0.65, 0.75, 0.85, 0.95])
    y = (prob > 0.45).astype(int)
    out = tune_threshold(prob, y)
    assert out["argmax_balanced_accuracy"] == 1.0
    # Operating point is the plateau centre and must itself separate perfectly
    assert out["plateau_from"] <= out["plateau_centre"] <= out["plateau_to"]
    assert out["centre_balanced_accuracy"] == 1.0


def test_tune_threshold_majority_harvest_scores_half():
    """A constant probability (always one class after any threshold) cannot
    beat balanced accuracy 0.5 — the metric the rule is tuned on."""
    prob = np.full(100, 0.42)
    y = np.array([0] * 60 + [1] * 40)
    out = tune_threshold(prob, y)
    assert out["argmax_balanced_accuracy"] == 0.5


def test_direction_and_certainty_agree():
    prob = np.array([0.9, 0.2, 0.5])
    d = direction_from_prob(prob, 0.434)
    assert list(d) == ["UP", "DOWN", "UP"]
    c = certainty_from_prob(prob, d)
    np.testing.assert_allclose(c, [0.9, 0.8, 0.5])
    # Certainty is always the probability of the STATED direction
    assert np.all(c >= 0.0) and np.all(c <= 1.0)
