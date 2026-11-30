"""Stage 3 pieces: split-conformal calibrator + three-class labels."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from stockvision.reliability.conformal import SplitConformalCalibrator
from stockvision.reliability.direction import three_class_labels


def test_conformal_finite_sample_rule():
    # |residuals| = 0.001..0.009 (n=9), level 0.90 -> k = ceil(10*0.9) = 9
    # -> half-width is the 9th smallest = 0.009 exactly.
    cal = SplitConformalCalibrator(0.90).fit(np.arange(1, 10) * 0.001)
    assert cal.n_ == 9
    assert abs(cal.half_width_ - 0.009) < 1e-12
    lo, hi = cal.interval(np.array([0.0]))
    assert abs(lo[0] + 0.009) < 1e-12 and abs(hi[0] - 0.009) < 1e-12


def test_conformal_coverage_near_nominal():
    rng = np.random.default_rng(7)
    cal = SplitConformalCalibrator(0.90).fit(rng.normal(0, 0.01, 4000))
    y = rng.normal(0, 0.01, 4000)
    lo, hi = cal.interval(np.zeros(4000))
    cov = float(np.mean((y >= lo) & (y <= hi)))
    assert 0.87 <= cov <= 0.93


def test_three_class_labels():
    r = np.array([-0.02, -0.005, 0.0, 0.003, 0.005, 0.02, np.nan])
    lab = three_class_labels(r, tau=0.005)
    assert list(lab) == [0, 1, 1, 1, 1, 2, -1]
