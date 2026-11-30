"""Split-conformal interval recalibration — Stage 3.

The project's RollingCalibrator builds its 90% interval from the last
150 calibration residuals; on the untouched test it covered only 85.1%.
Split conformal prediction is the standard distribution-free fix: take
ALL calibration residuals and set the half-width to the
ceil((n + 1) * level) / n empirical quantile of |residual|. Under
exchangeability of calibration and future residuals this attains at
least the nominal coverage in expectation — no normality assumption.

The guarantee is marginal (over the whole forecast set), not per-symbol
or per-regime, and it weakens when the residual distribution drifts —
which is why coverage keeps being REPORTED per split and the rolling
calibrator stays as the comparison instead of being silently replaced.
"""
from __future__ import annotations

import numpy as np


class SplitConformalCalibrator:
    """Symmetric split-conformal interval from calibration residuals."""

    def __init__(self, level: float = 0.90):
        self.level = level
        self.half_width_: float = 0.0
        self.n_: int = 0

    def fit(self, residuals) -> "SplitConformalCalibrator":
        r = np.abs(np.asarray(residuals, dtype=float))
        r = r[np.isfinite(r)]
        self.n_ = int(len(r))
        if self.n_ == 0:
            self.half_width_ = 0.0
            return self
        k = int(np.ceil((self.n_ + 1) * self.level))
        k = min(max(k, 1), self.n_)
        self.half_width_ = float(np.sort(r)[k - 1])
        return self

    def interval(self, point):
        p = np.asarray(point, dtype=float)
        return p - self.half_width_, p + self.half_width_

    @property
    def typical_width(self) -> float:
        return 2.0 * self.half_width_
