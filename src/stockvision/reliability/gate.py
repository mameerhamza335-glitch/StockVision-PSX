"""Evidence-Gated Forecast Reliability — the project's 13th stage / contribution.

A forecast is SUPPORTED only if ALL checks pass, CAUTIOUS if it is shown with
limitations, and INSUFFICIENT_EVIDENCE if the point forecast must be withheld.
Thresholds are frozen on VALIDATION data before the final test is touched.
Coverage is always reported alongside gated error (anti-gaming, blueprint §9).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class GateThresholds:
    min_recent_skill: float = 0.0        # recent MAE skill vs persistence must be >= this
    max_interval_width_mult: float = 3.0 # interval width vs typical width
    vol_support_max: float = 0.06        # lagged 20d vol above this = unseen regime
    min_history_rows: int = 250

    @classmethod
    def from_validation(cls, recent_skills, interval_widths, vols) -> "GateThresholds":
        """Derive thresholds from validation only — never from test."""
        return cls(min_recent_skill=0.0,
                   max_interval_width_mult=3.0,
                   vol_support_max=float(np.quantile(vols, 0.98)) if len(vols) else 0.06)


@dataclass
class GateDecision:
    status: str
    reasons: list[str] = field(default_factory=list)
    show_forecast: bool = True


class EvidenceGate:
    def __init__(self, thresholds: GateThresholds | None = None):
        self.t = thresholds or GateThresholds()

    def decide(self, *, data_fresh: bool, history_rows: int, recent_skill: float,
               current_vol: float, interval_width: float, typical_width: float) -> GateDecision:
        reasons: list[str] = []
        if not data_fresh:
            reasons.append("Latest data is stale or incomplete")
        if history_rows < self.t.min_history_rows:
            reasons.append(f"Insufficient history ({history_rows} rows)")
        if reasons:
            return GateDecision("INSUFFICIENT_EVIDENCE", reasons, show_forecast=False)
        if recent_skill < self.t.min_recent_skill:
            reasons.append(f"Recent skill vs baseline is {recent_skill:.3f} (not positive)")
        if current_vol > self.t.vol_support_max:
            reasons.append("Current volatility is outside the validated regime")
        if typical_width > 0 and interval_width > self.t.max_interval_width_mult * typical_width:
            reasons.append("Prediction interval is unusually wide")
        if reasons:
            return GateDecision("CAUTIOUS", reasons, show_forecast=True)
        return GateDecision("SUPPORTED", ["All evidence checks passed"], show_forecast=True)


class RollingCalibrator:
    """Empirical interval from recent residuals (validation/calibration only)."""

    def __init__(self, level: float = 0.90, window: int = 150):
        self.level, self.window = level, window
        self.residuals_: np.ndarray = np.array([])

    def fit(self, residuals) -> "RollingCalibrator":
        r = np.asarray(residuals, float); self.residuals_ = r[-self.window:]
        return self

    def interval(self, point: float) -> tuple[float, float, float]:
        if len(self.residuals_) < 20:
            return point, point, 0.0
        lo_q, hi_q = (1 - self.level) / 2, 1 - (1 - self.level) / 2
        lo, hi = np.quantile(self.residuals_, [lo_q, hi_q])
        return point + float(lo), point + float(hi), float(hi - lo)

    @property
    def typical_width(self) -> float:
        if len(self.residuals_) < 20: return 0.0
        lo_q, hi_q = (1 - self.level) / 2, 1 - (1 - self.level) / 2
        lo, hi = np.quantile(self.residuals_, [lo_q, hi_q]); return float(hi - lo)
