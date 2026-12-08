"""Additional AI mechanisms — implemented by us, no external APIs.

1. RegimeDetector   : UNSUPERVISED learning (KMeans) — clusters market days into
                      calm / normal / volatile regimes from lagged volatility+liquidity.
2. AnomalyDetector  : IsolationForest — flags anomalous trading days (data-quality
                      and regime-break signal) without labels.
3. PermutationExplainer : Explainable AI (XAI) — permutation importance of the
                      winner model on validation data (model-agnostic, honest).
4. ProbabilityCalibrator: isotonic/sigmoid calibration of P(up) — reports Brier
                      score before vs after on the calibration split.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler


class RegimeDetector:
    """KMeans over (vol_20, vol_ma_ratio) — fitted on TRAIN only."""
    def __init__(self, n_regimes: int = 3, seed: int = 42):
        self.scaler = StandardScaler(); self.km = KMeans(n_clusters=n_regimes, n_init=10, random_state=seed)
        self.labels_: dict[int, str] = {}
    def fit(self, df: pd.DataFrame) -> "RegimeDetector":
        X = self.scaler.fit_transform(df[["vol_20", "vol_ma_ratio"]].values)
        self.km.fit(X)
        centers = self.km.cluster_centers_[:, 0]  # scaled vol dimension
        order = np.argsort(centers)
        names = ["calm", "normal", "volatile"][: len(order)]
        self.labels_ = {int(cluster): names[rank] for rank, cluster in enumerate(order)}
        return self
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self.scaler.transform(df[["vol_20", "vol_ma_ratio"]].values)
        return np.array([self.labels_[int(c)] for c in self.km.predict(X)])


class AnomalyDetector:
    """IsolationForest on returns/volatility/range — contamination fixed a priori."""
    def __init__(self, contamination: float = 0.02, seed: int = 42):
        self.model = IsolationForest(contamination=contamination, n_estimators=200, random_state=seed, n_jobs=-1)
        self.cols = ["ret_1", "vol_20", "range_pct", "vol_ma_ratio"]
    def fit(self, df: pd.DataFrame) -> "AnomalyDetector":
        self.model.fit(df[self.cols].values); return self
    def flag(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(df[self.cols].values) == -1  # True = anomaly


class PermutationExplainer:
    """XAI: how much does validation MAE rise when a feature is shuffled?"""
    @staticmethod
    def explain(model, X: pd.DataFrame, y, n_repeats: int = 5, seed: int = 42) -> list[dict]:
        r = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=seed,
                                   scoring="neg_mean_absolute_error", n_jobs=-1)
        out = [{"feature": f, "importance_mae_increase": float(v)} for f, v in zip(X.columns, r.importances_mean)]
        return sorted(out, key=lambda d: -d["importance_mae_increase"])


class ProbabilityCalibrator:
    """Isotonic calibration of P(up), fitted on the CALIBRATION split only."""
    def __init__(self): self.iso: IsotonicRegression | None = None
    def fit(self, prob, y_up) -> "ProbabilityCalibrator":
        self.iso = IsotonicRegression(out_of_bounds="clip").fit(np.asarray(prob), np.asarray(y_up)); return self
    def predict(self, prob) -> np.ndarray:
        return self.iso.predict(np.asarray(prob))
    @staticmethod
    def brier(prob, y_up) -> float:
        return float(np.mean((np.clip(prob, 0, 1) - np.asarray(y_up)) ** 2))
