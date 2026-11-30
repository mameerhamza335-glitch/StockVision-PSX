"""Evaluation metrics — definitions exactly as in blueprint §10."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score


def regression_metrics(y_true_ret, y_pred_ret, last_price=None, true_next_price=None) -> dict:
    y_true_ret, y_pred_ret = np.asarray(y_true_ret, float), np.asarray(y_pred_ret, float)
    err = y_pred_ret - y_true_ret
    out = {"n": int(len(y_true_ret)),
           "mae_return": float(np.mean(np.abs(err))),
           "rmse_return": float(np.sqrt(np.mean(err ** 2)))}
    if last_price is not None and true_next_price is not None:
        pred_price = np.asarray(last_price) * np.exp(y_pred_ret)
        perr = pred_price - np.asarray(true_next_price)
        out["mae_price_pkr"] = float(np.mean(np.abs(perr)))
        out["rmse_price_pkr"] = float(np.sqrt(np.mean(perr ** 2)))
    return out


def direction_metrics(y_true_ret, y_pred_ret, prob_up=None) -> dict:
    y_up = (np.asarray(y_true_ret) > 0).astype(int)
    p_up = (np.asarray(y_pred_ret) > 0).astype(int)
    out = {"direction_accuracy": float(np.mean(y_up == p_up)),
           "balanced_accuracy": float(balanced_accuracy_score(y_up, p_up)) if len(np.unique(y_up)) > 1 else 0.5,
           "macro_f1": float(f1_score(y_up, p_up, average="macro", zero_division=0)),
           "majority_baseline_accuracy": float(max(np.mean(y_up), 1 - np.mean(y_up)))}
    if prob_up is not None:
        prob_up = np.clip(np.asarray(prob_up, float), 1e-6, 1 - 1e-6)
        out["brier_score"] = float(np.mean((prob_up - y_up) ** 2))
    return out


def skill_vs_persistence(mae_model: float, mae_persistence: float) -> float:
    """Positive = model beats no-change baseline. Zero/negative = no demonstrated skill."""
    return float(1.0 - mae_model / mae_persistence) if mae_persistence > 0 else 0.0


def interval_metrics(y_true, lower, upper) -> dict:
    y_true, lower, upper = map(lambda a: np.asarray(a, float), (y_true, lower, upper))
    inside = (y_true >= lower) & (y_true <= upper)
    return {"interval_coverage": float(np.mean(inside)), "mean_interval_width": float(np.mean(upper - lower))}
