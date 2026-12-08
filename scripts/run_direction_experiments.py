"""Stage 3 — Direction track, interval recalibration, gate backtest.

Four sections, one protocol (headline splits, selection on VALIDATION
only, test reported once as diagnosis):

  A  Binary direction, tuned INDEPENDENTLY of the regressor: isotonic
     probability calibration fitted on the CALIBRATION split, decision
     threshold tuned on VALIDATION (fine grid, plateau centre — see
     reliability.direction), scored with balanced accuracy / macro F1 /
     Brier / selective accuracy at 0.65 certainty, against the majority
     baseline. This is the approved post-Cycle-3 direction fix, run as
     an experiment across families.
  B  Three-class direction (UP / SIDEWAYS / DOWN): a dedicated
     multiclass Random Forest (same shape as the project's binary RF
     classifier, probabilities averaged over seeds). The sideways band
     tau is chosen on VALIDATION by macro F1 from a small grid.
     Three-class numbers are a different task and are never compared
     with binary accuracy.
  C  Interval recalibration: the pipeline's RollingCalibrator (last-150
     residuals) vs the same calibrator on ALL residuals vs a split-
     conformal interval (reliability.conformal), compared on a forward
     view (fit on train, residuals from validation, scored on the
     calibration split) and on the pipeline's own view (fit on
     train+validation, residuals from calibration, scored on test).
  D  Evidence Gate backtest on the filed Cycle 3 predictions: month by
     month over the test period, the gate's skill condition is applied
     with trailing information only (validation + test-so-far), and the
     NEXT month's realised skill / direction accuracy is recorded per
     label. This isolates the skill condition — the one that decided
     the real Cycle 2/3 labels; freshness/history were satisfied
     throughout, and volatility/width conditions are not in the filed
     predictions, so they are not simulated.

Usage:
    python scripts/run_direction_experiments.py            # full (PC)
    python scripts/run_direction_experiments.py --smoke    # small check
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from stockvision.ai.extras import ProbabilityCalibrator
from stockvision.config import ROOT, SETTINGS
from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer
from stockvision.models.forecasters import (SeedEnsembleForecaster,
                                            make_random_forest, make_stacking_forecaster)
from stockvision.pipeline.train_pipeline import SEEDS
from stockvision.reliability.conformal import SplitConformalCalibrator
from stockvision.reliability.direction import (balanced_accuracy,
                                               three_class_labels,
                                               tune_threshold)
from stockvision.reliability.gate import RollingCalibrator

F = FeatureEngineer.FEATURES
TAUS_FULL = (0.0025, 0.005, 0.0075, 0.01)
TAUS_SMOKE = (0.0025, 0.005)
CLASS_NAMES = ("DOWN", "SIDEWAYS", "UP")


def _make(factory, seeds):
    return SeedEnsembleForecaster(factory, seeds) if len(seeds) > 1 else factory(seeds[0])


# ---------------- A: binary direction ----------------

def _dir_metrics(prob, y_up, threshold) -> dict:
    pred = (np.asarray(prob) >= threshold).astype(int)
    return {"threshold": float(threshold),
            "accuracy": float(np.mean(pred == y_up)),
            "balanced_accuracy": balanced_accuracy(y_up, pred),
            "macro_f1": float(f1_score(y_up, pred, average="macro", zero_division=0)),
            "up_rate": float(np.mean(pred)),
            "brier": ProbabilityCalibrator.brier(prob, y_up)}


def _selective(prob, y_up, level: float = 0.65) -> dict:
    prob = np.asarray(prob, dtype=float)
    mask = np.maximum(prob, 1 - prob) >= level
    if mask.sum() == 0:
        return {"coverage": 0.0, "accuracy": None, "n": 0}
    pred = (prob[mask] >= 0.5).astype(int)
    return {"coverage": float(np.mean(mask)),
            "accuracy": float(np.mean(pred == y_up[mask])),
            "n": int(mask.sum())}


def section_binary(splits, families, smoke) -> dict:
    train, val, cal = splits["train"], splits["validation"], splits["calibration"]
    test = splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
    yv = val["target_up"].to_numpy()
    out: dict = {"validation": {}, "test": {}}
    best_name, best_score = None, -1.0
    for name, (factory, seeds) in families.items():
        model = _make(factory, seeds)
        model.fit(train[F], train["target_return"], train["target_up"])
        calib = ProbabilityCalibrator().fit(model.predict_up_probability(cal[F]),
                                            cal["target_up"])
        p_val = calib.predict(model.predict_up_probability(val[F]))
        tune = tune_threshold(p_val, yv)
        entry = {"threshold_search": tune,
                 "majority_baseline_accuracy": float(max(np.mean(yv), 1 - np.mean(yv))),
                 "at_0.5_raw": _dir_metrics(model.predict_up_probability(val[F]), yv, 0.5),
                 "at_0.5_calibrated": _dir_metrics(p_val, yv, 0.5),
                 "at_tuned": _dir_metrics(p_val, yv, tune["plateau_centre"]),
                 "selective_0.65_validation": _selective(p_val, yv)}
        out["validation"][name] = entry
        print(f"[A:val] {name}: tuned thr {tune['plateau_centre']:.3f}  bal-acc "
              f"{entry['at_tuned']['balanced_accuracy']:.3f} (0.5: "
              f"{entry['at_0.5_calibrated']['balanced_accuracy']:.3f})  selective "
              f"{entry['selective_0.65_validation']['accuracy']} @ "
              f"{entry['selective_0.65_validation']['coverage']:.1%}", flush=True)
        if entry["at_tuned"]["balanced_accuracy"] > best_score:
            best_name, best_score = name, entry["at_tuned"]["balanced_accuracy"]
        if not smoke:
            dev = pd.concat([train, val], ignore_index=True)
            m2 = _make(factory, seeds)
            m2.fit(dev[F], dev["target_return"], dev["target_up"])
            c2 = ProbabilityCalibrator().fit(m2.predict_up_probability(cal[F]),
                                             cal["target_up"])
            p_test = c2.predict(m2.predict_up_probability(test[F]))
            yt = test["target_up"].to_numpy()
            out["test"][name] = {
                "at_tuned_threshold_from_validation":
                    _dir_metrics(p_test, yt, tune["plateau_centre"]),
                "selective_0.65_test": _selective(p_test, yt)}
            print(f"[A:test] {name}: bal-acc "
                  f"{out['test'][name]['at_tuned_threshold_from_validation']['balanced_accuracy']:.3f}",
                  flush=True)
    out["validation_best_family"] = best_name
    return out


# ---------------- B: three-class direction ----------------

def _rf_clf(seed) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=400, max_depth=10,
                                  min_samples_leaf=10, n_jobs=-1,
                                  random_state=seed)


def _three_probs(train_df, eval_df, tau, seeds) -> np.ndarray:
    ytr = three_class_labels(train_df["target_return"], tau)
    probs = []
    for s in seeds:
        clf = _rf_clf(s).fit(train_df[F], ytr)
        p = clf.predict_proba(eval_df[F])
        full = np.zeros((len(eval_df), 3))
        for j, c in enumerate(clf.classes_):
            full[:, int(c)] = p[:, j]
        probs.append(full)
    return np.mean(probs, axis=0)


def _three_metrics(P, y_lab) -> dict:
    pred = P.argmax(axis=1)
    recalls = []
    for c in (0, 1, 2):
        m = y_lab == c
        recalls.append(float(np.mean(pred[m] == c)) if m.sum() else 0.0)
    return {"accuracy": float(np.mean(pred == y_lab)),
            "balanced_accuracy": float(np.mean(recalls)),
            "macro_f1": float(f1_score(y_lab, pred, average="macro", zero_division=0)),
            "per_class_recall": {CLASS_NAMES[c]: recalls[c] for c in (0, 1, 2)},
            "actual_class_shares": {CLASS_NAMES[c]: float(np.mean(y_lab == c))
                                    for c in (0, 1, 2)},
            "predicted_class_shares": {CLASS_NAMES[c]: float(np.mean(pred == c))
                                       for c in (0, 1, 2)}}


def section_three_class(splits, taus, seeds, smoke) -> dict:
    train, val = splits["train"], splits["validation"]
    test = splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
    out: dict = {"validation": {}, "test": {}}
    best_tau, best_f1 = None, -1.0
    for tau in taus:
        yv = three_class_labels(val["target_return"], tau)
        P = _three_probs(train, val, tau, seeds)
        m = _three_metrics(P, yv)
        ytr = three_class_labels(train["target_return"], tau)
        majority_class = int(np.bincount(ytr, minlength=3).argmax())
        m["majority_baseline_accuracy"] = float(np.mean(yv == majority_class))
        out["validation"][str(tau)] = m
        print(f"[B:val] tau={tau}: macro F1 {m['macro_f1']:.3f}  bal-acc "
              f"{m['balanced_accuracy']:.3f}  acc {m['accuracy']:.3f} "
              f"(majority {m['majority_baseline_accuracy']:.3f})", flush=True)
        if m["macro_f1"] > best_f1:
            best_tau, best_f1 = tau, m["macro_f1"]
    out["validation_best_tau"] = best_tau
    if not smoke:
        dev = pd.concat([train, val], ignore_index=True)
        P = _three_probs(dev, test, best_tau, seeds)
        m = _three_metrics(P, three_class_labels(test["target_return"], best_tau))
        out["test"] = {str(best_tau): m}
        print(f"[B:test] tau={best_tau}: macro F1 {m['macro_f1']:.3f}  "
              f"bal-acc {m['balanced_accuracy']:.3f}", flush=True)
    return out


# ---------------- C: interval recalibration ----------------

def _interval_eval(model, resid_df, eval_df) -> dict:
    rp = model.predict_return(resid_df[F])
    resid = resid_df["target_return"].to_numpy() - rp
    ep = model.predict_return(eval_df[F])
    ey = eval_df["target_return"].to_numpy()
    out = {}
    for name, cal in (("rolling_last150", RollingCalibrator(0.90, 150).fit(resid)),
                      ("rolling_all", RollingCalibrator(0.90, 10 ** 9).fit(resid)),
                      ("split_conformal", SplitConformalCalibrator(0.90).fit(resid))):
        if isinstance(cal, SplitConformalCalibrator):
            lo, hi = cal.interval(ep)
        else:
            lo_q, hi_q = np.quantile(cal.residuals_, [0.05, 0.95])
            lo, hi = ep + float(lo_q), ep + float(hi_q)
        out[name] = {"coverage": float(np.mean((ey >= lo) & (ey <= hi))),
                     "mean_width": float(np.mean(hi - lo))}
    return out


def section_intervals(splits, factory, seeds) -> dict:
    train, val, cal = splits["train"], splits["validation"], splits["calibration"]
    test = splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
    m1 = _make(factory, seeds)
    m1.fit(train[F], train["target_return"], train["target_up"])
    forward = _interval_eval(m1, val, cal)
    dev = pd.concat([train, val], ignore_index=True)
    m2 = _make(factory, seeds)
    m2.fit(dev[F], dev["target_return"], dev["target_up"])
    final = _interval_eval(m2, cal, test)
    for view, res in (("forward_on_calibration", forward), ("final_on_test", final)):
        for name, mm in res.items():
            print(f"[C:{view}] {name}: coverage {mm['coverage']:.3f}  "
                  f"width {mm['mean_width']:.4f}", flush=True)
    return {"forward_fit_train_resid_validation_eval_calibration": forward,
            "final_fit_dev_resid_calibration_eval_test": final}


# ---------------- D: gate backtest ----------------

def section_gate_backtest(csv_path: Path) -> dict:
    df = pd.read_csv(csv_path, parse_dates=["date"])
    test_models = [m for m in df[df["split"] == "test"]["model"].unique()
                   if "Persistence" not in m]
    winner = sorted(test_models)[0]
    w = df[df["model"] == winner]
    p = df[df["model"].str.contains("Persistence")]
    key = ["split", "symbol", "date"]
    m = w.merge(p[key + ["pred_return"]], on=key, suffixes=("", "_pers"))
    hist = m[m["split"] != "test"]
    sum_w = float(np.abs(hist["target_return"] - hist["pred_return"]).sum())
    sum_p = float(np.abs(hist["target_return"] - hist["pred_return_pers"]).sum())
    n_hist = int(len(hist))
    test = m[m["split"] == "test"].copy()
    test["month"] = test["date"].dt.to_period("M").astype(str)
    months = []
    for month, g in test.groupby("month", sort=True):
        skill_hist = 1.0 - (sum_w / sum_p) if sum_p else 0.0
        label = "SUPPORTED" if skill_hist > 0 else "CAUTIOUS"
        mae_w = float(np.abs(g["target_return"] - g["pred_return"]).mean())
        mae_p = float(np.abs(g["target_return"] - g["pred_return_pers"]).mean())
        dir_acc = float(np.mean((g["prob_up"] > 0.5) == (g["target_up"] == 1)))
        months.append({
            "month": month, "label": label, "trailing_skill": float(skill_hist),
            "n": int(len(g)), "realised_skill": float(1.0 - mae_w / mae_p),
            "direction_accuracy": dir_acc})
        sum_w += float(np.abs(g["target_return"] - g["pred_return"]).sum())
        sum_p += float(np.abs(g["target_return"] - g["pred_return_pers"]).sum())
        n_hist += int(len(g))
    agg = {}
    for label in ("SUPPORTED", "CAUTIOUS"):
        rows = [r for r in months if r["label"] == label]
        agg[label] = {"months": len(rows),
                      "mean_realised_skill": (float(np.mean([r["realised_skill"] for r in rows]))
                                              if rows else None),
                      "mean_direction_accuracy": (float(np.mean([r["direction_accuracy"] for r in rows]))
                                                  if rows else None)}
    print(f"[D] winner={winner}  months: SUPPORTED {agg['SUPPORTED']['months']} "
          f"(realised skill {agg['SUPPORTED']['mean_realised_skill']}), "
          f"CAUTIOUS {agg['CAUTIOUS']['months']} "
          f"(realised skill {agg['CAUTIOUS']['mean_realised_skill']})", flush=True)
    return {"winner_model": winner, "history_rows_start": int(len(hist)),
            "months": months, "by_label": agg,
            "note": "Skill condition only; freshness/history satisfied throughout; "
                    "volatility/width conditions are not in the filed predictions."}


# ---------------- main ----------------

def run(smoke: bool) -> dict:
    panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
    panel = panel[panel.groupby("symbol")["date"].transform("count")
                  >= SETTINGS.min_rows_per_symbol]
    if smoke:
        panel = panel[panel["date"] <= "2016-12-31"]
    featured = FeatureEngineer().build_panel(panel)
    splits = ChronologicalSplitter(SETTINGS.split).split(featured)
    families = ({"Random Forest": (make_random_forest, (42,))} if smoke else
                {"Random Forest": (make_random_forest, SEEDS),
                 "Stacking": (make_stacking_forecaster, SEEDS)})
    results: dict = {"stage": "3_direction_intervals_gate", "smoke": smoke,
                     "cutoffs": splits["_cutoffs"], "notes": [
                         "Selection on validation only; test is diagnosis.",
                         "Three-class numbers are a different task from binary accuracy.",
                         "Gate backtest isolates the skill condition (see section D docstring)."]}
    results["A_binary"] = section_binary(splits, families, smoke)
    results["B_three_class"] = section_three_class(
        splits, TAUS_SMOKE if smoke else TAUS_FULL, (42,) if smoke else SEEDS, smoke)
    c_factory, c_seeds = (make_random_forest, (42,)) if smoke else (make_stacking_forecaster, SEEDS)
    results["C_intervals"] = section_intervals(splits, c_factory, c_seeds)
    results["D_gate_backtest"] = section_gate_backtest(ROOT / "results" / "predictions.csv")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    res = run(args.smoke)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    out = (ROOT / "results" / "direction_experiments"
           / ("smoke_results.json" if args.smoke else "experiment_results.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print("saved:", out)


if __name__ == "__main__":
    main()
