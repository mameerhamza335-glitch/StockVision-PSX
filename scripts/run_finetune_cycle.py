"""Cycle 4 — fine-tuning cycle, chunked and resumable.

The user asked (2026-11-26) for continued fine-tuning aimed at the best
honest accuracy of RETURN prediction. This runner performs a staged,
validation-only hyperparameter search on the HEADLINE splits (the same
60/15/5/20 chronological split as Cycles 1-3):

  Stage A  per-family coarse search, single seed (42): RF / XGBoost /
           LightGBM hyperparameter variants fitted on TRAIN, scored on
           VALIDATION MAE. (kw tunes the return regressor; direction
           classifiers keep family defaults — same semantics as the
           pipeline's Cycle 2c tuning.)
  Stage B  each family's best Stage-A config AND its baseline config,
           re-scored as seed-ensembles x3 (seeds 42/123/456) on
           validation — seed luck removed before any comparison.
  Stage C  Stacking variants, single seed, fitted with the checkpointed
           manual units (scripts/stacking_manual.py): Ridge alpha
           {1, 50} with baseline members (alpha 10 is the incumbent,
           its seed-42 validation MAE is read from the Cycle 3 results),
           and tuned members (Stage-A best config per family) at
           alpha 10, plus — if the best alpha is not 10 — tuned members
           at that alpha too.
  Stage D  the best Stacking variant is completed to a seed-ensemble
           x3; the best raw ensemble per family goes into a final
           head-to-head against the Cycle 3 incumbent's raw ensemble
           (validation MAE recomputed from results/predictions.csv).
           The best NEW config then gets the shrinkage re-check
           {0.25, 0.5, 0.75} wrapping the ORIGINAL winner (the fixed
           loop pattern), and is promoted ONLY if its final validation
           MAE beats the incumbent winner's filed 0.0132033.
  Stage E  (only when promoted) the new winner is refit on
           train+validation, intervals calibrated on CALIBRATION, and
           evaluated ONCE on test, with per-symbol metrics, gate
           ablation, walk-forward and latest forecasts — the same
           second half as TrainPipeline.run, results written to
           results/finetune_cycle/ (headline results/ untouched).

Selection NEVER uses test. If nothing beats the incumbent on
validation, the incumbent stands and the results file says so — a
report-only outcome, no new test evaluation is burned.

Chunking: every fit is one chunk; Stacking fits are decomposed into
the manual per-member units, so a silent kill (VM restart / memory)
loses at most one small unit. State lives in
results/finetune_cycle/chunks/state.json, saved atomically after
every chunk; the plan is recomputed from state after each chunk, so
conditional chunks (Stage B best configs, the extra Stage C alpha
variant, Stage E) appear exactly when their inputs exist.

Usage:
    .venv/bin/python scripts/run_finetune_cycle.py [--budget-seconds N]
    .venv/bin/python scripts/run_finetune_cycle.py --status
"""
from __future__ import annotations

import argparse, gc, json, os, sys, time
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import joblib
import numpy as np
import pandas as pd

from stockvision.config import SETTINGS
from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer
from stockvision.models import evaluator as ev
from stockvision.models.forecasters import (LightGBMForecaster, PersistenceForecaster,
                                            RandomForestForecaster, SeedEnsembleForecaster,
                                            ShrunkForecaster, StackingForecaster,
                                            XGBoostForecaster)
from stockvision.pipeline.train_pipeline import TrainPipeline
from stockvision.reliability.gate import EvidenceGate, GateThresholds, RollingCalibrator

F = FeatureEngineer.FEATURES
SEEDS = (42, 123, 456)

OUT = ROOT / "results" / "finetune_cycle"
CH = OUT / "chunks"
PREDS = CH / "preds"
DEVMODELS = CH / "devmodels"
MODELS_OUT = ROOT / "models_saved" / "finetune_cycle"
STATE_PATH = CH / "state.json"
LOCK_PATH = CH / "runner.lock"

# ---------------- Stage A grids (kw -> return regressor only) ----------------
RF_CONFIGS = {
    "base": {},
    "d6": {"max_depth": 6},
    "d15": {"max_depth": 15},
    "dnone": {"max_depth": None},
    "leaf5": {"min_samples_leaf": 5},
    "leaf20": {"min_samples_leaf": 20},
    "leaf40": {"min_samples_leaf": 40},
    "mf05": {"max_features": 0.5},
    "n800": {"n_estimators": 800},
}
XGB_CONFIGS = {
    "base": {},
    "d2": {"max_depth": 2},
    "d4": {"max_depth": 4},
    "d5": {"max_depth": 5},
    "lr05": {"learning_rate": 0.05},
    "lr02n800": {"learning_rate": 0.02, "n_estimators": 800},
    "lam1": {"reg_lambda": 1.0},
    "lam10": {"reg_lambda": 10.0},
    "lam20": {"reg_lambda": 20.0},
    "sub1": {"subsample": 1.0},
    "col1": {"colsample_bytree": 1.0},
    "mcw5": {"min_child_weight": 5.0},
}
LGBM_CONFIGS = {
    "base": {},
    "leaves15": {"num_leaves": 15},
    "leaves63": {"num_leaves": 63},
    "lr05": {"learning_rate": 0.05},
    "lr02n800": {"learning_rate": 0.02, "n_estimators": 800},
    "lam1": {"reg_lambda": 1.0},
    "lam10": {"reg_lambda": 10.0},
    "lam20": {"reg_lambda": 20.0},
    "mcs40": {"min_child_samples": 40},
}
FAMILIES = {"rf": (RandomForestForecaster, RF_CONFIGS),
            "xgb": (XGBoostForecaster, XGB_CONFIGS),
            "lgbm": (LightGBMForecaster, LGBM_CONFIGS)}
FAMILY_LABEL = {"rf": "Random Forest", "xgb": "XGBoost", "lgbm": "LightGBM"}

STACK_VARIANTS_BASE = ("a1", "a50", "tuned_a10")  # + conditional tuned_a1 / tuned_a50


# ---------------- state io ----------------
def _save_state(state: dict) -> None:
    CH.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=1, default=str))
    tmp.replace(STATE_PATH)


def _load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"done": [], "durations": {}, "stage_a": {}, "stage_b": {},
            "stage_c": {}, "stage_d": {}, "decision": None, "winner": None}


def _split(name: str) -> pd.DataFrame:
    return pd.read_pickle(CH / f"split_{name}.pkl")


def _mae(y, pred) -> float:
    return float(np.mean(np.abs(np.asarray(y, dtype=float) - np.asarray(pred, dtype=float))))


def _save_preds(key: str, pred, prob) -> None:
    PREDS.mkdir(parents=True, exist_ok=True)
    np.savez(PREDS / f"{key}.npz", pred=np.asarray(pred, dtype=float),
             prob=np.asarray(prob, dtype=float))


def _load_preds(key: str):
    z = np.load(PREDS / f"{key}.npz")
    return z["pred"], z["prob"]


# ---------------- prepare ----------------
def chunk_prepare(state: dict) -> None:
    panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
    panel = panel[panel.groupby("symbol")["date"].transform("count") >= SETTINGS.min_rows_per_symbol]
    featured = FeatureEngineer().build_panel(panel)
    splits = ChronologicalSplitter(SETTINGS.split).split(featured)
    CH.mkdir(parents=True, exist_ok=True)
    featured.to_pickle(CH / "featured.pkl")
    for k in ("train", "validation", "calibration"):
        splits[k].to_pickle(CH / f"split_{k}.pkl")
    test_eval = splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
    test_eval.to_pickle(CH / "split_test_eval.pkl")
    splits["test"].to_pickle(CH / "split_test.pkl")
    latest = (featured.sort_values("date").groupby("symbol").tail(1)
              .reset_index(drop=True))
    latest.to_pickle(CH / "latest_rows.pkl")
    state["cutoffs"] = {k: [str(x) for x in v] for k, v in splits["_cutoffs"].items()}
    state["split_rows"] = {k: int(len(splits[k])) for k in ("train", "validation", "calibration")}
    state["split_rows"]["test_eval"] = int(len(test_eval))
    val = splits["validation"]
    state["persistence_val_mae"] = _mae(val["target_return"], np.zeros(len(val)))
    # Incumbent (Cycle 3 winner) reference numbers, recomputed from the
    # filed predictions so the bar is exact, not remembered.
    inc = {"winner_name": None, "raw_ens_mae": 0.0132046, "final_mae": 0.0132033,
           "seed42_mae": None}
    try:
        res = json.loads((ROOT / "results" / "experiment_results.json").read_text())
        inc["winner_name"] = res["winner_model"]
        rob = res.get("seed_ensemble", {}).get("seed_robustness", {})
        for k, v in rob.items():
            if k.startswith("Stacking") and "per_seed_validation_mae" in v:
                inc["seed42_mae"] = float(v["per_seed_validation_mae"][0])
        preds = pd.read_csv(ROOT / "results" / "predictions.csv")
        vrows = preds[preds["split"] == "validation"]
        raw_name = "Stacking (RF+XGB+LGBM+ET, Ridge meta) [seed-ensemble x3]"
        if raw_name in set(vrows["model"]):
            g = vrows[vrows["model"] == raw_name]
            inc["raw_ens_mae"] = _mae(g["target_return"], g["pred_return"])
        if inc["winner_name"] in set(vrows["model"]):
            g = vrows[vrows["model"] == inc["winner_name"]]
            inc["final_mae"] = _mae(g["target_return"], g["pred_return"])
    except Exception as e:
        inc["note"] = f"incumbent recompute failed, filed constants used: {e}"
    state["incumbent"] = inc
    print(f"[prepare] splits train={len(splits['train'])} val={len(val)} "
          f"cal={len(splits['calibration'])} test_eval={len(test_eval)}; "
          f"persistence val MAE={state['persistence_val_mae']:.6f}; "
          f"incumbent raw={inc['raw_ens_mae']:.6f} final={inc['final_mae']:.6f} "
          f"seed42={inc['seed42_mae']}")


# ---------------- Stage A / B (family fits) ----------------
def _fit_family_pred(fam: str, kw: dict, seed: int, fit_df, pred_df):
    Cls = FAMILIES[fam][0]
    model = Cls(seed, **kw).fit(fit_df[F], fit_df["target_return"], fit_df["target_up"])
    return model.predict_return(pred_df[F]), model.predict_up_probability(pred_df[F])


def chunk_a(state: dict, fam: str, cfg: str) -> None:
    kw = FAMILIES[fam][1][cfg]
    train, val = _split("train"), _split("validation")
    pred, prob = _fit_family_pred(fam, kw, 42, train, val)
    _save_preds(f"a_{fam}_{cfg}", pred, prob)
    mae = _mae(val["target_return"], pred)
    state.setdefault("stage_a", {}).setdefault(fam, {})[cfg] = {"kw": kw, "mae": mae}
    print(f"[A {fam}/{cfg}] val MAE={mae:.6f} kw={kw}")


def _best_cfg(state: dict, fam: str) -> str:
    scores = state["stage_a"][fam]
    return min(scores, key=lambda c: scores[c]["mae"])


def chunk_b_fit(state: dict, fam: str, which: str, seed: int) -> None:
    cfg = _best_cfg(state, fam) if which == "best" else "base"
    kw = FAMILIES[fam][1][cfg]
    train, val = _split("train"), _split("validation")
    pred, prob = _fit_family_pred(fam, kw, seed, train, val)
    _save_preds(f"b_{fam}_{which}_{seed}", pred, prob)
    print(f"[B {fam}/{which} seed={seed}] fitted (cfg={cfg})")


def chunk_b_score(state: dict, fam: str, which: str) -> None:
    val = _split("validation")
    preds, probs = [], []
    for s in SEEDS:
        p, q = _load_preds(f"b_{fam}_{which}_{s}")
        preds.append(p); probs.append(q)
    pred, prob = np.mean(preds, axis=0), np.mean(probs, axis=0)
    _save_preds(f"ens_{fam}_{which}", pred, prob)
    cfg = _best_cfg(state, fam) if which == "best" else "base"
    mae = _mae(val["target_return"], pred)
    state.setdefault("stage_b", {}).setdefault(fam, {})[which] = {
        "cfg": cfg, "kw": FAMILIES[fam][1][cfg], "mae": mae,
        "per_seed_mae": [_mae(val["target_return"], p) for p in preds]}
    print(f"[B {fam}/{which}] seed-ensemble val MAE={mae:.6f} (cfg={cfg})")


# ---------------- Stage C / D (stacking via manual units) ----------------
def _tuned_overrides(state: dict) -> dict:
    """Stage-A best config per family as Stacking member overrides."""
    ov = {}
    for fam in ("rf", "xgb", "lgbm"):
        ov[fam] = FAMILIES[fam][1][_best_cfg(state, fam)]
    return ov


def _stack_variant(state: dict, v: str):
    """(ridge_alpha, member_overrides) for a Stage C/D variant name."""
    if v == "a1":
        return 1.0, None
    if v == "a50":
        return 50.0, None
    if v == "tuned_a10":
        return 10.0, _tuned_overrides(state)
    if v == "tuned_a1":
        return 1.0, _tuned_overrides(state)
    if v == "tuned_a50":
        return 50.0, _tuned_overrides(state)
    raise ValueError(f"unknown stacking variant {v}")


def _extra_variant(state: dict) -> str | None:
    """The conditional 4th variant: tuned members at the best baseline
    alpha, when that alpha is not 10 (10 is already covered by
    tuned_a10). Decided once a1, a50 and tuned_a10 are all scored."""
    sc = state.get("stage_c", {})
    if not all(v in sc for v in STACK_VARIANTS_BASE):
        return None
    seed42 = state["incumbent"].get("seed42_mae")
    cands = {1.0: sc["a1"]["mae"], 50.0: sc["a50"]["mae"]}
    if seed42 is not None:
        cands[10.0] = seed42
    best_alpha = min(cands, key=lambda a: cands[a])
    if best_alpha == 10.0:
        return None
    return f"tuned_a{int(best_alpha)}"


def _stack_unit(state: dict, stage: str, variant: str, seed: int, unit: str,
                fit_name: str, pred_name: str) -> None:
    """One checkpointable unit of a manual stacking fit.

    stage 'c': fit on train, predict validation, dir stack_c_<variant>
    stage 'd': fit on train, predict validation, dir stack_d_<seed>
               (variant = the Stage-D winning variant)
    stage 'e': fit on dev (train+validation), predict
               cal+test_eval+latest, dir devstack_<seed>
    unit: 'oof_<member>_f<fold>' | 'meta' | 'reg_<member>' | 'clf_<member>'
    """
    import stacking_manual as sm
    alpha, overrides = _stack_variant(state, variant)
    fit_df = _split(fit_name)
    if stage == "e":
        fit_df = pd.concat([_split("train"), _split("validation")], ignore_index=True)
    if stage == "e":
        pred_df = pd.concat([_split("calibration"), _split("test_eval"),
                             pd.read_pickle(CH / "latest_rows.pkl")], ignore_index=True)
        out_dir = CH / f"devstack_{seed}"
    elif stage == "d":
        pred_df = _split(pred_name)
        out_dir = CH / f"stack_d_{seed}"
    else:
        pred_df = _split(pred_name)
        out_dir = CH / f"stack_c_{variant}"
    if unit.startswith("oof_"):
        _, member, fpart = unit.split("_")
        sm.fit_oof_unit(seed, member, int(fpart[1:]), fit_df[F],
                        fit_df["target_return"], out_dir, overrides=overrides)
    elif unit == "meta":
        sm.fit_meta_unit(fit_df["target_return"], out_dir, alpha=alpha)
    elif unit.startswith("reg_"):
        sm.fit_final_reg_unit(seed, unit[4:], fit_df[F], fit_df["target_return"],
                              pred_df[F], out_dir, overrides=overrides)
    elif unit.startswith("clf_"):
        sm.fit_clf_unit(seed, unit[4:], fit_df[F], fit_df["target_up"],
                        pred_df[F], out_dir, overrides=overrides)
    else:
        raise ValueError(f"unknown stacking unit {unit}")
    gc.collect()


def _stack_score(state: dict, stage: str, variant: str, seed: int) -> None:
    import stacking_manual as sm
    val = _split("validation")
    if stage == "c":
        out_dir = CH / f"stack_c_{variant}"
        pred, prob = sm.combine_saved_predictions(out_dir)
        _save_preds(f"c_{variant}", pred, prob)
        alpha, overrides = _stack_variant(state, variant)
        mae = _mae(val["target_return"], pred)
        state.setdefault("stage_c", {})[variant] = {
            "alpha": alpha, "overrides": overrides, "mae": mae}
        print(f"[C {variant}] single-seed val MAE={mae:.6f} alpha={alpha}")
    elif stage == "d":
        out_dir = CH / f"stack_d_{seed}"
        pred, prob = sm.combine_saved_predictions(out_dir)
        _save_preds(f"d_{seed}", pred, prob)
        print(f"[D seed={seed}] fitted (variant={variant})")
    else:
        raise ValueError(stage)


def _best_stack_variant(state: dict) -> str:
    sc = state["stage_c"]
    return min(sc, key=lambda v: sc[v]["mae"])


def chunk_score_d(state: dict) -> None:
    val = _split("validation")
    v = _best_stack_variant(state)
    keys = [f"c_{v}"] + [f"d_{s}" for s in SEEDS[1:]]
    preds, probs = [], []
    for k in keys:
        p, q = _load_preds(k)
        preds.append(p); probs.append(q)
    pred, prob = np.mean(preds, axis=0), np.mean(probs, axis=0)
    _save_preds("ens_stacking_best", pred, prob)
    mae = _mae(val["target_return"], pred)
    alpha, overrides = _stack_variant(state, v)
    state["stage_d"] = {"variant": v, "alpha": alpha, "overrides": overrides,
                        "mae": mae,
                        "per_seed_mae": [_mae(val["target_return"], p) for p in preds]}
    print(f"[D] stacking seed-ensemble val MAE={mae:.6f} (variant={v})")


# ---------------- selection ----------------
def chunk_select(state: dict) -> None:
    """Final head-to-head on VALIDATION only, shrinkage re-check, and
    the promotion decision vs the Cycle 3 incumbent."""
    val = _split("validation")
    y = val["target_return"]
    finalists = {}
    for fam in FAMILIES:
        finalists[fam] = {"kind": "family", "mae": state["stage_b"][fam]["best"]["mae"],
                          "kw": state["stage_b"][fam]["best"]["kw"],
                          "ens_key": f"ens_{fam}_best"}
    finalists["stacking"] = {"kind": "stacking", "mae": state["stage_d"]["mae"],
                             "alpha": state["stage_d"]["alpha"],
                             "overrides": state["stage_d"]["overrides"],
                             "ens_key": "ens_stacking_best"}
    best_key = min(finalists, key=lambda k: finalists[k]["mae"])
    inc = state["incumbent"]
    cand = finalists[best_key]
    decision = {"finalists": {k: v["mae"] for k, v in finalists.items()},
                "incumbent_raw_mae": inc["raw_ens_mae"],
                "incumbent_final_mae": inc["final_mae"],
                "best_new": best_key, "best_new_raw_mae": cand["mae"]}
    if cand["mae"] >= inc["raw_ens_mae"]:
        decision["promoted"] = False
        decision["reason"] = ("no new config beat the incumbent's raw ensemble "
                              "on validation; incumbent stands, no new test evaluation")
        state["decision"] = decision
        print(f"[select] no promotion: best new {best_key} {cand['mae']:.6f} "
              f">= incumbent raw {inc['raw_ens_mae']:.6f}")
        return
    pred, _ = _load_preds(cand["ens_key"])
    shrink = {1.0: cand["mae"]}
    for factor in (0.25, 0.5, 0.75):
        shrink[factor] = _mae(y, factor * pred)
    best_factor = min(shrink, key=lambda f: shrink[f])
    decision["shrinkage"] = {str(f): m for f, m in shrink.items()}
    decision["best_factor"] = best_factor
    decision["candidate_final_mae"] = shrink[best_factor]
    if shrink[best_factor] < inc["final_mae"]:
        decision["promoted"] = True
        decision["reason"] = ("candidate (after shrinkage re-check) beats the "
                              "incumbent winner's validation MAE")
        w = dict(cand)
        w["factor"] = best_factor
        w["val_mae"] = shrink[best_factor]
        w["ens_key"] = cand["ens_key"]
        state["winner"] = w
        print(f"[select] PROMOTED {best_key}: raw={cand['mae']:.6f} "
              f"factor={best_factor} final={shrink[best_factor]:.6f} "
              f"< incumbent {inc['final_mae']:.6f}")
    else:
        decision["promoted"] = False
        decision["reason"] = ("best new config beat the incumbent raw ensemble "
                              "but not its shrunk validation MAE; incumbent stands")
        print(f"[select] no promotion after shrinkage: {shrink[best_factor]:.6f} "
              f">= incumbent final {inc['final_mae']:.6f}")
    state["decision"] = decision


# ---------------- Stage E (promoted winner only) ----------------
def chunk_e_family_fit(state: dict, seed: int) -> None:
    """Dev refit of one seed of a promoted family winner."""
    w = state["winner"]
    fam = state["decision"]["best_new"]
    Cls = FAMILIES[fam][0]
    dev = pd.concat([_split("train"), _split("validation")], ignore_index=True)
    cal, test, latest = _split("calibration"), _split("test_eval"), pd.read_pickle(CH / "latest_rows.pkl")
    model = Cls(seed, **w["kw"]).fit(dev[F], dev["target_return"], dev["target_up"])
    DEVMODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, DEVMODELS / f"member_{seed}.joblib")
    np.savez(CH / f"member_dev_{seed}.npz",
             cal_pred=model.predict_return(cal[F]),
             test_pred=model.predict_return(test[F]),
             test_prob=model.predict_up_probability(test[F]),
             latest_pred=model.predict_return(latest[F]),
             latest_prob=model.predict_up_probability(latest[F]))
    state.setdefault("dev_base_rates", {})[str(seed)] = float(model.base_rate_)
    print(f"[E {fam} seed={seed}] dev refit done")


def _inject_stacking(state: dict, seed: int):
    """Rebuild a genuine StackingForecaster around the manually fitted
    dev members (same injection the recent-split runner verified:
    parity ~1e-16, joblib round-trip clean)."""
    import stacking_manual as sm
    w = state["winner"]
    dev = pd.concat([_split("train"), _split("validation")], ignore_index=True)
    base_rate = float(np.mean(dev["target_up"]))
    manual = sm.load_manual_stacking(CH / f"devstack_{seed}", seed=seed, base_rate=base_rate)
    model = StackingForecaster(seed, ridge_alpha=w["alpha"], member_overrides=w["overrides"])
    reg = model._make_reg()
    reg.estimators_ = manual._reg.members
    reg.final_estimator_ = manual._reg.meta_
    reg.stack_method_ = ["predict"] * len(reg.estimators_)
    reg.feature_names_in_ = np.asarray(F, dtype=object)
    model._reg = reg
    model._clf = manual._clf
    model.base_rate_ = base_rate
    return model, base_rate


def chunk_build_e(state: dict) -> None:
    """Assemble the dev seed-ensemble's cal/test/latest arrays (winner
    shrinkage factor applied) and save the member joblibs."""
    import stacking_manual as sm
    w = state["winner"]
    factor = w["factor"]
    cal, test, latest = _split("calibration"), _split("test_eval"), pd.read_pickle(CH / "latest_rows.pkl")
    n_cal, n_test = len(cal), len(test)
    DEVMODELS.mkdir(parents=True, exist_ok=True)
    cal_preds, test_preds, test_probs, latest_preds, latest_probs = [], [], [], [], []
    base_rates = {}
    if w["kind"] == "stacking":
        X_pred = pd.concat([cal[F], test[F], latest[F]], ignore_index=True)
        for s in SEEDS:
            pred_all, prob_all = sm.combine_saved_predictions(CH / f"devstack_{s}")
            cal_preds.append(pred_all[:n_cal]); test_preds.append(pred_all[n_cal:n_cal + n_test])
            test_probs.append(prob_all[n_cal:n_cal + n_test])
            latest_preds.append(pred_all[n_cal + n_test:]); latest_probs.append(prob_all[n_cal + n_test:])
            model, br = _inject_stacking(state, s)
            joblib.dump(model, DEVMODELS / f"member_{s}.joblib")
            base_rates[str(s)] = br
    else:
        for s in SEEDS:
            z = np.load(CH / f"member_dev_{s}.npz")
            cal_preds.append(z["cal_pred"]); test_preds.append(z["test_pred"])
            test_probs.append(z["test_prob"]); latest_preds.append(z["latest_pred"])
            latest_probs.append(z["latest_prob"])
            base_rates[str(s)] = state["dev_base_rates"][str(s)]
    np.savez(CH / "test_arrays.npz",
             cal_pred=factor * np.mean(cal_preds, axis=0),
             test_pred=factor * np.mean(test_preds, axis=0),
             test_prob=np.mean(test_probs, axis=0),
             latest_pred=factor * np.mean(latest_preds, axis=0),
             latest_prob=np.mean(latest_probs, axis=0))
    state["dev_base_rates"] = base_rates
    print(f"[E build] dev ensemble arrays saved (factor={factor})")


def _calibrator(state: dict) -> RollingCalibrator:
    z = np.load(CH / "test_arrays.npz")
    cal = _split("calibration")
    residuals = cal["target_return"].to_numpy() - z["cal_pred"]
    return RollingCalibrator(SETTINGS.interval_level, SETTINGS.calibration_window).fit(residuals)


def chunk_calibrate(state: dict) -> None:
    z = np.load(CH / "test_arrays.npz")
    cal = _split("calibration")
    residuals = cal["target_return"].to_numpy() - z["cal_pred"]
    np.savez(CH / "cal_residuals.npz", residuals=residuals)
    print(f"[calibrate] {len(residuals)} calibration residuals saved")


def chunk_test_eval(state: dict) -> None:
    z = np.load(CH / "test_arrays.npz")
    test = _split("test_eval")
    pred, prob = z["test_pred"], z["test_prob"]
    calibrator = _calibrator(state)
    m = ev.regression_metrics(test["target_return"], pred, test["adj_close"],
                              test["adj_close"] * np.exp(test["target_return"]))
    m.update(ev.direction_metrics(test["target_return"], pred, prob))
    up = (test["target_return"] > 0).astype(int)
    from sklearn.metrics import balanced_accuracy_score as _bas
    m["direction_accuracy_classifier"] = float(np.mean(((prob > 0.5).astype(int)) == up))
    m["balanced_accuracy_classifier"] = float(_bas(up, (prob > 0.5).astype(int)))
    pers = ev.regression_metrics(test["target_return"], np.zeros(len(test)))
    m["skill_vs_persistence"] = ev.skill_vs_persistence(m["mae_return"], pers["mae_return"])
    lows, highs = [], []
    for p in pred:
        lo, hi, _ = calibrator.interval(float(p)); lows.append(lo); highs.append(hi)
    m.update(ev.interval_metrics(test["target_return"], lows, highs))
    per_symbol = []
    for sym, g in test.groupby("symbol"):
        pos = [test.index.get_loc(i) for i in g.index]
        pm = ev.regression_metrics(g["target_return"], pred[pos])
        pm.update(ev.direction_metrics(g["target_return"], pred[pos]))
        pp = ev.regression_metrics(g["target_return"], np.zeros(len(g)))
        pm["skill_vs_persistence"] = ev.skill_vs_persistence(pm["mae_return"], pp["mae_return"])
        per_symbol.append({"symbol": sym, **pm})
    state["test_metrics"] = m
    state["persistence_test_mae"] = pers["mae_return"]
    state["per_symbol_test"] = per_symbol
    print(f"[test] MAE={m['mae_return']:.6f} skill={m['skill_vs_persistence']:.4f} "
          f"dirClf={m['direction_accuracy_classifier']:.3f} cov={m['interval_coverage']:.3f}")


def chunk_gate_ablation(state: dict) -> None:
    z = np.load(CH / "test_arrays.npz")
    test = _split("test_eval")
    pred = z["test_pred"]
    calibrator = _calibrator(state)
    recent_skill = ev.skill_vs_persistence(state["winner"]["val_mae"],
                                           state["persistence_val_mae"])
    featured = pd.read_pickle(CH / "featured.pkl")
    thresholds = GateThresholds.from_validation([recent_skill], [],
                                                test["vol_regime"].dropna().values)
    gate = EvidenceGate(thresholds)
    shown_err, shown = [], 0
    for i, (_, row) in enumerate(test.iterrows()):
        lo, hi, width = calibrator.interval(float(pred[i]))
        dec = gate.decide(data_fresh=True,
                          history_rows=int((featured["symbol"] == row["symbol"]).sum()),
                          recent_skill=recent_skill, current_vol=float(row["vol_regime"]),
                          interval_width=width, typical_width=calibrator.typical_width)
        if dec.show_forecast:
            shown += 1; shown_err.append(abs(pred[i] - row["target_return"]))
    state["gate_ablation"] = {
        "A_best_model_only": {"coverage": 1.0, "mae_return": state["test_metrics"]["mae_return"]},
        "C_full_evidence_gate": {"coverage": float(shown / max(len(test), 1)),
                                 "mae_return": float(np.mean(shown_err)) if shown_err else None}}
    print(f"[gate] coverage={state['gate_ablation']['C_full_evidence_gate']['coverage']:.3f}")


def chunk_wf_fold(state: dict, k: int) -> None:
    """One walk-forward fold (same design as the pipeline: fold-best of
    XGBoost/LightGBM refit on expanding data)."""
    test = _split("test")
    test_dates = np.sort(test["date"].unique())
    fold_size = len(test_dates) // 5
    fold_dates = test_dates[k * fold_size:(k + 1) * fold_size] if k < 4 else test_dates[4 * fold_size:]
    all_data = pd.concat([_split("train"), _split("validation"), _split("calibration"), test])
    tr = all_data[all_data["date"] < fold_dates.min()].dropna(subset=["target_return"])
    te = all_data[all_data["date"].isin(fold_dates)].dropna(subset=["target_return"])
    best = None
    for Cls in (XGBoostForecaster, LightGBMForecaster):
        m = Cls(SETTINGS.seed).fit(tr[F], tr["target_return"], tr["target_up"])
        s = TrainPipeline._score(m, te)
        if best is None or s["mae_return"] < best["mae_return"]:
            best = {**s, "model": m.name}
    pers = ev.regression_metrics(te["target_return"], np.zeros(len(te)))
    best["skill_vs_persistence"] = ev.skill_vs_persistence(best["mae_return"], pers["mae_return"])
    fold = {"fold": k + 1, "test_dates": f"{fold_dates.min()}..{fold_dates.max()}", **best}
    state.setdefault("wf_folds", []).append(fold)
    print(f"[wf fold {k+1}] {best['model']} MAE={best['mae_return']:.6f} skill={best['skill_vs_persistence']:.4f}")


def _winner_name(state: dict) -> str:
    w = state["winner"]
    dec = state["decision"]
    base = dec["best_new"]
    if w["kind"] == "stacking":
        name = f"Stacking (tuned variant {state['stage_d']['variant']}) [seed-ensemble x3]"
    else:
        name = f"{FAMILY_LABEL[base]} tuned {w['kw']} [seed-ensemble x3]"
    if w["factor"] != 1.0:
        name += f" x{w['factor']}"
    return name


def _winner_object(state: dict):
    """Rebuild the fitted winner (seed-ensemble of dev members, shrunk
    if applicable) from the saved member joblibs."""
    w = state["winner"]
    dec = state["decision"]
    if w["kind"] == "stacking":
        factory = partial(StackingForecaster, ridge_alpha=w["alpha"],
                          member_overrides=w["overrides"])
        label = "Stacking (RF+XGB+LGBM+ET, Ridge meta)"
    else:
        Cls = FAMILIES[dec["best_new"]][0]
        factory = partial(Cls, **w["kw"])
        label = FAMILY_LABEL[dec["best_new"]]
    ens = SeedEnsembleForecaster(factory, SEEDS, label=label)
    ens.members = [joblib.load(DEVMODELS / f"member_{s}.joblib") for s in SEEDS]
    ens.base_rate_ = float(np.mean([state["dev_base_rates"][str(s)] for s in SEEDS]))
    if w["factor"] != 1.0:
        return ShrunkForecaster(ens, w["factor"])
    return ens


def chunk_assemble(state: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    dec = state["decision"]
    inc = state["incumbent"]
    frames = []
    val = _split("validation")
    # Validation frames: persistence + every finalist ensemble + (if
    # promoted) the winner's final shrunk configuration.
    pers_train = _split("train")
    pers_val = PersistenceForecaster(SEEDS[0]).fit(pers_train[F], pers_train["target_return"],
                                                   pers_train["target_up"])
    frames.append(TrainPipeline._pred_frame("Persistence (baseline)", "validation", val,
                                            np.zeros(len(val)),
                                            pers_val.predict_up_probability(val[F])))
    for key, label in (("ens_rf_best", "Random Forest tuned [seed-ensemble x3]"),
                       ("ens_xgb_best", "XGBoost tuned [seed-ensemble x3]"),
                       ("ens_lgbm_best", "LightGBM tuned [seed-ensemble x3]"),
                       ("ens_stacking_best", "Stacking tuned [seed-ensemble x3]")):
        p, q = _load_preds(key)
        frames.append(TrainPipeline._pred_frame(label, "validation", val, p, q))
    finetune_block = {
        "stage_a": state.get("stage_a", {}), "stage_b": state.get("stage_b", {}),
        "stage_c": state.get("stage_c", {}), "stage_d": state.get("stage_d", {}),
        "decision": dec, "incumbent": inc,
        "persistence_validation_mae": state["persistence_val_mae"],
        "note": ("Cycle 4 fine-tuning: staged validation-only search. Selection "
                 "never used test. Test metrics below are a disclosed "
                 "re-evaluation on the same test period used by Cycles 2-3.")}
    if not dec["promoted"]:
        old = json.loads((ROOT / "results" / "experiment_results.json").read_text())
        results = {"winner_model": inc["winner_name"] + " (incumbent retained by Cycle 4)",
                   "leaderboard_validation": old["leaderboard_validation"],
                   "tuning_log": old["tuning_log"], "test_metrics": old["test_metrics"],
                   "persistence_test_mae": old["persistence_test_mae"],
                   "per_symbol_test": old["per_symbol_test"],
                   "gate_ablation": old["gate_ablation"], "walk_forward": old["walk_forward"],
                   "forecasts": old["forecasts"], "split_cutoffs": state["cutoffs"],
                   "runtime_seconds": round(sum(state["durations"].values()), 1),
                   "seed": SETTINGS.seed, "features": F,
                   "finetune": finetune_block, "predictions_file": "predictions.csv"}
        (OUT / "experiment_results.json").write_text(json.dumps(results, indent=2, default=str))
        pd.concat(frames, ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
        print("[assemble] incumbent retained — report-only results written")
        print("STATUS: COMPLETE")
        return
    # Promoted: full second half.
    w = state["winner"]
    winner = _winner_object(state)
    winner_name = _winner_name(state)
    z = np.load(CH / "test_arrays.npz")
    test = _split("test_eval")
    frames.append(TrainPipeline._pred_frame(winner_name, "validation", val,
                                            *_load_preds(w["ens_key"])))
    # Apply the shrinkage factor to the winner's validation frame.
    fr = frames[-1]
    fr["pred_return"] = fr["pred_return"] * w["factor"]
    frames[-1] = fr
    frames.append(TrainPipeline._pred_frame(winner_name, "test", test,
                                            z["test_pred"], z["test_prob"]))
    frames.append(TrainPipeline._pred_frame("Persistence (baseline)", "test", test,
                                            np.zeros(len(test)),
                                            np.full(len(test), float(np.mean(_split("train")["target_up"])))))
    folds = sorted(state.get("wf_folds", []), key=lambda f: f["fold"])
    wf = {"folds": folds,
          "mean_mae": float(np.mean([f["mae_return"] for f in folds])),
          "mean_skill_vs_persistence": float(np.mean([f["skill_vs_persistence"] for f in folds])),
          "mean_direction_accuracy": float(np.mean([f["direction_accuracy"] for f in folds])),
          "mean_balanced_accuracy": float(np.mean([f["balanced_accuracy"] for f in folds]))}
    # Latest forecasts with the dev-refit winner.
    calibrator = _calibrator(state)
    recent_skill = ev.skill_vs_persistence(w["val_mae"], state["persistence_val_mae"])
    featured = pd.read_pickle(CH / "featured.pkl")
    test_full = _split("test")
    thresholds = GateThresholds.from_validation([recent_skill], [],
                                                test_full["vol_regime"].dropna().values)
    gate = EvidenceGate(thresholds)
    forecasts = []
    latest = pd.read_pickle(CH / "latest_rows.pkl")
    zlat = np.load(CH / "test_arrays.npz")
    for i, (_, row) in enumerate(latest.iterrows()):
        pred = float(zlat["latest_pred"][i]); prob = float(zlat["latest_prob"][i])
        lo, hi, width = calibrator.interval(pred)
        dec_gate = gate.decide(data_fresh=True,
                               history_rows=int((featured["symbol"] == row["symbol"]).sum()),
                               recent_skill=recent_skill, current_vol=float(row["vol_regime"]),
                               interval_width=width, typical_width=calibrator.typical_width)
        price = float(row["adj_close"])
        forecasts.append({"symbol": row["symbol"], "sector": SETTINGS.sectors.get(row["symbol"], ""),
                          "as_of": str(row["date"].date()), "last_close_pkr": round(price, 2),
                          "predicted_return": round(pred, 5) if dec_gate.show_forecast else None,
                          "predicted_price_pkr": round(price * float(np.exp(pred)), 2) if dec_gate.show_forecast else None,
                          "direction": ("UP" if pred > 0 else "DOWN") if dec_gate.show_forecast else None,
                          "prob_up": round(prob, 3), "interval_90_return": [round(lo, 5), round(hi, 5)],
                          "status": dec_gate.status, "reasons": dec_gate.reasons})
    results = {"winner_model": winner_name,
               "leaderboard_validation": [], "tuning_log": [],
               "test_metrics": state["test_metrics"],
               "persistence_test_mae": state["persistence_test_mae"],
               "per_symbol_test": state["per_symbol_test"],
               "gate_ablation": state["gate_ablation"], "walk_forward": wf,
               "forecasts": forecasts, "split_cutoffs": state["cutoffs"],
               "runtime_seconds": round(sum(state["durations"].values()), 1),
               "seed": SETTINGS.seed, "features": F,
               "seed_ensemble": {"seeds": list(SEEDS)},
               "finetune": finetune_block, "predictions_file": "predictions.csv"}
    (OUT / "experiment_results.json").write_text(json.dumps(results, indent=2, default=str))
    pd.concat(frames, ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
    final_path = MODELS_OUT / "winner_model.joblib"
    tmp_path = MODELS_OUT / "winner_model.joblib.tmp"
    try:
        joblib.dump(winner, tmp_path)
        tmp_path.replace(final_path)
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        print(f"[assemble] model dump failed, no model file written: {e}")
    manifest = {"experiment": "cycle4_finetune", "seed": SETTINGS.seed,
                "winner": winner_name, "split_cutoffs": state["cutoffs"],
                "features": F, "test_metrics": state["test_metrics"]}
    (OUT / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"[assemble] promoted winner saved: {winner_name}")
    print("STATUS: COMPLETE")


# ---------------- plan / dispatch / main ----------------
from stacking_manual import MEMBER_NAMES as MEMBERS


def _stack_chunk_ids(prefix: str, tag: str) -> list:
    """The 21 fit-unit chunk ids + score id for one stacking fit.
    prefix 'c': tag = variant; 'd'/'e': tag = seed."""
    ids = [f"{prefix}_{tag}_oof_{m}_f{f}" for m in MEMBERS for f in range(3)]
    ids.append(f"{prefix}_{tag}_meta")
    ids += [f"{prefix}_{tag}_reg_{m}" for m in MEMBERS]
    ids += [f"{prefix}_{tag}_clf_{m}" for m in MEMBERS]
    return ids


def build_plan(state: dict) -> list:
    done = set(state["done"])
    if "prepare" not in done:
        return ["prepare"]
    plan: list = []
    # Stage A
    for fam, (_, cfgs) in FAMILIES.items():
        for cfg in cfgs:
            plan.append(f"a_{fam}_{cfg}")
    a_done = {fam: all(f"a_{fam}_{c}" in done for c in cfgs)
              for fam, (_, cfgs) in FAMILIES.items()}
    # Stage B
    for fam in FAMILIES:
        if not a_done[fam]:
            continue
        for which in ("best", "base"):
            for s in SEEDS:
                plan.append(f"b_{fam}_{which}_{s}")
            plan.append(f"score_b_{fam}_{which}")
    b_done = all(f"score_b_{fam}_{w}" in done for fam in FAMILIES for w in ("best", "base"))
    if not b_done:
        return plan
    # Stage C
    variants = list(STACK_VARIANTS_BASE)
    extra = _extra_variant(state)
    if extra:
        variants.append(extra)
    for v in variants:
        plan += _stack_chunk_ids("c", v)
        plan.append(f"score_c_{v}")
    c_done = all(f"score_c_{v}" in done for v in variants)
    # The extra variant is only decidable after the base three are
    # scored; if it has not been decided yet, stop the plan at Stage C.
    if not c_done or (extra is None and not all(
            f"score_c_{v}" in done for v in STACK_VARIANTS_BASE)):
        return plan
    if extra is None and _extra_variant(state) is not None:
        return plan  # plan again next invocation; extra variant appears then
    # Stage D
    for s in SEEDS[1:]:
        plan += _stack_chunk_ids("d", str(s))
        plan.append(f"score_d_{s}")
    plan.append("score_d")
    if "score_d" not in done:
        return plan
    plan.append("select")
    if "select" not in done:
        return plan
    # Stage E or report-only assemble
    if state["decision"] and state["decision"]["promoted"]:
        w = state["winner"]
        if w["kind"] == "stacking":
            for s in SEEDS:
                plan += _stack_chunk_ids("e", str(s))
        else:
            for s in SEEDS:
                plan.append(f"e_fit_{s}")
        plan += ["build_e", "calibrate", "test_eval", "gate_ablation"]
        plan += [f"wf_fold{k}" for k in range(5)]
    plan.append("assemble")
    return plan


def run_chunk(state: dict, cid: str) -> None:
    if cid == "prepare":
        chunk_prepare(state)
    elif cid == "assemble":
        chunk_assemble(state)
    elif cid == "build_e":
        chunk_build_e(state)
    elif cid == "calibrate":
        chunk_calibrate(state)
    elif cid == "test_eval":
        chunk_test_eval(state)
    elif cid == "gate_ablation":
        chunk_gate_ablation(state)
    elif cid == "select":
        chunk_select(state)
    elif cid == "score_d":
        chunk_score_d(state)
    elif cid.startswith("score_b_"):
        _, _, fam, which = cid.split("_")
        chunk_b_score(state, fam, which)
    elif cid.startswith("score_c_"):
        _stack_score(state, "c", cid[len("score_c_"):], 42)
    elif cid.startswith("score_d_"):
        _stack_score(state, "d", _best_stack_variant(state), int(cid.split("_")[2]))
    elif cid.startswith("wf_fold"):
        chunk_wf_fold(state, int(cid[len("wf_fold"):]))
    elif cid.startswith("e_fit_"):
        chunk_e_family_fit(state, int(cid.split("_")[2]))
    elif cid.startswith("a_"):
        _, fam, cfg = cid.split("_")
        chunk_a(state, fam, cfg)
    elif cid.startswith("b_"):
        _, fam, which, seed = cid.split("_")
        chunk_b_fit(state, fam, which, int(seed))
    elif cid.startswith("c_"):
        rest = cid[2:]
        for v in ("tuned_a10", "tuned_a50", "tuned_a1", "a50", "a1"):
            if rest.startswith(v + "_"):
                _stack_unit(state, "c", v, 42, rest[len(v) + 1:], "train", "validation")
                return
        raise ValueError(f"unparsable chunk {cid}")
    elif cid.startswith("d_"):
        _, seed, *unit_parts = cid.split("_")
        _stack_unit(state, "d", _best_stack_variant(state), int(seed),
                    "_".join(unit_parts), "train", "validation")
    elif cid.startswith("e_"):
        _, seed, *unit_parts = cid.split("_")
        _stack_unit(state, "e", state["stage_d"]["variant"], int(seed),
                    "_".join(unit_parts), "train", "validation")
    else:
        raise ValueError(f"unknown chunk {cid}")


def _acquire_lock() -> bool:
    CH.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            pid = int(LOCK_PATH.read_text().strip())
            os.kill(pid, 0)
            return False  # a live runner holds the lock
        except (ProcessLookupError, ValueError):
            LOCK_PATH.unlink(missing_ok=True)
            return _acquire_lock()
        except PermissionError:
            return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-seconds", type=int, default=20000)
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    state = _load_state()
    if args.status:
        plan = build_plan(state)
        pending = [c for c in plan if c not in set(state["done"])]
        print(f"STATUS: {len(state['done'])} chunks done; "
              f"next: {pending[0] if pending else 'none'}; "
              f"decision: {state.get('decision')}")
        return
    if not _acquire_lock():
        print("[runner] another instance holds the lock; exiting")
        return
    t_start = time.time()
    try:
        while True:
            plan = build_plan(state)
            pending = [c for c in plan if c not in set(state["done"])]
            if not pending:
                print("[runner] plan complete")
                break
            cid = pending[0]
            t0 = time.time()
            run_chunk(state, cid)
            dur = time.time() - t0
            state["done"].append(cid)
            state["durations"][cid] = round(dur, 1)
            _save_state(state)
            print(f"[chunk {len(state['done'])}] {cid} done in {dur:.0f}s")
            if time.time() - t_start > args.budget_seconds:
                print("[runner] budget reached; exiting (state saved)")
                break
    finally:
        LOCK_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
