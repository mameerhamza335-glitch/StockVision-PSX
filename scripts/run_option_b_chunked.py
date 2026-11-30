"""Option B (CORRECTED design) — ONE combined training set, ONE complete
retrain, run chunked/resumable. Launched 2026-11-27 on the user's
explicit approval of the corrected design (this supersedes the per-year
blocks design in scripts/run_option_b_blocks.py, which was never run).

The user's design (clarified 2026-11-25, corrected 2026-11-27): put each
year's EARLY months maximally into training and the remaining months
into validation / calibration / testing, as ONE combined split set:

  Train       = 2008-2019 complete + Jan-Jun of 2020-2025 + Jan-May 2026
                (44,384 raw rows)
  Validation  = Jul-Dec of 2020, 2021, 2022, 2023   (6,292 raw rows)
  Calibration = Jul-Dec 2024                        (1,560 raw rows)
  Test        = Jul-Dec 2025 + Jun-Nov 2026         (3,048 raw rows)

Same pipeline, models and selection rules as the headline runs
(TrainPipeline.run): families Persistence / RF / XGBoost / LightGBM /
Stacking, seed ensembles x3 (seeds 42/123/456), winner selected on
VALIDATION only, shrinkage {0.25, 0.5, 0.75} re-checked on validation
wrapping the ORIGINAL winner, the Cycle 2c tuning guard for XGB/LGBM
winners, calibration split for intervals, Evidence Gate, test evaluated
once at the end. Features stay causal (computed only from data up to
the previous day, as in FeatureEngineer) — no feature uses same-day or
future data. One deliberate orchestration choice: ALL Stacking fits
(train and dev) go through the memory-light manual units in
scripts/stacking_manual.py from the start (parity vs StackingForecaster
verified <1e-9 by scripts/verify_manual_stacking.py), so the dev/refit
stages do not repeat the memory-kill loop of the earlier experiments.

HONEST DESIGN NOTE (also for the report): test rows are UNSEEN (never
in training), but the evaluation is NOT strictly chronological — some
test months (Jul-Dec 2025) precede some training months (Jan-May 2026),
by the user's explicit design. Call this unseen-data evaluation, never
chronological forecasting. Jan-May 2026 are in training per the user's
explicit design; only Jun-Nov 2026 are held out from 2026.

Results go to results/option_b/ — headline Cycle 3/4 results are never
overwritten. Orchestration mirrors scripts/run_recent_split_chunked.py:
every expensive fit is a checkpointed chunk under
results/option_b/chunks/ (atomic state saves), so a silent VM/memory
kill loses at most one chunk (one unit, for Stacking).

Usage (from project root, inside .venv):
    python scripts/run_option_b_chunked.py [--budget-seconds N] [--status]
"""
from __future__ import annotations

import argparse, dataclasses, json, os, sys, time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd

from stockvision.config import ROOT, SETTINGS
from stockvision.features.engineer import FeatureEngineer
from stockvision.pipeline.train_pipeline import TrainPipeline, SEEDS
from stockvision.models import evaluator as ev
from stockvision.models.forecasters import (LightGBMForecaster, PersistenceForecaster,
                                            SeedEnsembleForecaster, ShrunkForecaster,
                                            XGBoostForecaster, make_lightgbm,
                                            make_random_forest, make_stacking,
                                            make_xgboost)
from stockvision.reliability.gate import EvidenceGate, GateThresholds, RollingCalibrator

F = FeatureEngineer.FEATURES
RESULTS_DIR = ROOT / "results" / "option_b"
MODELS_DIR = ROOT / "models_saved" / "option_b"
CH = RESULTS_DIR / "chunks"
FRAMES = CH / "frames"
DEVMODELS = CH / "devmodels"
STATE_PATH = CH / "state.json"
LOCK_PATH = CH / "runner.lock"
SETTINGS_OB = dataclasses.replace(SETTINGS, results_dir=RESULTS_DIR, models_dir=MODELS_DIR)

FACTORIES = {"rf": make_random_forest, "xgb": make_xgboost,
             "lgbm": make_lightgbm, "stack": make_stacking}
FAMILY_OF_FACTORY = {v.__name__: k for k, v in FACTORIES.items()}
TUNE_KWS = ({"max_depth": 2}, {"max_depth": 4}, {"learning_rate": 0.05}, {"reg_lambda": 10.0})
TUNE_CLS = {"xgb": XGBoostForecaster, "lgbm": LightGBMForecaster}

# Verified on data/raw/psx_panel.csv (55,284 rows) before launch:
# every raw row falls into exactly one split under the rule below.
EXPECTED_RAW = {"train": 44384, "validation": 6292, "calibration": 1560, "test": 3048}
SPLIT_RULE = ("train = 2008-2019 complete + Jan-Jun 2020-2025 + Jan-May 2026; "
              "validation = Jul-Dec 2020-2023; calibration = Jul-Dec 2024; "
              "test = Jul-Dec 2025 + Jun-Nov 2026")


def _split_mask(dates: pd.Series) -> pd.Series:
    """Split name per row under the Option B rule. Default is train;
    the later-month blocks override it. Every date lands in exactly
    one split (verified on the raw panel: no overlaps, no orphans)."""
    y, m = dates.dt.year, dates.dt.month
    name = pd.Series("train", index=dates.index, dtype=object)
    name[(y >= 2020) & (y <= 2023) & (m >= 7)] = "validation"
    name[(y == 2024) & (m >= 7)] = "calibration"
    name[((y == 2025) & (m >= 7)) | ((y == 2026) & (m >= 6))] = "test"
    return name


# ---------------------------------------------------------------- state
def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"done": [], "durations": {}, "leaderboard": [], "tuning_log": [],
            "seed_robustness": {}, "wf_folds": {}, "wf_skipped": []}


def save_state(state: dict) -> None:
    CH.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str))
    tmp.replace(STATE_PATH)


def _score_arrays(df: pd.DataFrame, pred, prob) -> dict:
    """TrainPipeline._score_and_pred, computed from saved arrays instead
    of a live model — identical formulas, identical evaluator calls."""
    m = ev.regression_metrics(df["target_return"], pred, df["adj_close"],
                              df["adj_close"] * np.exp(df["target_return"]))
    m.update(ev.direction_metrics(df["target_return"], pred, prob))
    return m


def _ens_name(factory) -> str:
    return SeedEnsembleForecaster(factory, SEEDS).name


def _member_npz(kind: str, key: str, seed: int) -> Path:
    return CH / f"member_{kind}_{key}_{seed}.npz"


def _load_member_arrays(kind: str, key: str):
    preds, probs = [], []
    for s in SEEDS:
        z = np.load(_member_npz(kind, key, s))
        preds.append(z["pred"]); probs.append(z["prob"])
    return np.mean(preds, axis=0), np.mean(probs, axis=0), preds


def _split(name: str) -> pd.DataFrame:
    return pd.read_pickle(CH / f"split_{name}.pkl")


def _save_frame(name: str, frame: pd.DataFrame) -> None:
    FRAMES.mkdir(parents=True, exist_ok=True)
    frame.to_csv(FRAMES / f"{name}.csv", index=False)


# ---------------------------------------------------------------- chunks
def chunk_prepare(state: dict) -> None:
    panel_path = SETTINGS.raw_dir / "psx_panel.csv"
    panel = pd.read_csv(panel_path, parse_dates=["date"])
    panel = panel[panel.groupby("symbol")["date"].transform("count") >= SETTINGS.min_rows_per_symbol]
    raw_names = _split_mask(panel["date"])
    state["raw_rows"] = {k: int((raw_names == k).sum()) for k in ("train", "validation", "calibration", "test")}
    if state["raw_rows"] != EXPECTED_RAW:
        print(f"[prepare] WARNING: raw split counts {state['raw_rows']} != expected {EXPECTED_RAW}")
    featured = FeatureEngineer().build_panel(panel)
    names = _split_mask(featured["date"])
    # Purge by TARGET date (same rule as ChronologicalSplitter): a row is
    # used by a split only if the session its target is realised on falls in
    # the same split under the Option B rule. Rows with no target session
    # (each symbol's last row) join no split; they stay in the full panel
    # for the latest-forecast extraction below.
    target_names = pd.Series([None] * len(featured), index=featured.index, dtype=object)
    has_target = featured["target_date"].notna()
    target_names[has_target] = _split_mask(featured.loc[has_target, "target_date"])
    same_split = (names == target_names)
    state["target_date_purged"] = int((has_target & ~same_split).sum())
    splits = {k: featured[(names == k) & same_split].reset_index(drop=True)
              for k in ("train", "validation", "calibration", "test")}
    CH.mkdir(parents=True, exist_ok=True)
    featured.to_pickle(CH / "featured.pkl")
    for k in ("train", "validation", "calibration", "test"):
        splits[k].to_pickle(CH / f"split_{k}.pkl")
    # Evaluation test frame: pipeline drops rows whose target is unknown.
    splits["test"].dropna(subset=["target_return"]).reset_index(drop=True).to_pickle(CH / "split_test_eval.pkl")
    # Latest row per symbol (prediction-only), in groupby order, as in
    # TrainPipeline._latest_forecasts.
    latest = []
    for sym, g in featured.groupby("symbol"):
        latest.append(g.sort_values("date").iloc[-1])
    pd.DataFrame(latest).reset_index(drop=True).to_pickle(CH / "latest_rows.pkl")
    state["cutoffs"] = {"rule": SPLIT_RULE,
                        "featured_ranges": {k: f"{splits[k]['date'].min()}..{splits[k]['date'].max()}"
                                            for k in ("train", "validation", "calibration", "test")}}
    state["rows"] = {k: int(len(splits[k])) for k in ("train", "validation", "calibration", "test")}
    state["symbol_history"] = {str(s): int(n) for s, n in featured.groupby("symbol").size().items()}
    print(f"[prepare] featured {len(featured)} rows; raw splits {state['raw_rows']}; featured splits {state['rows']}")


def chunk_fit_persistence(state: dict) -> None:
    train, val = _split("train"), _split("validation")
    model = PersistenceForecaster(SEEDS[0])
    model.fit(train[F], train["target_return"], train["target_up"])
    vm = _score_arrays(val, model.predict_return(val[F]), model.predict_up_probability(val[F]))
    _save_frame("val_persistence", TrainPipeline._pred_frame(
        model.name, "validation", val, model.predict_return(val[F]), model.predict_up_probability(val[F])))
    state["leaderboard"].append({"model": model.name, "validation": vm})
    state["persistence"] = {"base_rate": float(model.base_rate_)}
    print(f"[fit_persistence] val MAE={vm['mae_return']:.5f}")


def _fit_member_chunk(state: dict, kind: str, key: str, factory, seed: int, data: str) -> None:
    df = _split(data) if data != "dev" else pd.concat([_split("train"), _split("validation")], ignore_index=True)
    member = factory(seed).fit(df[F], df["target_return"], df["target_up"])
    if kind == "train":
        val = _split("validation")
        np.savez(_member_npz("train", key, seed),
                 pred=member.predict_return(val[F]), prob=member.predict_up_probability(val[F]))
    else:  # dev refit of the winner family: predictions for cal/test/latest + the fitted member itself
        cal, test, latest = _split("calibration"), _split("test_eval"), pd.read_pickle(CH / "latest_rows.pkl")
        np.savez(_member_npz("dev", key, seed),
                 cal_pred=member.predict_return(cal[F]),
                 test_pred=member.predict_return(test[F]), test_prob=member.predict_up_probability(test[F]),
                 latest_pred=member.predict_return(latest[F]), latest_prob=member.predict_up_probability(latest[F]))
        DEVMODELS.mkdir(parents=True, exist_ok=True)
        joblib.dump(member, DEVMODELS / f"member_{seed}.joblib")
        state.setdefault("dev_base_rates", {})[str(seed)] = float(member.base_rate_)
    print(f"[{kind}_{key}_{seed}] fitted on {data} ({len(df)} rows)")


def _fit_train_stacking_member(state: dict, seed: int) -> None:
    """Train fit of one Stacking seed via stacking_manual's checkpointed
    units (the memory-light path, used from the START for Option B —
    not only at dev time). Same fit as StackingForecaster(seed).fit on
    train (parity verified to <1e-9 by scripts/verify_manual_stacking.py),
    one tree model in memory at a time, every unit's outputs saved under
    chunks/stacktrain_<seed>/ so a silent kill loses at most one unit.
    Produces member_train_stack_<seed>.npz (validation pred/prob), the
    same artifact shape the other families' train chunks produce."""
    import gc
    import stacking_manual as sm

    train, val = _split("train"), _split("validation")
    out_dir = CH / f"stacktrain_{seed}"
    for member in sm.MEMBER_NAMES:
        for fold in range(sm.CV_SPLITS):
            if not (out_dir / f"oof_{member}_fold{fold}.npz").exists():
                sm.fit_oof_unit(seed, member, fold, train[F], train["target_return"], out_dir)
                gc.collect()
    if not (out_dir / "meta.joblib").exists():
        sm.fit_meta_unit(train["target_return"], out_dir)
    for member in sm.MEMBER_NAMES:
        if not ((out_dir / f"reg_{member}.joblib").exists() and (out_dir / f"regpred_{member}.npz").exists()):
            sm.fit_final_reg_unit(seed, member, train[F], train["target_return"], val[F], out_dir)
            gc.collect()
    for member in sm.MEMBER_NAMES:
        if not ((out_dir / f"clf_{member}.joblib").exists() and (out_dir / f"clfprob_{member}.npz").exists()):
            sm.fit_clf_unit(seed, member, train[F], train["target_up"], val[F], out_dir)
            gc.collect()
    pred, prob = sm.combine_saved_predictions(out_dir)
    np.savez(_member_npz("train", "stack", seed), pred=pred, prob=prob)
    print(f"[train_stack_{seed}] fitted on train ({len(train)} rows) via manual units")


def _fit_dev_stacking_member(state: dict, seed: int) -> None:
    """Dev refit of a Stacking winner via stacking_manual's checkpointed
    units. Same fit as StackingForecaster(seed).fit on train+validation
    (parity verified to <1e-9 by scripts/verify_manual_stacking.py), but
    one tree model in memory at a time and every unit's outputs saved
    under chunks/devstack_<seed>/, so a silent memory kill mid-fit loses
    at most one unit. Produces exactly the artifacts _fit_member_chunk's
    dev branch produces: member_dev_winner_<seed>.npz (raw, unshrunk
    arrays — the shrinkage factor is applied at read time in
    _dev_ens_arrays), DEVMODELS/member_<seed>.joblib holding a genuine
    StackingForecaster rebuilt around the manually fitted members, and
    dev_base_rates."""
    import gc
    import stacking_manual as sm

    dev = pd.concat([_split("train"), _split("validation")], ignore_index=True)
    cal, test, latest = _split("calibration"), _split("test_eval"), pd.read_pickle(CH / "latest_rows.pkl")
    X_pred = pd.concat([cal[F], test[F], latest[F]], ignore_index=True)
    n_cal, n_test = len(cal), len(test)
    out_dir = CH / f"devstack_{seed}"
    for member in sm.MEMBER_NAMES:
        for fold in range(sm.CV_SPLITS):
            if not (out_dir / f"oof_{member}_fold{fold}.npz").exists():
                sm.fit_oof_unit(seed, member, fold, dev[F], dev["target_return"], out_dir)
                gc.collect()
    if not (out_dir / "meta.joblib").exists():
        sm.fit_meta_unit(dev["target_return"], out_dir)
    for member in sm.MEMBER_NAMES:
        if not ((out_dir / f"reg_{member}.joblib").exists() and (out_dir / f"regpred_{member}.npz").exists()):
            sm.fit_final_reg_unit(seed, member, dev[F], dev["target_return"], X_pred, out_dir)
            gc.collect()
    for member in sm.MEMBER_NAMES:
        if not ((out_dir / f"clf_{member}.joblib").exists() and (out_dir / f"clfprob_{member}.npz").exists()):
            sm.fit_clf_unit(seed, member, dev[F], dev["target_up"], X_pred, out_dir)
            gc.collect()
    pred_all, prob_all = sm.combine_saved_predictions(out_dir)
    np.savez(_member_npz("dev", "winner", seed),
             cal_pred=pred_all[:n_cal],
             test_pred=pred_all[n_cal:n_cal + n_test], test_prob=prob_all[n_cal:n_cal + n_test],
             latest_pred=pred_all[n_cal + n_test:], latest_prob=prob_all[n_cal + n_test:])
    base_rate = float(np.mean(dev["target_up"]))
    manual = sm.load_manual_stacking(out_dir, seed=seed, base_rate=base_rate)
    model = make_stacking(seed)
    reg = model._make_reg()
    reg.estimators_ = manual._reg.members
    reg.final_estimator_ = manual._reg.meta_
    reg.stack_method_ = ["predict"] * len(reg.estimators_)
    reg.feature_names_in_ = np.asarray(F, dtype=object)
    model._reg = reg
    model._clf = manual._clf
    model.base_rate_ = base_rate
    DEVMODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, DEVMODELS / f"member_{seed}.joblib")
    state.setdefault("dev_base_rates", {})[str(seed)] = base_rate
    print(f"[dev_stack_{seed}] fitted on dev ({len(dev)} rows) via manual units")


def _score_family_chunk(state: dict, key: str) -> None:
    val = _split("validation")
    ens_pred, ens_prob, member_preds = _load_member_arrays("train", key)
    name = _ens_name(FACTORIES[key])
    vm = _score_arrays(val, ens_pred, ens_prob)
    _save_frame(f"val_{key}", TrainPipeline._pred_frame(name, "validation", val, ens_pred, ens_prob))
    y = val["target_return"].to_numpy()
    seed_maes = [float(np.mean(np.abs(y - p))) for p in member_preds]
    state["seed_robustness"][name] = {"seeds": list(SEEDS), "per_seed_validation_mae": seed_maes,
                                      "mean_validation_mae": float(np.mean(seed_maes)),
                                      "std_validation_mae": float(np.std(seed_maes))}
    if key == "stack":
        state["tuning_log"].append({"variant": "stacking", "validation_mae": vm["mae_return"]})
        state["stack_val_mae"] = vm["mae_return"]
    else:
        state["leaderboard"].append({"model": name, "validation": vm})
    print(f"[score_{key}] {name} val MAE={vm['mae_return']:.5f}")


def chunk_shrinkage(state: dict) -> None:
    """Selection exactly as TrainPipeline.run: winner on validation ->
    Stacking challenger -> shrinkage of the ORIGINAL winner -> decide
    whether the Cycle 2c tuning guard applies."""
    val = _split("validation")
    base_mae = next(r["validation"]["mae_return"] for r in state["leaderboard"] if "Persistence" in r["model"])
    state["base_mae"] = base_mae
    for r in state["leaderboard"]:
        r["validation"]["skill_vs_persistence"] = ev.skill_vs_persistence(r["validation"]["mae_return"], base_mae)
    trained = [r for r in state["leaderboard"] if "Persistence" not in r["model"]]
    winner_name = min(trained, key=lambda r: r["validation"]["mae_return"])["model"]
    best_val_mae = next(r["validation"]["mae_return"] for r in trained if r["model"] == winner_name)
    win_key = next(k for k in ("rf", "xgb", "lgbm") if _ens_name(FACTORIES[k]) == winner_name)
    if state["stack_val_mae"] < best_val_mae:
        winner_name, best_val_mae, win_key = _ens_name(make_stacking), state["stack_val_mae"], "stack"
    # Shrinkage wraps the ORIGINAL winner (base_winner), never the running one.
    base_pred, base_prob, _ = _load_member_arrays("train", win_key)
    winner = {"name": winner_name, "key": win_key, "kw": None, "factor": 1.0,
              "base_name": winner_name, "tune_index": None}
    for factor in (0.25, 0.5, 0.75):
        m = _score_arrays(val, factor * base_pred, base_prob)
        state["tuning_log"].append({"variant": f"shrinkage_{factor}", "validation_mae": m["mae_return"]})
        print(f"[shrinkage] x{factor}: MAE={m['mae_return']:.5f}")
        if m["mae_return"] < best_val_mae:
            best_val_mae = m["mae_return"]
            winner = {"name": f"{winner['base_name']} x{factor}", "key": win_key, "kw": None,
                      "factor": factor, "base_name": winner["base_name"], "tune_index": None}
    state["winner"] = winner
    state["best_val_mae"] = best_val_mae
    trained_names = {r["model"] for r in trained}
    state["tune_required"] = bool(
        ("XGBoost" in winner["name"] or "LightGBM" in winner["name"]) and winner["name"] in trained_names)
    if state["tune_required"]:
        fam = "xgb" if "XGBoost" in winner["name"] else "lgbm"
        state["tune"] = {"family": fam,
                         "best_mae": next(r["validation"]["mae_return"] for r in trained if r["model"] == winner["name"])}
    print(f"[selection] winner after shrinkage: {winner['name']} (val MAE={best_val_mae:.5f}); tune_required={state['tune_required']}")


def _score_tune_chunk(state: dict, idx: int) -> None:
    val = _split("validation")
    ens_pred, ens_prob, _ = _load_member_arrays("train", f"tune{idx}")
    kw = TUNE_KWS[idx]
    vm = _score_arrays(val, ens_pred, ens_prob)
    state["tuning_log"].append({"variant": str(kw), "validation_mae": vm["mae_return"]})
    if vm["mae_return"] < state["tune"]["best_mae"]:
        state["tune"]["best_mae"] = vm["mae_return"]
        fam_name = state["winner"]["base_name"]
        state["winner"] = {"name": f"{state['winner']['name']} tuned {kw}", "key": state["tune"]["family"],
                           "kw": kw, "factor": 1.0, "base_name": fam_name, "tune_index": idx}
        print(f"[tuning] improved validation MAE -> {state['winner']['name']}: {vm['mae_return']:.5f}")


def chunk_winner_val_frame(state: dict) -> None:
    val = _split("validation")
    w = state["winner"]
    key = f"tune{w['tune_index']}" if w["tune_index"] is not None else w["key"]
    base_pred, base_prob, member_preds = _load_member_arrays("train", key)
    wpred, wprob = w["factor"] * base_pred, base_prob
    _save_frame("val_winner", TrainPipeline._pred_frame(w["name"], "validation", val, wpred, wprob))
    yv = val["target_return"].to_numpy()
    seed_maes = [float(np.mean(np.abs(yv - w["factor"] * p))) for p in member_preds]
    state["seed_robustness"][w["name"]] = {
        "seeds": list(SEEDS), "per_seed_validation_mae": seed_maes,
        "mean_validation_mae": float(np.mean(seed_maes)), "std_validation_mae": float(np.std(seed_maes)),
        "ensemble_validation_mae": float(np.mean(np.abs(yv - wpred)))}
    print(f"[winner_val_frame] recorded for {w['name']}")


def _winner_factory(state: dict):
    w = state["winner"]
    if w["tune_index"] is not None:
        return partial(TUNE_CLS[w["key"]], **w["kw"])
    return FACTORIES[w["key"]]


def _dev_ens_arrays(state: dict):
    cal_p, test_p, test_pr, lat_p, lat_pr = [], [], [], [], []
    for s in SEEDS:
        z = np.load(_member_npz("dev", "winner", s))
        cal_p.append(z["cal_pred"]); test_p.append(z["test_pred"]); test_pr.append(z["test_prob"])
        lat_p.append(z["latest_pred"]); lat_pr.append(z["latest_prob"])
    f = state["winner"]["factor"]
    return (f * np.mean(cal_p, axis=0), f * np.mean(test_p, axis=0), np.mean(test_pr, axis=0),
            f * np.mean(lat_p, axis=0), np.mean(lat_pr, axis=0))


def _calibrator(state: dict) -> RollingCalibrator:
    c = RollingCalibrator(SETTINGS_OB.interval_level, SETTINGS_OB.calibration_window)
    c.residuals_ = np.load(CH / "cal_residuals.npz")["residuals"]
    return c


def chunk_calibrate(state: dict) -> None:
    cal = _split("calibration")
    cal_pred, *_ = _dev_ens_arrays(state)
    calibrator = RollingCalibrator(SETTINGS_OB.interval_level, SETTINGS_OB.calibration_window).fit(
        cal["target_return"] - cal_pred)
    np.savez(CH / "cal_residuals.npz", residuals=calibrator.residuals_)
    trained = [r for r in state["leaderboard"] if "Persistence" not in r["model"]]
    winner_val_mae = next((r["validation"]["mae_return"] for r in trained
                           if state["winner"]["name"].startswith(r["model"])), state["best_val_mae"])
    state["recent_skill_val"] = ev.skill_vs_persistence(winner_val_mae, state["base_mae"])
    print(f"[calibrate] recent_skill_val={state['recent_skill_val']:.4f}, typical_width={calibrator.typical_width:.5f}")


def chunk_test_eval(state: dict) -> None:
    test = _split("test_eval")
    _, test_pred, test_prob, _, _ = _dev_ens_arrays(state)
    pers_pred = np.zeros(len(test))
    pers_prob = np.full(len(test), state["persistence"]["base_rate"])
    _save_frame("test_winner", TrainPipeline._pred_frame(state["winner"]["name"], "test", test, test_pred, test_prob))
    _save_frame("test_persistence", TrainPipeline._pred_frame("Persistence (baseline)", "test", test, pers_pred, pers_prob))
    np.savez(CH / "test_arrays.npz", pred=test_pred, prob=test_prob)
    tm = ev.regression_metrics(test["target_return"], test_pred, test["adj_close"],
                               test["adj_close"] * np.exp(test["target_return"]))
    tm.update(ev.direction_metrics(test["target_return"], test_pred, test_prob))
    _up = (test["target_return"] > 0).astype(int)
    tm["direction_accuracy_classifier"] = float(np.mean(((test_prob > 0.5).astype(int)) == _up))
    from sklearn.metrics import balanced_accuracy_score as _bas
    tm["balanced_accuracy_classifier"] = float(_bas(_up, (test_prob > 0.5).astype(int)))
    pers_metrics = ev.regression_metrics(test["target_return"], pers_pred)
    tm["skill_vs_persistence"] = ev.skill_vs_persistence(tm["mae_return"], pers_metrics["mae_return"])
    calibrator = _calibrator(state)
    lows, highs = [], []
    for p in test_pred:
        lo, hi, _ = calibrator.interval(float(p)); lows.append(lo); highs.append(hi)
    tm.update(ev.interval_metrics(test["target_return"], lows, highs))
    per_symbol = []
    for sym, g in test.groupby("symbol"):
        pos = [test.index.get_loc(i) for i in g.index]
        pm = ev.regression_metrics(g["target_return"], test_pred[pos])
        pm.update(ev.direction_metrics(g["target_return"], test_pred[pos]))
        pp = ev.regression_metrics(g["target_return"], pers_pred[pos])
        pm["skill_vs_persistence"] = ev.skill_vs_persistence(pm["mae_return"], pp["mae_return"])
        per_symbol.append({"symbol": sym, **pm})
    state["test_metrics"] = tm
    state["persistence_test_mae"] = pers_metrics["mae_return"]
    state["per_symbol_test"] = per_symbol
    print(f"[test_eval] MAE={tm['mae_return']:.5f} skill={tm['skill_vs_persistence']:.4f} dirAcc={tm['direction_accuracy_classifier']:.3f}")


def chunk_gate_ablation(state: dict) -> None:
    test = _split("test_eval")
    z = np.load(CH / "test_arrays.npz"); test_pred = z["pred"]
    calibrator = _calibrator(state)
    thresholds = GateThresholds.from_validation([state["recent_skill_val"]], [], test["vol_regime"].dropna().values)
    state["vol_support_max"] = thresholds.vol_support_max
    gate = EvidenceGate(thresholds)
    shown_err, shown = [], 0
    for i, (_, row) in enumerate(test.iterrows()):
        lo, hi, width = calibrator.interval(float(test_pred[i]))
        dec = gate.decide(data_fresh=True, history_rows=int(state["symbol_history"][str(row["symbol"])]),
                          recent_skill=state["recent_skill_val"], current_vol=float(row["vol_regime"]),
                          interval_width=width, typical_width=calibrator.typical_width)
        if dec.show_forecast:
            shown += 1; shown_err.append(abs(test_pred[i] - row["target_return"]))
    state["gate_ablation"] = {
        "A_best_model_only": {"coverage": 1.0, "mae_return": state["test_metrics"]["mae_return"]},
        "C_full_evidence_gate": {"coverage": float(shown / max(len(test), 1)),
                                 "mae_return": float(np.mean(shown_err)) if shown_err else None}}
    print(f"[gate_ablation] coverage={state['gate_ablation']['C_full_evidence_gate']['coverage']:.3f}")


def chunk_wf_fold(state: dict, k: int) -> None:
    """One walk-forward fold (k is 1-based), mirroring TrainPipeline._walk_forward."""
    splits = {n: _split(n) for n in ("train", "validation", "calibration", "test")}
    test_dates = np.sort(splits["test"]["date"].unique())
    fold_size = len(test_dates) // 5
    fold_dates = test_dates[(k - 1) * fold_size:k * fold_size] if k < 5 else test_dates[4 * fold_size:]
    all_data = pd.concat([splits["train"], splits["validation"], splits["calibration"], splits["test"]])
    tr = all_data[all_data["date"] < fold_dates.min()].dropna(subset=["target_return"])
    te = all_data[all_data["date"].isin(fold_dates)].dropna(subset=["target_return"])
    if len(tr) < 200 or len(te) < 10:
        state["wf_skipped"].append(k); print(f"[wf_fold{k}] skipped (tr={len(tr)}, te={len(te)})"); return
    best = None
    for Cls in (XGBoostForecaster, LightGBMForecaster):
        m = Cls(SETTINGS.seed).fit(tr[F], tr["target_return"], tr["target_up"])
        s = TrainPipeline._score(m, te)
        if best is None or s["mae_return"] < best["mae_return"]:
            best = {**s, "model": m.name}
    pers = ev.regression_metrics(te["target_return"], np.zeros(len(te)))
    best["skill_vs_persistence"] = ev.skill_vs_persistence(best["mae_return"], pers["mae_return"])
    fold = {"fold": k, "test_dates": f"{fold_dates.min()}..{fold_dates.max()}", **best}
    state["wf_folds"][str(k)] = fold
    print(f"[wf_fold{k}] {best['model']} MAE={best['mae_return']:.5f} skill={best['skill_vs_persistence']:.3f}")


def chunk_assemble(state: dict) -> None:
    latest = pd.read_pickle(CH / "latest_rows.pkl")
    _, _, _, lat_pred, lat_prob = _dev_ens_arrays(state)
    calibrator = _calibrator(state)
    thresholds = GateThresholds(min_recent_skill=0.0, max_interval_width_mult=3.0,
                                vol_support_max=state["vol_support_max"], min_history_rows=250)
    gate = EvidenceGate(thresholds)
    forecasts = []
    for i, (_, last) in enumerate(latest.iterrows()):
        sym = str(last["symbol"])
        pred, prob = float(lat_pred[i]), float(lat_prob[i])
        lo, hi, width = calibrator.interval(pred)
        dec = gate.decide(data_fresh=True, history_rows=int(state["symbol_history"][sym]),
                          recent_skill=state["recent_skill_val"], current_vol=float(last["vol_regime"]),
                          interval_width=width, typical_width=calibrator.typical_width)
        price = float(last["adj_close"])
        forecasts.append({"symbol": sym, "sector": SETTINGS.sectors.get(sym, ""),
                          "as_of": str(last["date"].date()), "last_close_pkr": round(price, 2),
                          "predicted_return": round(pred, 5) if dec.show_forecast else None,
                          "predicted_price_pkr": round(price * float(np.exp(pred)), 2) if dec.show_forecast else None,
                          "direction": ("UP" if pred > 0 else "DOWN") if dec.show_forecast else None,
                          "prob_up": round(prob, 3), "interval_90_return": [round(lo, 5), round(hi, 5)],
                          "status": dec.status, "reasons": dec.reasons})
    folds = [state["wf_folds"][k] for k in sorted(state["wf_folds"], key=int)]
    if folds:
        wf = {"folds": folds, "mean_mae": float(np.mean([f["mae_return"] for f in folds])),
              "mean_skill_vs_persistence": float(np.mean([f["skill_vs_persistence"] for f in folds])),
              "mean_direction_accuracy": float(np.mean([f["direction_accuracy"] for f in folds])),
              "mean_balanced_accuracy": float(np.mean([f["balanced_accuracy"] for f in folds]))}
    else:
        wf = {"folds": []}
    results = {"winner_model": state["winner"]["name"], "leaderboard_validation": state["leaderboard"],
               "tuning_log": state["tuning_log"], "test_metrics": state["test_metrics"],
               "persistence_test_mae": state["persistence_test_mae"],
               "per_symbol_test": state["per_symbol_test"], "gate_ablation": state["gate_ablation"],
               "walk_forward": wf, "forecasts": forecasts, "split_cutoffs": state["cutoffs"],
               "runtime_seconds": round(sum(state["durations"].values()), 1),
               "seed": SETTINGS.seed, "features": F,
               "seed_ensemble": {"seeds": list(SEEDS), "seed_robustness": state["seed_robustness"]},
               "experiment": "option_b",
               "option_b": {"design": SPLIT_RULE,
                            "raw_split_rows": state["raw_rows"],
                            "featured_split_rows": state["rows"],
                            "evaluation_note": ("Test rows are unseen (never in training), but the "
                                                "evaluation is NOT strictly chronological: by the user's "
                                                "explicit design some test months (Jul-Dec 2025) precede "
                                                "some training months (Jan-May 2026). This is unseen-data "
                                                "evaluation, not chronological forecasting. Jan-May 2026 "
                                                "are in training per the user's explicit design; only "
                                                "Jun-Nov 2026 are held out from 2026. The test set "
                                                "differs from the headline Cycles 2-4 test set, so test "
                                                "numbers are compared against persistence on THESE SAME "
                                                "test rows, not against Cycle 3/4 test numbers.")},
               "predictions_file": "predictions.csv"}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True); MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "experiment_results.json").write_text(json.dumps(results, indent=2, default=str))
    order = ["val_persistence", "val_rf", "val_xgb", "val_lgbm", "val_stack", "val_winner",
             "test_winner", "test_persistence"]
    pd.concat([pd.read_csv(FRAMES / f"{n}.csv") for n in order], ignore_index=True).to_csv(
        RESULTS_DIR / "predictions.csv", index=False)
    manifest = {"experiment": "option_b", "seed": SETTINGS.seed, "winner": results["winner_model"],
                "split_cutoffs": results["split_cutoffs"], "features": F, "test_metrics": results["test_metrics"]}
    (RESULTS_DIR / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    # Rebuild the fitted winner object from the dev members and save it
    # atomically, exactly as TrainPipeline._save does.
    ens = SeedEnsembleForecaster(_winner_factory(state), SEEDS)
    ens.members = [joblib.load(DEVMODELS / f"member_{s}.joblib") for s in SEEDS]
    ens.base_rate_ = float(np.mean([m.base_rate_ for m in ens.members]))
    winner_obj = ens
    if state["winner"]["factor"] != 1.0:
        winner_obj = ShrunkForecaster(ens, state["winner"]["factor"])
        winner_obj.base_rate_ = ens.base_rate_
    final_path = MODELS_DIR / "winner_model.joblib"
    tmp_path = MODELS_DIR / "winner_model.joblib.tmp"
    try:
        joblib.dump(winner_obj, tmp_path); tmp_path.replace(final_path)
        print(f"[assemble] winner model saved: {final_path}")
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        print(f"[assemble] model dump failed, no model file written: {e}")
    for s in SEEDS:  # member joblibs are redundant once the winner is saved
        (DEVMODELS / f"member_{s}.joblib").unlink(missing_ok=True)
    state["complete"] = True
    print(f"[assemble] DONE. Winner: {results['winner_model']}; test MAE={results['test_metrics']['mae_return']:.5f}")


# ---------------------------------------------------------------- planner
def plan(state: dict) -> list[str]:
    ids = ["prepare", "fit_persistence"]
    for key in ("rf", "xgb", "lgbm", "stack"):
        ids += [f"fit_{key}_{s}" for s in SEEDS] + [f"score_{key}"]
    ids.append("shrinkage")
    if state.get("tune_required"):
        for i in range(len(TUNE_KWS)):
            ids += [f"fit_tune{i}_{s}" for s in SEEDS] + [f"score_tune{i}"]
    ids += ["winner_val_frame"] + [f"dev_{s}" for s in SEEDS]
    ids += ["calibrate", "test_eval", "gate_ablation"]
    ids += [f"wf_fold{k}" for k in range(1, 6)]
    ids.append("assemble")
    return ids


def run_chunk(state: dict, cid: str) -> None:
    if cid == "prepare": chunk_prepare(state)
    elif cid == "fit_persistence": chunk_fit_persistence(state)
    elif cid.startswith("fit_tune"):
        _, rest = cid.split("fit_tune", 1); idx, seed = rest.split("_")
        _fit_member_chunk(state, "train", f"tune{idx}", partial(TUNE_CLS[state["tune"]["family"]], **TUNE_KWS[int(idx)]), int(seed), "train")
    elif cid.startswith("score_tune"):
        _score_tune_chunk(state, int(cid.replace("score_tune", "")))
    elif cid.startswith("fit_"):
        _, key, seed = cid.split("_")
        if key == "stack":
            _fit_train_stacking_member(state, int(seed))
        else:
            _fit_member_chunk(state, "train", key, FACTORIES[key], int(seed), "train")
    elif cid.startswith("score_"):
        _score_family_chunk(state, cid.replace("score_", ""))
    elif cid == "shrinkage": chunk_shrinkage(state)
    elif cid == "winner_val_frame": chunk_winner_val_frame(state)
    elif cid.startswith("dev_"):
        seed = int(cid.split("_")[1])
        if state["winner"]["key"] == "stack" and state["winner"]["tune_index"] is None:
            _fit_dev_stacking_member(state, seed)
        else:
            _fit_member_chunk(state, "dev", "winner", _winner_factory(state), seed, "dev")
    elif cid == "calibrate": chunk_calibrate(state)
    elif cid == "test_eval": chunk_test_eval(state)
    elif cid == "gate_ablation": chunk_gate_ablation(state)
    elif cid.startswith("wf_fold"):
        chunk_wf_fold(state, int(cid.replace("wf_fold", "")))
    elif cid == "assemble": chunk_assemble(state)
    else: raise ValueError(f"unknown chunk {cid}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-seconds", type=float, default=20000.0)
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    CH.mkdir(parents=True, exist_ok=True)
    state = load_state()
    ids = plan(state)
    done = set(state["done"])
    pending = [c for c in ids if c not in done]
    if args.status:
        print(f"STATUS: {len(done & set(ids))}/{len(ids)} chunks done; next: {pending[0] if pending else 'COMPLETE'}")
        return
    # Lockfile: refuse to run alongside another live runner.
    if LOCK_PATH.exists():
        try:
            pid = int(LOCK_PATH.read_text().strip())
        except ValueError:
            pid = None
        if pid is not None:
            try:
                os.kill(pid, 0)
                print(f"STATUS: another runner is alive (pid {pid}); exiting")
                return
            except ProcessLookupError:
                pass  # stale lock from a killed runner — take over
            except PermissionError:
                print(f"STATUS: another runner is alive (pid {pid}); exiting")
                return
    LOCK_PATH.write_text(str(os.getpid()))
    t_start = time.time()
    ran = 0
    try:
        while True:
            # Re-plan after every chunk: the shrinkage chunk can add the
            # Cycle 2c tuning chunks, and order matters (tuning BEFORE
            # winner_val_frame / dev refits).
            ids_now = plan(state)
            pending_now = [c for c in ids_now if c not in set(state["done"])]
            if not pending_now:
                break
            if ran > 0 and time.time() - t_start > args.budget_seconds:
                print(f"STATUS: budget used; progress saved at chunk {pending_now[0]}")
                break
            cid = pending_now[0]
            t0 = time.time()
            run_chunk(state, cid)
            state["durations"][cid] = round(time.time() - t0, 1)
            state["done"].append(cid)
            save_state(state)
            ran += 1
            print(f"[chunk done] {cid} in {state['durations'][cid]}s "
                  f"({len(state['done'])}/{len(plan(state))})", flush=True)
        if state.get("complete"):
            print("STATUS: COMPLETE")
        else:
            ids2 = plan(state)
            nxt = next((c for c in ids2 if c not in set(state["done"])), "COMPLETE")
            print(f"STATUS: progress {len(state['done'])}/{len(ids2)} chunks; next: {nxt}")
    finally:
        LOCK_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
