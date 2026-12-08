"""Stage 4 — New model candidates under the project protocol.

Candidates from the reference FYPs and the forwarded review, each run
under the SAME rules as the headline models (headline chronological
splits by unique date, selection on VALIDATION only, test once as
diagnosis after a frozen-configuration refit on train+validation):

  ARIMA     per-symbol univariate benchmark on log returns; order by
            AIC on train only and FROZEN for the final refit (only
            parameters are re-estimated on train+validation), then
            walk-forward states with fixed parameters.
  CatBoost  gradient boosting forecaster (was in the Round-2 zoo).
  GRU, LSTM own-PyTorch sequence models on lookback windows of the
            causal features; seed-ensembled over the project seeds in
            the full run, with per-seed scores recorded so the seed
            spread is visible (never select a seed by test).
  HMM       Gaussian-HMM market regimes — a DESCRIPTIVE module, not a
            forecaster: regimes are smoothed (Viterbi) labels used to
            break the reference model's errors down by market state.

Baselines beyond persistence: historical-mean return, trailing
60-session mean return, and a logistic-regression direction model.
Metrics: MAE, RMSE, skill vs persistence, MASE, direction accuracy,
balanced accuracy, MCC, Pearson IC, mean per-date Spearman Rank IC,
and derived price MAE/RMSE. Because warm-up needs differ (sequence
windows), every model is ALSO scored on the common subset of rows
where all models produced a prediction — that table is the fair
head-to-head; coverage (n) is reported beside every score.

Usage:
    python scripts/run_new_models.py            # full run (PC)
    python scripts/run_new_models.py --smoke    # small fast check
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

from stockvision.config import ROOT, SETTINGS
from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer
from stockvision.models.arima_forecaster import ArimaReturnForecaster
from stockvision.models.forecasters import (SeedEnsembleForecaster,
                                            make_catboost,
                                            make_random_forest,
                                            make_stacking_forecaster)
from stockvision.models.regimes import MarketRegimes
from stockvision.models.sequence_forecasters import SequenceForecaster
from stockvision.pipeline.train_pipeline import SEEDS
from stockvision.reliability.direction import balanced_accuracy

F = FeatureEngineer.FEATURES


def _score(frame: pd.DataFrame, pred, prob=None, mase_scale=None) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import matthews_corrcoef
    pred = np.asarray(pred, dtype=float)
    ok = np.isfinite(pred)
    d = frame[ok]
    y = d["target_return"].to_numpy()
    p = pred[ok]
    err = y - p
    mae = float(np.mean(np.abs(err)))
    base = float(np.mean(np.abs(y)))
    out = {"n": int(ok.sum()), "mae": mae, "rmse": float(np.sqrt(np.mean(err ** 2))),
           "baseline_mae": base,
           "skill_pct": (1.0 - mae / base) * 100.0 if base else 0.0,
           "regressor_sign_dir_acc": float(np.mean((p > 0) == (y > 0))),
           "sign_mcc": float(matthews_corrcoef(y > 0, p > 0)) if len(np.unique(y > 0)) > 1 else 0.0,
           "pearson_ic": float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else 0.0}
    if mase_scale:
        out["mase"] = mae / mase_scale
    # Derived price error: next close = adj_close * exp(return) exactly.
    px = d["adj_close"].to_numpy()
    out["price_mae"] = float(np.mean(np.abs(px * np.exp(y) - px * np.exp(p))))
    out["price_rmse"] = float(np.sqrt(np.mean((px * np.exp(y) - px * np.exp(p)) ** 2)))
    # Mean per-date Spearman Rank IC (cross-sectional ranking that day).
    tmp = pd.DataFrame({"date": d["date"].to_numpy(), "y": y, "p": p})
    ics = []
    for _dt, g in tmp.groupby("date"):
        if len(g) >= 3 and g["y"].nunique() > 1 and g["p"].nunique() > 1:
            ics.append(spearmanr(g["y"], g["p"]).statistic)
    out["spearman_rank_ic"] = float(np.mean(ics)) if ics else 0.0
    if prob is not None:
        prob = np.asarray(prob, dtype=float)
        okp = np.isfinite(prob)
        yp = frame["target_up"].to_numpy()[okp]
        cls = (prob[okp] >= 0.5).astype(int)
        out["classifier_balanced_acc"] = balanced_accuracy(yp, cls)
        out["classifier_mcc"] = float(matthews_corrcoef(yp, cls)) if len(np.unique(yp)) > 1 else 0.0
    return out


def _common_subset(frame: pd.DataFrame, preds: dict) -> dict:
    """Head-to-head on the rows where EVERY model predicted."""
    mask = np.ones(len(frame), dtype=bool)
    for p in preds.values():
        mask &= np.isfinite(np.asarray(p, dtype=float))
    y = frame["target_return"].to_numpy()[mask]
    base = float(np.mean(np.abs(y)))
    out = {"n": int(mask.sum()), "rows_total": int(len(frame)),
           "persistence_mae": base, "models": {}}
    for name, p in preds.items():
        mae = float(np.mean(np.abs(y - np.asarray(p, dtype=float)[mask])))
        out["models"][name] = {"mae": mae,
                               "skill_pct": (1.0 - mae / base) * 100.0 if base else 0.0}
    return out


def _fit_forecaster(factory, seeds, train):
    m = (SeedEnsembleForecaster(factory, seeds) if len(seeds) > 1
         else factory(seeds[0]))
    m.fit(train[F], train["target_return"], train["target_up"])
    return m


def _rolling_mean_lookup(featured: pd.DataFrame, window: int = 60) -> dict:
    s = featured.sort_values(["symbol", "date"])
    roll = s.groupby("symbol")["ret_1"].transform(
        lambda x: x.rolling(window).mean())
    return {(sym, dt): v for (sym, dt), v
            in zip(zip(s["symbol"], s["date"]), roll)}


def run(smoke: bool) -> dict:
    panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
    panel = panel[panel.groupby("symbol")["date"].transform("count")
                  >= SETTINGS.min_rows_per_symbol]
    if smoke:
        panel = panel[panel["date"] <= "2016-12-31"]
    featured = FeatureEngineer().build_panel(panel)
    splits = ChronologicalSplitter(SETTINGS.split).split(featured)
    train, val = splits["train"], splits["validation"]
    test = splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
    dev = pd.concat([train, val], ignore_index=True)
    seeds = (42,) if smoke else SEEDS
    mase_scale = float(np.mean(np.abs(train["target_return"])))
    results: dict = {"stage": "4_new_models", "smoke": smoke,
                     "cutoffs": splits["_cutoffs"],
                     "validation": {}, "test": {},
                     "notes": ["Selection on validation only; test is diagnosis.",
                               "Final refits freeze configuration: ARIMA orders from train-only AIC; NN architecture/epochs fixed, scaler refit on train+validation.",
                               "Neural candidates are seed-ensembled in the full run; per-seed scores are recorded, seeds are never selected by test.",
                               "Common-subset tables score every model on identical rows; n/coverage reported beside every score.",
                               "HMM regimes are descriptive (smoothed), never forecast inputs."]}
    val_preds: dict = {}
    test_preds: dict = {}

    def record(section, name, val_m, test_m=None):
        results["validation"].setdefault(section, {})[name] = val_m
        print(f"[val] {section}/{name}: MAE {val_m['mae']:.6f}  skill "
              f"{val_m['skill_pct']:+.2f}%  n={val_m['n']}", flush=True)
        if test_m is not None:
            results["test"].setdefault(section, {})[name] = test_m
            print(f"[test] {section}/{name}: MAE {test_m['mae']:.6f}  skill "
                  f"{test_m['skill_pct']:+.2f}%", flush=True)

    # --- naive statistical baselines ---
    hist_mean = float(train["target_return"].mean())
    vp = np.full(len(val), hist_mean)
    val_preds["Historical Mean"] = vp
    tp = None
    if not smoke:
        tp = np.full(len(test), float(dev["target_return"].mean()))
        test_preds["Historical Mean"] = tp
    record("baselines", "Historical Mean", _score(val, vp, mase_scale=mase_scale),
           _score(test, tp, mase_scale=mase_scale) if tp is not None else None)
    lookup = _rolling_mean_lookup(featured)
    vp = np.array([lookup.get((r.symbol, r.date), np.nan) for r in val.itertuples()])
    val_preds["Rolling Mean 60"] = vp
    tp = None
    if not smoke:
        tp = np.array([lookup.get((r.symbol, r.date), np.nan) for r in test.itertuples()])
        test_preds["Rolling Mean 60"] = tp
    record("baselines", "Rolling Mean 60", _score(val, vp, mase_scale=mase_scale),
           _score(test, tp, mase_scale=mase_scale) if tp is not None else None)

    # --- logistic regression, direction only ---
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import matthews_corrcoef
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def _lr_direction(fit_frame, eval_frame):
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        lr.fit(fit_frame[F], fit_frame["target_up"])
        prob = lr.predict_proba(eval_frame[F])[:, 1]
        cls = (prob >= 0.5).astype(int)
        y = eval_frame["target_up"].to_numpy()
        return {"balanced_acc": balanced_accuracy(y, cls),
                "acc": float(np.mean(cls == y)),
                "mcc": float(matthews_corrcoef(y, cls)) if len(np.unique(y)) > 1 else 0.0}
    results["validation"].setdefault("direction_only", {})["Logistic Regression"] = \
        _lr_direction(train, val)
    if not smoke:
        results["test"].setdefault("direction_only", {})["Logistic Regression"] = \
            _lr_direction(dev, test)
    print("[val] direction_only/Logistic Regression recorded", flush=True)

    # --- tree references + CatBoost (forecaster interface) ---
    ref_factories = {"Random Forest": make_random_forest}
    if not smoke:
        ref_factories["Stacking"] = make_stacking_forecaster
    rf_model = None
    for name, factory in ref_factories.items():
        m = _fit_forecaster(factory, seeds, train)
        if name == "Random Forest":
            rf_model = m
        vp = m.predict_return(val[F])
        val_preds[name] = vp
        vm = _score(val, vp, m.predict_up_probability(val[F]), mase_scale)
        tm = None
        if not smoke:
            m2 = _fit_forecaster(factory, seeds, dev)
            tp = m2.predict_return(test[F])
            test_preds[name] = tp
            tm = _score(test, tp, m2.predict_up_probability(test[F]), mase_scale)
        record("trees", name, vm, tm)
    m = _fit_forecaster(make_catboost, seeds, train)
    vp = m.predict_return(val[F])
    val_preds["CatBoost"] = vp
    vm = _score(val, vp, m.predict_up_probability(val[F]), mase_scale)
    tm = None
    if not smoke:
        m2 = _fit_forecaster(make_catboost, seeds, dev)
        tp = m2.predict_return(test[F])
        test_preds["CatBoost"] = tp
        tm = _score(test, tp, m2.predict_up_probability(test[F]), mase_scale)
    record("trees", "CatBoost", vm, tm)

    # --- ARIMA (univariate, frame API; orders frozen for the refit) ---
    ar = ArimaReturnForecaster().fit(train)
    vp = ar.predict(val).reindex(val.index).to_numpy()
    val_preds["ARIMA"] = vp
    vm = _score(val, vp, mase_scale=mase_scale)
    tm = None
    if not smoke:
        frozen = {s: list(o) if o else None for s, o in ar.chosen_.items()}
        ar2 = ArimaReturnForecaster().fit(dev, orders_by_symbol=frozen)
        tp = ar2.predict(test).reindex(test.index).to_numpy()
        test_preds["ARIMA"] = tp
        tm = _score(test, tp, mase_scale=mase_scale)
    record("arima", "ARIMA (per-symbol, AIC order)", vm, tm)
    results["arima_orders"] = {s: (list(o) if o else None)
                               for s, o in ar.chosen_.items()}

    # --- GRU / LSTM (sequence models; seed-ensembled in the full run) ---
    for cell in ("gru", "lstm"):
        name = cell.upper()
        epochs = 3 if smoke else 25
        per_seed: dict = {}
        v_rets, v_probs, t_rets, t_probs = [], [], [], []
        for sd in seeds:
            sf = SequenceForecaster(cell=cell, epochs=epochs, seed=sd,
                                    features=F).prepare(featured)
            sf.fit(train)
            pr, pu = sf.predict_return(val), sf.predict_up_probability(val)
            per_seed[str(sd)] = _score(val, pr, pu, mase_scale)
            v_rets.append(pr)
            v_probs.append(pu)
            if not smoke:
                sf2 = SequenceForecaster(cell=cell, epochs=epochs, seed=sd,
                                         features=F).prepare(featured)
                sf2.fit(dev)
                t_rets.append(sf2.predict_return(test))
                t_probs.append(sf2.predict_up_probability(test))
        results.setdefault("sequence_per_seed", {})[name] = per_seed
        vp = np.stack(v_rets).mean(axis=0)
        vprob = np.stack(v_probs).mean(axis=0)
        val_preds[name] = vp
        vm = _score(val, vp, vprob, mase_scale)
        tm = None
        if not smoke:
            tp = np.stack(t_rets).mean(axis=0)
            test_preds[name] = tp
            tm = _score(test, tp, np.stack(t_probs).mean(axis=0), mase_scale)
        record("sequence", name, vm, tm)

    # --- fair head-to-head on identical rows ---
    results["common_subset_validation"] = _common_subset(val, val_preds)
    cs = results["common_subset_validation"]
    print(f"[common-val] n={cs['n']}/{cs['rows_total']}: " + "  ".join(
        f"{k} {v['skill_pct']:+.2f}%" for k, v in cs["models"].items()), flush=True)
    if not smoke:
        results["common_subset_test"] = _common_subset(test, test_preds)

    # --- HMM regimes (descriptive): RF errors by regime of target date ---
    mr = MarketRegimes().fit(featured, train_end=pd.Timestamp(splits["_cutoffs"]["train"][1]))
    labels = mr.decode()
    hmm: dict = {"state_stats_train": mr.state_stats_, "by_split": {}}
    for split_name, frame in (("validation", val), ("test", test)):
        if split_name == "test" and smoke:
            continue
        pred = rf_model.predict_return(frame[F])
        d = frame[["target_date"]].copy()
        d["regime"] = d["target_date"].map(labels)
        d["err_model"] = np.abs(frame["target_return"].to_numpy() - pred)
        d["err_pers"] = np.abs(frame["target_return"].to_numpy())
        entry = {}
        for regime, g in d.groupby("regime"):
            entry[regime] = {
                "rows": int(len(g)),
                "share": float(len(g) / len(d)),
                "rf_mae": float(g["err_model"].mean()),
                "persistence_mae": float(g["err_pers"].mean()),
                "rf_skill_pct": float((1 - g["err_model"].mean()
                                       / g["err_pers"].mean()) * 100)}
        hmm["by_split"][split_name] = entry
        print(f"[hmm] {split_name}: " + "  ".join(
            f"{r} skill {e['rf_skill_pct']:+.2f}% (share {e['share']:.0%})"
            for r, e in entry.items()), flush=True)
    results["hmm_regimes"] = hmm
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    res = run(args.smoke)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    out = (ROOT / "results" / "new_models"
           / ("smoke_results.json" if args.smoke else "experiment_results.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print("saved:", out)


if __name__ == "__main__":
    main()
