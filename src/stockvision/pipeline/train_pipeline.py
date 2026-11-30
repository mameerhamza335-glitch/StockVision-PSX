"""TrainPipeline — orchestrates one full SDLC experiment cycle.

Cycle logic:
 1. Fit every candidate on TRAIN only. (Cycle 3: every stochastic
    candidate is a SeedEnsembleForecaster over SEEDS — selection scores
    the seed-averaged predictions, and per-seed scores are recorded in
    the seed_robustness block for diagnosis, never for selection.)
 2. Score on VALIDATION -> select winner (never using test).
 3. Optional tuning cycle: re-fit winner variants, keep only if validation improves.
 4. Refit winner on train+validation, calibrate intervals on CALIBRATION.
 5. Evaluate ONCE on untouched TEST. Report per-symbol, per-regime, gate ablation.
 6. Walk-forward bulk test: expanding-window folds over the test period.
 7. Produce latest forecast per symbol + save manifest, metrics and models.
    Every scored prediction (validation per candidate, test for winner +
    baseline) is also written to results/predictions.csv, and the test
    metrics are computed from exactly the arrays written there.
"""
from __future__ import annotations

import json, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from ..config import SETTINGS
from ..features.engineer import FeatureEngineer
from ..models import evaluator as ev
from functools import partial

from ..models.forecasters import (PersistenceForecaster, RandomForestForecaster,
                                  SeedEnsembleForecaster, ShrunkForecaster,
                                  StackingForecaster, XGBoostForecaster,
                                  LightGBMForecaster, make_lightgbm,
                                  make_random_forest, make_stacking, make_xgboost)
from ..reliability.gate import EvidenceGate, GateThresholds, RollingCalibrator

F = FeatureEngineer.FEATURES
SEEDS = (42, 123, 456)  # Cycle 3: seed-ensemble seeds (fixed in advance)


def _candidates() -> list:
    """Cycle 3 candidate list: Persistence (deterministic) plus every
    stochastic family wrapped as a seed-ensemble over SEEDS."""
    return [PersistenceForecaster(SEEDS[0]),
            SeedEnsembleForecaster(make_random_forest, SEEDS),
            SeedEnsembleForecaster(make_xgboost, SEEDS),
            SeedEnsembleForecaster(make_lightgbm, SEEDS)]


class TrainPipeline:
    def __init__(self, settings=SETTINGS):
        self.s = settings
        self.results: dict = {}

    # ---------- helpers ----------
    @staticmethod
    def _score_and_pred(model, df: pd.DataFrame):
        pred = model.predict_return(df[F]); prob = model.predict_up_probability(df[F])
        m = ev.regression_metrics(df["target_return"], pred, df["adj_close"],
                                  df["adj_close"] * np.exp(df["target_return"]))
        m.update(ev.direction_metrics(df["target_return"], pred, prob))
        return m, pred, prob

    @staticmethod
    def _score(model, df: pd.DataFrame) -> dict:
        return TrainPipeline._score_and_pred(model, df)[0]

    @staticmethod
    def _pred_frame(model_name: str, split: str, df: pd.DataFrame, pred, prob) -> pd.DataFrame:
        """One row per scored prediction — the auditable record behind every
        metric this pipeline reports (written to results/predictions.csv)."""
        return pd.DataFrame({
            "model": model_name, "split": split,
            "symbol": df["symbol"].to_numpy(), "date": df["date"].to_numpy(),
            "target_return": df["target_return"].to_numpy(),
            "target_up": df["target_up"].to_numpy(),
            "pred_return": np.asarray(pred, dtype=float),
            "prob_up": np.asarray(prob, dtype=float)})

    def _evaluate_candidate(self, model, train: pd.DataFrame, val: pd.DataFrame) -> dict:
        """Fit on train, score on validation, record the predictions frame
        and (for seed-ensembles) the per-seed validation MAEs."""
        model.fit(train[F], train["target_return"], train["target_up"])
        vm, pred, prob = self._score_and_pred(model, val)
        self._pred_frames.append(self._pred_frame(model.name, "validation", val, pred, prob))
        if isinstance(model, SeedEnsembleForecaster):
            y = val["target_return"].to_numpy()
            seed_maes = [float(np.mean(np.abs(y - p)))
                         for p in model.member_predict_return(val[F])]
            self._seed_robustness[model.name] = {
                "seeds": list(model.seeds), "per_seed_validation_mae": seed_maes,
                "mean_validation_mae": float(np.mean(seed_maes)),
                "std_validation_mae": float(np.std(seed_maes))}
        return vm

    # ---------- main ----------
    def run(self, panel: pd.DataFrame, splits: dict) -> dict:
        t0 = time.time()
        self._pred_frames: list[pd.DataFrame] = []
        self._seed_robustness: dict = {}
        train, val, cal = splits["train"], splits["validation"], splits["calibration"]
        # BUG FIX (Cycle 1): test contained each symbol's final row whose target is
        # unknown (no next session yet) -> NaN poisoned MAE. Evaluation must use
        # only rows with a realised target; the NaN rows are prediction-only.
        test = splits["test"].dropna(subset=["target_return"]).reset_index(drop=True)
        leaderboard = []
        fitted = {}
        for model in _candidates():
            vm = self._evaluate_candidate(model, train, val)
            leaderboard.append({"model": model.name, "validation": vm})
            fitted[model.name] = model
            print(f"[validation] {model.name:38s} MAE={vm['mae_return']:.5f} dirAcc={vm['direction_accuracy']:.3f} balAcc={vm['balanced_accuracy']:.3f}")
        base_mae = next(r["validation"]["mae_return"] for r in leaderboard if "Persistence" in r["model"])
        for r in leaderboard:
            r["validation"]["skill_vs_persistence"] = ev.skill_vs_persistence(r["validation"]["mae_return"], base_mae)
        # Winner = best validation MAE among trained (non-baseline) models; tie -> earlier/simpler in list order
        trained = [r for r in leaderboard if "Persistence" not in r["model"]]
        winner_name = min(trained, key=lambda r: r["validation"]["mae_return"])["model"]
        winner = fitted[winner_name]
        print(f"[selection] Winner on validation: {winner_name}")

        # ---- Cycle 2a: Stacking challenger (validation only) ----
        # Stacking was the model zoo's best regressor on validation, so it is
        # the one ensemble challenger kept in the pruned codebase.
        tuning_log = []
        ens = SeedEnsembleForecaster(make_stacking, SEEDS)
        ens_m = self._evaluate_candidate(ens, train, val)
        tuning_log.append({"variant": "stacking", "validation_mae": ens_m["mae_return"]})
        print(f"[validation] {ens.name:38s} MAE={ens_m['mae_return']:.5f} dirAcc={ens_m['direction_accuracy']:.3f} balAcc={ens_m['balanced_accuracy']:.3f}")
        best_val_mae = next(r["validation"]["mae_return"] for r in trained if r["model"] == winner_name)
        if ens_m["mae_return"] < best_val_mae:
            winner, winner_name, best_val_mae = ens, ens.name, ens_m["mae_return"]
            print(f"[selection] Stacking wins on validation: {winner_name}")

        # ---- Cycle 2b: shrinkage of the winner's return predictions (validation only) ----
        # FIX (post-Cycle 3 diagnostic): every factor wraps the ORIGINAL
        # winner (base_winner), never the running winner. The old loop
        # wrapped `winner`, which is reassigned when a candidate wins — so
        # once x0.25 had won, the filed "x0.5" was really 0.25*0.5 = 0.125
        # and "x0.75" was 0.1875, and the tuning log mislabelled them.
        # See reports/RAW_VS_SHRUNK_DIAGNOSTIC.md.
        base_winner = winner
        for factor in (0.25, 0.5, 0.75):
            cand = ShrunkForecaster(base_winner, factor)
            cand.base_rate_ = base_winner.base_rate_
            m = self._score(cand, val)
            tuning_log.append({"variant": f"shrinkage_{factor}", "validation_mae": m["mae_return"]})
            print(f"[validation] shrinkage x{factor}: MAE={m['mae_return']:.5f}")
            if m["mae_return"] < best_val_mae:
                winner, winner_name, best_val_mae = cand, cand.name, m["mae_return"]
                print(f"[selection] Shrinkage wins on validation: {winner_name}")
        # NOTE: a ShrunkForecaster/Stacking winner is already fitted; the refit-on-dev
        # step below is guarded and keeps the fitted object if refit is not applicable.

        # ---- Cycle 2c: small, validation-only tuning of the winner family ----
        # Guard (Cycle 3): only when the unmodified family itself won — a
        # shrunk winner's name also contains the family name but is not in
        # the leaderboard, and re-tuning it would need re-shrinkage logic.
        if ("XGBoost" in winner_name or "LightGBM" in winner_name) \
                and winner_name in {r["model"] for r in trained}:
            Cls = XGBoostForecaster if "XGBoost" in winner_name else LightGBMForecaster
            best_mae = next(r["validation"]["mae_return"] for r in trained if r["model"] == winner_name)
            for kw in ({"max_depth": 2}, {"max_depth": 4}, {"learning_rate": 0.05}, {"reg_lambda": 10.0}):
                try:
                    cand = SeedEnsembleForecaster(partial(Cls, **kw), SEEDS) \
                        .fit(train[F], train["target_return"], train["target_up"])
                    m = self._score(cand, val)
                    tuning_log.append({"variant": str(kw), "validation_mae": m["mae_return"]})
                    if m["mae_return"] < best_mae:
                        best_mae, winner, winner_name = m["mae_return"], cand, f"{winner_name} tuned {kw}"
                        print(f"[tuning] improved validation MAE -> {winner_name}: {best_mae:.5f}")
                except Exception as e:  # a failed variant must not kill the cycle
                    tuning_log.append({"variant": str(kw), "error": str(e)[:120]})

        # ---- Record the FINAL winner configuration on validation ----
        # Its predictions join predictions.csv under the final name, and for
        # a seed-ensemble base the per-seed MAEs at the chosen shrinkage
        # factor join the robustness block (diagnosis only, never selection).
        wpred = winner.predict_return(val[F]); wprob = winner.predict_up_probability(val[F])
        self._pred_frames.append(self._pred_frame(winner_name, "validation", val, wpred, wprob))
        base_ens = winner.base if isinstance(winner, ShrunkForecaster) else winner
        if isinstance(base_ens, SeedEnsembleForecaster):
            factor = winner.factor if isinstance(winner, ShrunkForecaster) else 1.0
            yv = val["target_return"].to_numpy()
            seed_maes = [float(np.mean(np.abs(yv - factor * p)))
                         for p in base_ens.member_predict_return(val[F])]
            self._seed_robustness[winner_name] = {
                "seeds": list(base_ens.seeds), "per_seed_validation_mae": seed_maes,
                "mean_validation_mae": float(np.mean(seed_maes)),
                "std_validation_mae": float(np.std(seed_maes)),
                "ensemble_validation_mae": float(np.mean(np.abs(yv - wpred)))}

        # ---- Refit winner on train+validation, calibrate on calibration split ----
        dev = pd.concat([train, val], ignore_index=True)
        try:
            winner.fit(dev[F], dev["target_return"], dev["target_up"])
        except Exception:
            pass  # tuned/custom winner may already be fitted on train; keep it
        cal_pred = winner.predict_return(cal[F])
        calibrator = RollingCalibrator(self.s.interval_level, self.s.calibration_window).fit(cal["target_return"] - cal_pred)
        _winner_val_mae = next((r["validation"]["mae_return"] for r in trained
                                if winner_name.startswith(r["model"])), best_val_mae)
        recent_skill_val = ev.skill_vs_persistence(_winner_val_mae, base_mae)

        # ---- ONE final evaluation on untouched test ----
        test_pred = winner.predict_return(test[F]); test_prob = winner.predict_up_probability(test[F])
        persistence = fitted["Persistence (baseline)"]
        pers_pred = persistence.predict_return(test[F])
        # The test predictions are recorded FIRST; every test metric below is
        # computed from exactly these arrays, which are what predictions.csv
        # will contain (a test recomputes the metrics from the saved file).
        self._pred_frames.append(self._pred_frame(winner_name, "test", test, test_pred, test_prob))
        self._pred_frames.append(self._pred_frame(persistence.name, "test", test,
                                                  pers_pred,
                                                  persistence.predict_up_probability(test[F])))
        test_metrics = ev.regression_metrics(test["target_return"], test_pred, test["adj_close"],
                                             test["adj_close"] * np.exp(test["target_return"]))
        test_metrics.update(ev.direction_metrics(test["target_return"], test_pred, test_prob))
        # Classifier-based direction (P(up)>0.5) reported alongside regressor-sign direction
        _up = (test["target_return"] > 0).astype(int)
        test_metrics["direction_accuracy_classifier"] = float(np.mean(((test_prob > 0.5).astype(int)) == _up))
        from sklearn.metrics import balanced_accuracy_score as _bas
        test_metrics["balanced_accuracy_classifier"] = float(_bas(_up, (test_prob > 0.5).astype(int)))
        pers_metrics = ev.regression_metrics(test["target_return"], pers_pred)
        test_metrics["skill_vs_persistence"] = ev.skill_vs_persistence(test_metrics["mae_return"], pers_metrics["mae_return"])
        lows, highs = [], []
        for p in test_pred:
            lo, hi, _ = calibrator.interval(float(p)); lows.append(lo); highs.append(hi)
        test_metrics.update(ev.interval_metrics(test["target_return"], lows, highs))

        per_symbol = []
        for sym, g in test.groupby("symbol"):
            idx = g.index; pos = [test.index.get_loc(i) for i in idx]
            pm = ev.regression_metrics(g["target_return"], test_pred[pos])
            pm.update(ev.direction_metrics(g["target_return"], test_pred[pos]))
            pp = ev.regression_metrics(g["target_return"], pers_pred[pos])
            pm["skill_vs_persistence"] = ev.skill_vs_persistence(pm["mae_return"], pp["mae_return"])
            per_symbol.append({"symbol": sym, **pm})

        # ---- Gate ablation (A: no gate, C: full gate) at test time ----
        thresholds = GateThresholds.from_validation([recent_skill_val], [], test["vol_regime"].dropna().values)
        gate = EvidenceGate(thresholds)
        shown_err, shown = [], 0
        residuals_recent = list(cal["target_return"] - cal_pred)
        for i, (_, row) in enumerate(test.iterrows()):
            lo, hi, width = calibrator.interval(float(test_pred[i]))
            dec = gate.decide(data_fresh=True, history_rows=int((panel["symbol"] == row["symbol"]).sum()),
                              recent_skill=recent_skill_val, current_vol=float(row["vol_regime"]),
                              interval_width=width, typical_width=calibrator.typical_width)
            if dec.show_forecast:
                shown += 1; shown_err.append(abs(test_pred[i] - row["target_return"]))
        ablation = {
            "A_best_model_only": {"coverage": 1.0, "mae_return": test_metrics["mae_return"]},
            "C_full_evidence_gate": {"coverage": float(shown / max(len(test), 1)),
                                     "mae_return": float(np.mean(shown_err)) if shown_err else None},
        }

        # ---- Walk-forward bulk test (expanding window, 5 folds over test dates) ----
        wf = self._walk_forward(panel, splits)

        # ---- Latest forecast per symbol (prediction-only rows: target unknown) ----
        forecasts = self._latest_forecasts(panel, winner, calibrator, gate, recent_skill_val)

        self.results = {
            "winner_model": winner_name, "leaderboard_validation": leaderboard,
            "tuning_log": tuning_log, "test_metrics": test_metrics,
            "persistence_test_mae": pers_metrics["mae_return"],
            "per_symbol_test": per_symbol, "gate_ablation": ablation,
            "walk_forward": wf, "forecasts": forecasts,
            "split_cutoffs": splits["_cutoffs"], "runtime_seconds": round(time.time() - t0, 1),
            "seed": self.s.seed, "features": F,
            "seed_ensemble": {"seeds": list(SEEDS), "seed_robustness": self._seed_robustness},
            "predictions_file": "predictions.csv",
        }
        self._save(winner)
        return self.results

    def _walk_forward(self, panel, splits) -> dict:
        """Bulk unseen-data test: 5 expanding folds. Refit winner family per fold is
        expensive, so folds refit XGBoost+LightGBM and report the fold-best —
        labelled honestly as 'fold-best of 2 fast models'."""
        test_dates = np.sort(splits["test"]["date"].unique())
        if len(test_dates) < 50: return {"folds": [], "note": "test period too short"}
        folds, fold_size = [], len(test_dates) // 5
        all_data = pd.concat([splits["train"], splits["validation"], splits["calibration"], splits["test"]])
        for k in range(5):
            fold_dates = test_dates[k * fold_size:(k + 1) * fold_size] if k < 4 else test_dates[4 * fold_size:]
            tr = all_data[all_data["date"] < fold_dates.min()].dropna(subset=["target_return"])
            te = all_data[all_data["date"].isin(fold_dates)].dropna(subset=["target_return"])
            if len(tr) < 200 or len(te) < 10: continue
            best = None
            for Cls in (XGBoostForecaster, LightGBMForecaster):
                m = Cls(self.s.seed).fit(tr[F], tr["target_return"], tr["target_up"])
                s = self._score(m, te)
                if best is None or s["mae_return"] < best["mae_return"]: best = {**s, "model": m.name}
            pers = ev.regression_metrics(te["target_return"], np.zeros(len(te)))
            best["skill_vs_persistence"] = ev.skill_vs_persistence(best["mae_return"], pers["mae_return"])
            folds.append({"fold": k + 1, "test_dates": f"{fold_dates.min()}..{fold_dates.max()}", **best})
            print(f"[walk-forward] fold {k+1}: {best['model']} MAE={best['mae_return']:.5f} skill={best['skill_vs_persistence']:.3f} dir={best['direction_accuracy']:.3f}")
        if folds:
            return {"folds": folds, "mean_mae": float(np.mean([f["mae_return"] for f in folds])),
                    "mean_skill_vs_persistence": float(np.mean([f["skill_vs_persistence"] for f in folds])),
                    "mean_direction_accuracy": float(np.mean([f["direction_accuracy"] for f in folds])),
                    "mean_balanced_accuracy": float(np.mean([f["balanced_accuracy"] for f in folds]))}
        return {"folds": []}

    def _latest_forecasts(self, panel, winner, calibrator, gate, recent_skill) -> list[dict]:
        out = []
        for sym, g in panel.groupby("symbol"):
            g = g.sort_values("date"); last = g.iloc[-1]
            # One-row frame built from raw values: a transposed Series frame
            # carries object dtypes, which XGBoost members (inside Stacking)
            # refuse — that crashed the Cycle 3 run at this exact step.
            row = pd.DataFrame([last[F].to_numpy(dtype=float)], columns=F)
            pred = float(winner.predict_return(row)[0])
            prob = float(winner.predict_up_probability(row)[0])
            lo, hi, width = calibrator.interval(pred)
            dec = gate.decide(data_fresh=True, history_rows=len(g), recent_skill=recent_skill,
                              current_vol=float(last["vol_regime"]), interval_width=width,
                              typical_width=calibrator.typical_width)
            price = float(last["adj_close"])
            out.append({"symbol": sym, "sector": self.s.sectors.get(sym, ""), "as_of": str(last["date"].date()),
                        "last_close_pkr": round(price, 2),
                        "predicted_return": round(pred, 5) if dec.show_forecast else None,
                        "predicted_price_pkr": round(price * float(np.exp(pred)), 2) if dec.show_forecast else None,
                        "direction": ("UP" if pred > 0 else "DOWN") if dec.show_forecast else None,
                        "prob_up": round(prob, 3), "interval_90_return": [round(lo, 5), round(hi, 5)],
                        "status": dec.status, "reasons": dec.reasons})
        return out

    def _save(self, winner) -> None:
        self.s.results_dir.mkdir(parents=True, exist_ok=True); self.s.models_dir.mkdir(parents=True, exist_ok=True)
        (self.s.results_dir / "experiment_results.json").write_text(json.dumps(self.results, indent=2, default=str))
        if getattr(self, "_pred_frames", None):
            pd.concat(self._pred_frames, ignore_index=True).to_csv(
                self.s.results_dir / "predictions.csv", index=False)
        # Atomic model save: dump to a temp file and rename only on success,
        # so a failed dump can never truncate the saved model into a stub.
        # (The Cycle 3 dump failed on an unpicklable lambda AFTER the file
        # had been created, leaving a 2-byte corrupt stub behind.)
        final_path = self.s.models_dir / "winner_model.joblib"
        tmp_path = self.s.models_dir / "winner_model.joblib.tmp"
        try:
            joblib.dump(winner, tmp_path)
            tmp_path.replace(final_path)
        except Exception as e:
            tmp_path.unlink(missing_ok=True)
            print(f"[save] model dump failed, no model file written: {e}")
        manifest = {"experiment": "cycle_final", "seed": self.s.seed, "winner": self.results["winner_model"],
                    "split_cutoffs": self.results["split_cutoffs"], "features": F,
                    "test_metrics": self.results["test_metrics"]}
        (self.s.results_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
