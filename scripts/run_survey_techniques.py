"""Survey-techniques experiment (2026-11-25).

Tests four techniques shortlisted from the 2020-2026 literature survey
(reports in ~/workspace/research_notes/ml-stock-prediction-papers-2020-2026-*)
on top of StockVision's existing 23 causal features:

  A. Causal wavelet denoising features (trailing-window DWT only - a
     full-sample wavelet fit would be leakage and is NOT used).
  B. Cross-asset features: USD/PKR (PKR=X) and Brent oil (BZ=F) lagged
     returns, aligned strictly causally (merge-asof backward + 1-session lag).
  C. Causal regime features: volatility tercile (train-fitted thresholds)
     and trend regime.
  D. Dynamic feature selection: permutation importance measured on
     validation, top-k features, refit (selection on validation only,
     exactly like every other selection decision in this project).

Judging rule (pre-set, same as the main pipeline): VALIDATION MAE of the
RF x0.25 winner configuration. Reference: RF x0.25 validation MAE 0.013192,
raw RF 0.013232, persistence 0.013205 (results/experiment_results.json).
The test set is never touched by this script.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error

from stockvision.config import SETTINGS
from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer

SEED = 42
OUT = Path(__file__).resolve().parents[1] / "results" / "survey_techniques_results.json"
results: dict = {"reference": {"rf_x025_validation_mae": 0.013192285510357001,
                               "rf_raw_validation_mae": 0.01323186429690011,
                               "persistence_validation_mae": 0.013205397729452227},
                 "variants": {}}


def save() -> None:
    OUT.write_text(json.dumps(results, indent=2, default=float))


def rf_reg() -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=400, max_depth=10,
                                 min_samples_leaf=10, n_jobs=-1, random_state=SEED)


def rf_clf() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=400, max_depth=10,
                                  min_samples_leaf=10, n_jobs=-1, random_state=SEED)


def evaluate(name: str, cols: list[str], train: pd.DataFrame, val: pd.DataFrame) -> dict:
    """Fit RF (+LGBM second opinion) on train, judge on validation only."""
    tr = train.dropna(subset=cols + ["target_return"]).reset_index(drop=True)
    va = val.dropna(subset=cols + ["target_return"]).reset_index(drop=True)
    reg = rf_reg().fit(tr[cols], tr["target_return"])
    pred = reg.predict(va[cols])
    clf = rf_clf().fit(tr[cols], tr["target_up"])
    prob = clf.predict_proba(va[cols])[:, 1]
    out = {"features": cols, "n_train": len(tr), "n_val": len(va)}
    for f in (1.0, 0.75, 0.5, 0.25):
        p = pred * f
        out[f"mae_x{f}"] = float(mean_absolute_error(va["target_return"], p))
        if f == 0.25:
            yhat = (p > 0).astype(int)
            out["direction_accuracy_x0.25"] = float((yhat == va["target_up"]).mean())
            out["balanced_accuracy_x0.25"] = float(
                balanced_accuracy_score(va["target_up"], yhat))
    out["balanced_accuracy_classifier"] = float(
        balanced_accuracy_score(va["target_up"], (prob >= 0.5).astype(int)))
    try:
        from lightgbm import LGBMRegressor
        lgbm = LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03,
                             subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                             random_state=SEED, n_jobs=-1, verbose=-1)
        lgbm.fit(tr[cols], tr["target_return"])
        out["lgbm_mae_raw"] = float(mean_absolute_error(va["target_return"],
                                                        lgbm.predict(va[cols])))
    except Exception as e:  # second opinion only
        out["lgbm_error"] = str(e)
    results["variants"][name] = out
    save()
    print(f"[{name}] val MAE x0.25 = {out['mae_x0.25']:.6f} "
          f"(raw {out['mae_x1.0']:.6f}) bal-acc clf = {out['balanced_accuracy_classifier']:.4f}",
          flush=True)
    return out


def main() -> None:
    t0 = time.time()
    panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
    panel = panel[panel.groupby("symbol")["date"].transform("count")
                  >= SETTINGS.min_rows_per_symbol]
    featured = FeatureEngineer().build_panel(panel)
    splits = ChronologicalSplitter(SETTINGS.split).split(featured)
    train, val = splits["train"], splits["validation"]
    F = FeatureEngineer.FEATURES
    print(f"[data] train={len(train)} validation={len(val)}", flush=True)

    # ---- Baseline (must reproduce the published numbers) -------------------
    evaluate("baseline_23feat", F, train, val)

    # ---- A. Causal wavelet denoising --------------------------------------
    try:
        import pywt

        def causal_denoise(logclose: np.ndarray, win: int = 250) -> np.ndarray:
            out = np.full(len(logclose), np.nan)
            for t in range(len(logclose)):
                lo = max(0, t - win + 1)
                seg = logclose[lo:t + 1]
                if len(seg) < 64:
                    continue
                coeffs = pywt.wavedec(seg, "db4", level=3)
                sigma = np.median(np.abs(coeffs[-1])) / 0.6745
                thr = sigma * np.sqrt(2 * np.log(len(seg))) if sigma > 0 else 0.0
                new = [coeffs[0]] + [pywt.threshold(c, thr, mode="soft")
                                     for c in coeffs[1:]]
                rec = pywt.waverec(new, "db4")
                out[t] = rec[len(seg) - 1]  # value at time t only: causal
            return out

        wframes = []
        for sym, g0 in panel.sort_values("date").groupby("symbol"):
            sub = g0.sort_values("date")
            g = sub[["date"]].copy()
            lc = np.log(sub["adj_close"].to_numpy())
            den = causal_denoise(lc)
            g["w_ret_1"] = pd.Series(den).diff().to_numpy()
            g["w_mom_10"] = (pd.Series(den) - pd.Series(den).shift(10)).to_numpy()
            g["symbol"] = sym
            wframes.append(g)
        wfeat = pd.concat(wframes, ignore_index=True)
        feat_a = featured.merge(wfeat, on=["symbol", "date"], how="left")
        sp_a = ChronologicalSplitter(SETTINGS.split).split(feat_a)
        evaluate("A_causal_wavelet", F + ["w_ret_1", "w_mom_10"],
                 sp_a["train"], sp_a["validation"])
    except Exception as e:
        results["variants"]["A_causal_wavelet"] = {"error": str(e)}
        save()
        print(f"[A] FAILED: {e}", flush=True)

    # ---- B. Cross-asset: USD/PKR + Brent ----------------------------------
    try:
        import yfinance as yf

        cross = {}
        for ticker, prefix in (("PKR=X", "usdpkr"), ("BZ=F", "brent")):
            h = yf.Ticker(ticker).history(start="2007-01-01", auto_adjust=True)
            if len(h) == 0:
                raise RuntimeError(f"no data for {ticker}")
            s = np.log(h["Close"])
            cdf = pd.DataFrame({"date": h.index.tz_localize(None).normalize(),
                                f"{prefix}_ret_1": s.diff().to_numpy(),
                                f"{prefix}_ret_5": s.diff().rolling(5).sum().to_numpy()})
            cross[prefix] = cdf
        cdf = cross["usdpkr"].merge(cross["brent"], on="date", how="outer").sort_values("date")
        feat_b = featured.sort_values("date").copy()
        feat_b = pd.merge_asof(feat_b, cdf, on="date", direction="backward")
        xcols = [c for c in cdf.columns if c != "date"]
        # strictly causal: use the value as of the symbol's PREVIOUS session
        feat_b = feat_b.sort_values(["symbol", "date"])
        feat_b[xcols] = feat_b.groupby("symbol")[xcols].shift(1)
        sp_b = ChronologicalSplitter(SETTINGS.split).split(
            feat_b.sort_values("date").reset_index(drop=True))
        evaluate("B_cross_asset", F + xcols, sp_b["train"], sp_b["validation"])
    except Exception as e:
        results["variants"]["B_cross_asset"] = {"error": str(e)}
        save()
        print(f"[B] FAILED: {e}", flush=True)

    # ---- C. Causal regime features ----------------------------------------
    feat_c = featured.copy()
    q1, q2 = train["vol_20"].quantile([1 / 3, 2 / 3])
    feat_c["regime_vol"] = np.digitize(feat_c["vol_20"], [q1, q2])
    feat_c["regime_trend"] = (feat_c["mom_20"] > 0).astype(int)
    sp_c = ChronologicalSplitter(SETTINGS.split).split(feat_c)
    evaluate("C_regime", F + ["regime_vol", "regime_trend"],
             sp_c["train"], sp_c["validation"])

    # ---- D. Dynamic feature selection (validation-measured importance) ----
    base = rf_reg().fit(train[F], train["target_return"])
    pi = permutation_importance(base, val[F], val["target_return"], n_repeats=3,
                                random_state=SEED, n_jobs=-1,
                                scoring="neg_mean_absolute_error")
    ranking = [F[i] for i in np.argsort(pi.importances_mean)[::-1]]
    results["feature_ranking_validation"] = ranking
    save()
    print(f"[D] ranking: {ranking}", flush=True)
    for k in (16, 12):
        evaluate(f"D_top{k}", ranking[:k], train, val)

    results["runtime_seconds"] = round(time.time() - t0, 1)
    save()
    print("[done]", json.dumps({k: v.get("mae_x0.25") for k, v in
                                results["variants"].items() if isinstance(v, dict)},
                               indent=2), flush=True)


if __name__ == "__main__":
    main()
