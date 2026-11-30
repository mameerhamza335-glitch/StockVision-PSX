"""Stage 6 — Market-context ablation, arms A-G (design: user's
forwarded review 2026-11-28, adopted with the project's rules).

FULL PERIOD (headline splits, all rows):
  A   base 23 features                        (control)
  B   base + leave-one-out proxy + policy rate
MATCHED PERIOD (rows <= 2026-10-13, the verified KSE-100 file's end;
ONE split for the whole period, identical boundaries for every arm):
  C   base + real KSE-100 + policy rate
  C2  C without the gap-count feature (does the gap indicator itself
      act as a source artifact? C vs C2 answers it)
  D   base + leave-one-out proxy + policy rate
  E   base + policy rate only
  G   base only                               (matched control)
  F1  C + fundamentals, VERIFIED publication dates only
  F2  C + fundamentals, incl. estimated dates (EXPLORATORY — never
      eligible for champion selection: estimated dates are not
      guaranteed point-in-time safe)

Comparisons: C vs D (real index vs proxy), C vs E (index effect),
D vs E (proxy effect), E vs G (policy-rate effect), F1/F2 vs C
(fundamentals effect — also scored on a common subset of identical
validation rows, see results["matched_common_subset_validation"]).
Selection on validation only; test scored once per arm as diagnosis;
the genuinely unseen holdout (sessions after 2026-11-20) is Stage 8.

Usage:
    python scripts/run_macro_experiments.py            # full (PC)
    python scripts/run_macro_experiments.py --smoke    # small check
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
from stockvision.features.fundamentals import (FUND_FEATURES_E, FUND_FEATURES_V,
                                               add_fundamental_features)
from stockvision.features.macro import (KSE_FEATURES, LOO_FEATURES, RATE_FEATURES,
                                        add_kse100_features, add_loo_proxy_features,
                                        add_policy_rate_features)
from stockvision.models.forecasters import (SeedEnsembleForecaster,
                                            make_random_forest,
                                            make_stacking_forecaster)
from stockvision.pipeline.train_pipeline import SEEDS
from stockvision.reliability.direction import balanced_accuracy

F = FeatureEngineer.FEATURES
MATCHED_END = "2026-10-13"

ARMS_FULL = [("A_base", F),
             ("B_loo_rate", F + LOO_FEATURES + RATE_FEATURES)]
ARMS_MATCHED = [("C_kse_rate", F + KSE_FEATURES + RATE_FEATURES),
                ("C2_kse_rate_nogap", F + [c for c in KSE_FEATURES
                                           if c != "kse_gap_days_20d"] + RATE_FEATURES),
                ("D_loo_rate", F + LOO_FEATURES + RATE_FEATURES),
                ("E_rate_only", F + RATE_FEATURES),
                ("G_base", F),
                ("F1_kse_rate_fundV", F + KSE_FEATURES + RATE_FEATURES + FUND_FEATURES_V),
                ("F2_kse_rate_fundE", F + KSE_FEATURES + RATE_FEATURES + FUND_FEATURES_E)]


def _score(frame, pred, prob) -> dict:
    y = frame["target_return"].to_numpy()
    err = y - pred
    mae = float(np.mean(np.abs(err)))
    base = float(np.mean(np.abs(y)))
    direction = (prob >= 0.5).astype(int)
    return {"n": int(len(frame)), "mae": mae, "baseline_mae": base,
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "skill_pct": (1.0 - mae / base) * 100.0 if base else 0.0,
            "direction_acc": float(np.mean(direction == frame["target_up"].to_numpy())),
            "classifier_balanced_acc": balanced_accuracy(
                frame["target_up"].to_numpy(), (prob >= 0.5).astype(int))}


def _breakdowns(frame, pred) -> dict:
    d = frame[["symbol", "date", "target_return"]].copy()
    d["err"] = np.abs(d["target_return"] - pred)
    d["base_err"] = np.abs(d["target_return"])
    per_symbol, per_year = {}, {}
    for sym, g in d.groupby("symbol"):
        per_symbol[sym] = (1.0 - g["err"].mean() / g["base_err"].mean()) * 100.0
    for yr, g in d.groupby(d["date"].dt.year):
        per_year[str(yr)] = (1.0 - g["err"].mean() / g["base_err"].mean()) * 100.0
    return {"skill_by_symbol": {k: round(v, 3) for k, v in per_symbol.items()},
            "skill_by_year": {k: round(v, 3) for k, v in per_year.items()}}


def _fit(factory, seeds, train, cols):
    m = (SeedEnsembleForecaster(factory, seeds) if len(seeds) > 1
         else factory(seeds[0]))
    m.fit(train[cols], train["target_return"], train["target_up"])
    return m


def _run_period(frame, arms, families, seeds, smoke, results, tag,
                common_subset_arms=()):
    frame = frame.reset_index(drop=True)
    splits = ChronologicalSplitter(SETTINGS.split).split(frame)
    results.setdefault("periods", {})[tag] = {
        "rows": int(len(frame)), "cutoffs": splits["_cutoffs"]}
    fitted_val = {}
    for arm_name, cols in arms:
        train = splits["train"].dropna(subset=cols).reset_index(drop=True)
        val = splits["validation"].dropna(subset=cols).reset_index(drop=True)
        test = (splits["test"].dropna(subset=["target_return"] + cols)
                .reset_index(drop=True))
        dev = pd.concat([train, val], ignore_index=True)
        if len(train) < 50 or len(val) < 20:
            msg = (f"train {len(train)} / val {len(val)} complete rows — "
                   f"insufficient to fit; arm not run")
            results.setdefault("skipped", {})[f"{tag}/{arm_name}"] = msg
            print(f"[skip] {tag}/{arm_name}: {msg}", flush=True)
            continue
        for fam_name, factory in families.items():
            key = f"{tag}/{arm_name}/{fam_name}"
            m = _fit(factory, seeds, train, cols)
            pred = m.predict_return(val[cols])
            vm = _score(val, pred, m.predict_up_probability(val[cols]))
            if not smoke:
                vm.update(_breakdowns(val, pred))
            results.setdefault("validation", {})[key] = vm
            fitted_val[(arm_name, fam_name)] = (m, cols, val)
            print(f"[val] {key}: n={vm['n']} MAE {vm['mae']:.6f}  skill "
                  f"{vm['skill_pct']:+.2f}%  bal-acc {vm['classifier_balanced_acc']:.3f}",
                  flush=True)
            if not smoke:
                m2 = _fit(factory, seeds, dev, cols)
                tpred = m2.predict_return(test[cols])
                tm = _score(test, tpred, m2.predict_up_probability(test[cols]))
                tm.update(_breakdowns(test, tpred))
                results.setdefault("test", {})[key] = tm
                print(f"[test] {key}: MAE {tm['mae']:.6f}  skill {tm['skill_pct']:+.2f}%",
                      flush=True)
    # Common-subset validation: score the listed arms' fitted models on
    # the INTERSECTION of their complete validation rows (identical
    # rows, identical boundaries) — the strict F-vs-C comparison.
    if common_subset_arms:
        fam_name = next(iter(families))
        present = [a for a in common_subset_arms
                   if (a, fam_name) in fitted_val]
        if len(present) < 2:
            print(f"[common-subset val] {tag}: skipped — fewer than two "
                  f"of the listed arms ran", flush=True)
            return
        frames = []
        for arm_name in present:
            _m, cols, val = fitted_val[(arm_name, fam_name)]
            frames.append(val.dropna(subset=cols))
        common = frames[0]
        for other in frames[1:]:
            common = common.merge(other[["symbol", "date"]],
                                  on=["symbol", "date"], how="inner")
        block = {"rows": int(len(common))}
        for arm_name in present:
            m, cols, _val = fitted_val[(arm_name, fam_name)]
            block[arm_name] = _score(common, m.predict_return(common[cols]),
                                     m.predict_up_probability(common[cols]))
        results.setdefault("matched_common_subset_validation", {})[tag] = block
        print(f"[common-subset val] {tag}: {len(common)} identical rows -> "
              + ", ".join(f"{a} skill {block[a]['skill_pct']:+.2f}%"
                          for a in present), flush=True)


def run(smoke: bool) -> dict:
    panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
    panel = panel[panel.groupby("symbol")["date"].transform("count")
                  >= SETTINGS.min_rows_per_symbol]
    featured = FeatureEngineer().build_panel(panel)
    index = pd.read_csv(ROOT / "data" / "fundamentals" / "kse100_index_history.csv",
                        parse_dates=["date"])
    rates = pd.read_csv(ROOT / "data" / "fundamentals" / "sbp_policy_rate.csv",
                        parse_dates=["effective_date"])
    harm = pd.read_csv(ROOT / "data" / "news" / "psxpert"
                       / "harmonized_historical_fundamentals.csv")
    sessions = np.sort(panel["date"].unique())
    featured = add_kse100_features(featured, index, sessions=sessions)
    featured = add_loo_proxy_features(featured)
    featured = add_policy_rate_features(featured, rates)
    featured = add_fundamental_features(featured, harm, verified_only=True, prefix="f1_")
    featured = add_fundamental_features(featured, harm, verified_only=False, prefix="f2_")
    gap_nan = int(featured["kse_ret_1d"].isna().sum())
    print(f"[kse] rows with no honest one-session index return "
          f"(session or predecessor unobserved): {gap_nan} of {len(featured)}",
          flush=True)
    if smoke:
        featured = featured[featured["date"] <= "2016-12-31"].reset_index(drop=True)
    seeds = (42,) if smoke else SEEDS
    families = {"Random Forest": make_random_forest}
    if not smoke:
        families["Stacking"] = make_stacking_forecaster
    results: dict = {"stage": "6_macro_A-G", "smoke": smoke,
                     "sources": {
                         "kse100": "PSXpert kse100_index_history (verified vs SBP year-end levels 2016-2025, exact); own observation calendar; gap-spanning returns never labelled 1-session",
                         "policy_rate": "SBP official DMMD table + SBP circular/MPS for 2026 steps; effective dates",
                         "fundamentals": "PSXpert harmonized file; publication_date-gated; F1 verified-only, F2 incl. estimated (exploratory, champion-ineligible)"},
                     "notes": ["Selection on validation only; test is diagnosis; F1 and F2 are both exploratory and never eligible for champion selection (F1: only 58 verified records; F2: estimated dates not guaranteed point-in-time safe).",
                               "Matched arms share one split; each arm keeps its complete rows inside the same boundaries; F-vs-C is also reported on an identical-row common subset."]}
    _run_period(featured, ARMS_FULL, families, seeds, smoke, results, "full")
    matched = featured[featured["date"] <= MATCHED_END].reset_index(drop=True)
    # F1 coverage report: verified records per symbol/year + the share
    # of rows per split that actually carry a verified fundamental.
    ver = harm[harm["timestamp_confidence"] == "VERIFIED_ANNOUNCEMENT"]
    msplits = ChronologicalSplitter(SETTINGS.split).split(matched)
    results["f1_coverage"] = {
        "verified_records_by_symbol": {
            s: int(n) for s, n in ver[ver["symbol"].isin(
                sorted(matched["symbol"].unique()))]["symbol"]
            .value_counts().items()},
        "verified_records_by_year": {
            str(y): int(n) for y, n in pd.to_datetime(
                ver["publication_date"]).dt.year.value_counts()
            .sort_index().items()},
        "row_coverage_by_split": {
            part: float(msplits[part]["f1_eps_yield"].notna().mean())
            for part in ("train", "validation", "calibration", "test")},
        "verdict": "58 verified records over 12 symbols / 19 years is thin: F1 is exploratory, like F2; neither is champion-eligible."}
    print("[f1 coverage] row coverage by split:",
          results["f1_coverage"]["row_coverage_by_split"], flush=True)
    _run_period(matched, ARMS_MATCHED, families, seeds, smoke, results, "matched",
                common_subset_arms=("C_kse_rate", "C2_kse_rate_nogap", "D_loo_rate",
                                    "E_rate_only", "G_base", "F1_kse_rate_fundV",
                                    "F2_kse_rate_fundE"))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    res = run(args.smoke)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    out = (ROOT / "results" / "macro"
           / ("smoke_results.json" if args.smoke else "experiment_results.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print("saved:", out)


if __name__ == "__main__":
    main()
