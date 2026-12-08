"""CLAIMS AUDIT — how do '91% / 98% / 85% accuracy' claims arise?

Part 1 (price-level illusion): on OUR untouched test set, compute the price
R² and MAPE of the naive forecast 'tomorrow = today'. If a no-model forecast
already scores R²≈0.98 and MAPE≈1%, then repo claims of '98% R²' or '95%
price proximity' contain no evidence of predictive skill.

Part 2 (replication of Raza & Akhtar 2024, Modern Finance 2(2):46-63):
KSE-100 index, Yahoo Finance (their source), 27-indicator style features,
next-day direction, SVM/RF/ANN — under FOUR protocols:
  P   proper: chronological 80/20, scaler fit on train only, features lagged 1 day
  L1  leakage: Min-Max scaler fit on FULL data before split
  L2  leakage: random shuffled 80/20 split
  L3  leakage: same-day indicators predict SAME-day direction (no lag)
Whichever variant reproduces ~85% identifies how such numbers are produced.
Usage: python scripts/run_claims_audit.py
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_percentage_error, r2_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from stockvision.config import SETTINGS
from stockvision.features.engineer import ChronologicalSplitter, FeatureEngineer

out = {}

# ---------------- Part 1: price-level illusion on our panel test ----------------
panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
featured = FeatureEngineer().build_panel(panel)
te = ChronologicalSplitter(SETTINGS.split).split(featured)["test"].dropna(subset=["target_return"])
actual_next = te["adj_close"] * np.exp(te["target_return"])
naive = te["adj_close"]  # predict tomorrow = today
out["part1_price_level_illusion"] = {
    "test_rows": int(len(te)),
    "naive_forecast_price_R2": round(float(r2_score(actual_next, naive)), 4),
    "naive_forecast_MAPE_%": round(100 * float(mean_absolute_percentage_error(actual_next, naive)), 3),
    "interpretation": "A forecast with ZERO model and ZERO skill already achieves this R2/MAPE. "
                      "Claims of '98% R2' (Polynomial Regression repo) or '95% price proximity / MAPE 4.94%' "
                      "(cement LSTM repo) are therefore consistent with no predictive skill at all.",
}
print("[Part1]", out["part1_price_level_illusion"])

# ---------------- Part 2: replication of the 85% claim ----------------
# NOTE: the paper used Yahoo's ^KSE (KSE-100). That ticker returned ZERO rows at
# audit time (Nov 2026, 'symbol may be delisted'). The protocol replication is
# therefore run on HBL — a real, liquid PSX blue-chip from the SAME source and
# the SAME 2010-2023 window. Protocol effects (leakage variants) are a property
# of the evaluation design, not of the specific series, so the audit conclusion
# transfers; the substitution is disclosed here and in the report.
_panel = pd.read_csv(SETTINGS.raw_dir / "psx_panel.csv", parse_dates=["date"])
idx = _panel[_panel["symbol"] == "HBL"].copy()
idx = idx[(idx["date"] >= "2010-01-01") & (idx["date"] <= "2023-10-01")].sort_values("date").reset_index(drop=True)
idx["close"] = idx["adj_close"]
print(f"[Part2] HBL rows 2010-2023 (KSE-100 substitute, disclosed): {len(idx)}")
out["part2_series_note"] = "Yahoo ^KSE returned 0 rows at audit time; replication uses HBL (same source, same window). Protocol effects are series-independent."
c, h, l, v = idx["close"], idx["high"], idx["low"], idx["volume"].replace(0, np.nan)
d = pd.DataFrame(index=idx.index)
ll14, hh14 = l.rolling(14).min(), h.rolling(14).max()
d["pctK"] = (c - ll14) / (hh14 - ll14) * 100
d["pctD"] = d["pctK"].rolling(3).mean()
d["ROC"] = (c - c.shift(10)) / c.shift(10) * 100
d["pctR"] = (hh14 - c) / (hh14 - ll14) * -100
d["Momentum"] = c - c.shift(4)
d["Disparity5"] = c / c.rolling(5).mean() * 100
d["Disparity10"] = c / c.rolling(10).mean() * 100
tp = (h + l + c) / 3
d["CCI"] = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True))
delta = c.diff(); gain = delta.clip(lower=0).rolling(14).mean(); loss = (-delta.clip(upper=0)).rolling(14).mean()
d["RSI"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
d["MACD"] = ema12 - ema26; d["Signal"] = d["MACD"].ewm(span=9).mean()
d["ATR"] = (h - l).rolling(14).mean()
d["OBV"] = (np.sign(c.diff()).fillna(0) * v.fillna(0)).cumsum()
mfv = tp * v.fillna(0); pos = mfv.where(tp > tp.shift(1), 0).rolling(14).sum(); neg = mfv.where(tp < tp.shift(1), 0).rolling(14).sum()
d["MFI"] = 100 - 100 / (1 + pos / neg.replace(0, np.nan))
ma20 = c.rolling(20).mean(); sd20 = c.rolling(20).std()
d["UpperBand"] = ma20 + 2 * sd20; d["LowerBand"] = ma20 - 2 * sd20
d["EMA10"] = c.ewm(span=10).mean(); d["WMA10"] = c.rolling(10).apply(lambda x: np.average(x, weights=range(1, 11)), raw=True)
pivot = (h.shift(1) + l.shift(1) + c.shift(1)) / 3
d["Pivot"] = pivot; d["S1"] = 2 * pivot - h.shift(1); d["R1"] = 2 * pivot - l.shift(1)
adl = (((c - l) - (h - c)) / (h - l).replace(0, np.nan) * v.fillna(0)).cumsum()
d["Chaikin"] = adl.ewm(span=3).mean() - adl.ewm(span=10).mean()
d["OSCP"] = (c.ewm(span=5).mean() - c.ewm(span=10).mean()) / c.ewm(span=5).mean()
d["ret1"] = np.log(c / c.shift(1))
d["direction_next"] = (c.shift(-1) > c).astype(int)   # next-day direction
d["direction_same"] = (c > c.shift(1)).astype(int)    # same-day direction
FEATS = [col for col in d.columns if col not in ("direction_next", "direction_same")]
data = d.dropna().reset_index(drop=True)
print(f"[Part2] usable rows after indicators: {len(data)}")

def run_variant(name, X, y, test_idx, scaler_fit_idx=None):
    """Chronological or given test indices; scaler fit on scaler_fit_idx (default: train only)."""
    tr_idx = np.array([i for i in range(len(X)) if i not in set(test_idx.tolist())])
    scaler = MinMaxScaler().fit(X.iloc[scaler_fit_idx if scaler_fit_idx is not None else tr_idx])
    Xs = pd.DataFrame(scaler.transform(X), columns=X.columns)
    res = {}
    models = {"SVM_RBF": SVC(C=1.0, gamma="scale"), "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
              "ANN_MLP": MLPClassifier(hidden_layer_sizes=(32,), max_iter=500, random_state=42)}
    for mn, m in models.items():
        m.fit(Xs.iloc[tr_idx], y.iloc[tr_idx]); pred = m.predict(Xs.iloc[test_idx])
        res[mn] = {"acc_%": round(100 * accuracy_score(y.iloc[test_idx], pred), 2),
                   "bal_acc_%": round(100 * balanced_accuracy_score(y.iloc[test_idx], pred), 2)}
    out.setdefault("part2_replication", {})[name] = res
    print(f"[Part2] {name}: {res}")

n = len(data); cut = int(n * 0.8)
lagged = data[FEATS].shift(1)
mask = lagged.notna().all(axis=1)
# P: proper — lagged features, chronological, scaler on train
Xp, yp = lagged[mask], data["direction_next"][mask]
run_variant("P_proper_chronological_lagged_scalerTrainOnly", Xp.reset_index(drop=True), yp.reset_index(drop=True),
            np.arange(int(len(Xp) * 0.8), len(Xp)))
# L1: scaler on full data (leakage), otherwise proper
run_variant("L1_scalerFitOnFullData", Xp.reset_index(drop=True), yp.reset_index(drop=True),
            np.arange(int(len(Xp) * 0.8), len(Xp)), scaler_fit_idx=np.arange(len(Xp)))
# L2: shuffled split (leakage)
rng = np.random.default_rng(42); perm = rng.permutation(len(Xp))
run_variant("L2_randomShuffledSplit", Xp.reset_index(drop=True), yp.reset_index(drop=True), np.sort(perm[int(len(Xp) * 0.8):]),
            scaler_fit_idx=np.arange(len(Xp)))
# L3: same-day (contemporaneous) — features of day t predict direction of day t
run_variant("L3_sameDay_noLag", data[FEATS].reset_index(drop=True), data["direction_same"].reset_index(drop=True),
            np.arange(cut, n))
out["part2_replication"]["paper_claim"] = {"ANN": 85, "SVM": 85, "RandomForest": 84, "LSTM": 78,
    "source": "Raza & Akhtar (2024), Modern Finance 2(2), 46-63 — KSE-100, 2010-2023, Yahoo Finance, 27 indicators, 80/20 split (chronological or shuffled not stated), Min-Max scaling (fit timing not stated)"}
Path(SETTINGS.results_dir / "claims_audit_results.json").write_text(json.dumps(out, indent=2, default=str))
print("[done] results/claims_audit_results.json")
