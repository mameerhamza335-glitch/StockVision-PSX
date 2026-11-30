# Claims Audit — How "85–98% Accuracy" Stock-Prediction Numbers Are Produced

**Question asked:** Public GitHub projects and one published study report 85–98% accuracy on PSX prediction. StockVision AI measures ≈53%. Who is right?

**Answer in one line:** Both sets of numbers are "real" outputs of code — but they measure different things, and when the popular claims are re-measured under a leakage-free, out-of-sample protocol, they collapse to ≈50%. We prove this below with two experiments run on this project's own data (`scripts/run_claims_audit.py`, results in `results/claims_audit_results.json`).

---

## The claims examined

| Source | Claim | What is actually being measured |
|---|---|---|
| GitHub `Yusra-Munawwar/Stock-Price-Prediction` | R² = 0.98, polynomial regression | Closeness of predicted **price level** to actual price level |
| GitHub `abdulalikhan/PSX-Stock-Prediction-Using-LSTM` | MAPE as low as 4.94% (cement) | Average % distance between predicted and actual **price** |
| GitHub `Tayyab-Ilahi12/PSX-Stock-Market-Prediction-and-Analysis` | "91% LSTM, 88% ARIMA" on KSE-100 | Price-proximity style score, not direction skill |
| Raza & Akhtar (2024), *Modern Finance* 2(2), 46–63, DOI 10.61351/mf.v2i2.167 | Next-day **direction**: ANN 85%, SVM 85%, RF 84%, LSTM 78% (KSE-100, 2010–2023, 27 technical indicators) | A genuine direction claim — audited by replication in Experiment 2 |
| Commercial "PSX Invest" | Daily calls on 450+ stocks with "calibrated confidence" | Marketing claim; no published out-of-sample track record to audit |

## Experiment 1 — The price-level illusion

Forecast rule: **"tomorrow's price = today's price."** No model, no features, no training. Evaluated on StockVision's untouched test set (11,244 forecasts, 2023–2026):

| Metric | Naive forecast (zero skill) | The GitHub claims |
|---|---|---|
| Price-level R² | **0.9902** | 0.98 |
| Price MAPE | **1.674%** | 4.94% |

The zero-skill forecast **beats** the advertised numbers. This is not a trick: stock prices are highly autocorrelated at the level, so *any* method that outputs something near today's price — including a broken one — scores R² ≈ 0.99 and MAPE ≈ 1–2%. **Price-level R² and MAPE contain essentially no information about predictive skill.** The only honest price-forecast question is: *do you beat "tomorrow = today"?* That is the skill score this project reports (winner: −0.07%, a tie).

## Experiment 2 — Replicating the 85% direction claim under four protocols

The *Modern Finance* paper is the strongest claim because it predicts direction, not price level. Its stated protocol leaves three decisive details unspecified: whether the 80/20 split was chronological or shuffled, whether Min-Max scaling was fitted before or after the split, and exactly how the one-day shift was applied. We therefore replicated its design — same indicator family (stochastic %K/%D, ROC, %R, momentum, disparity, CCI, RSI, MACD, ATR, OBV, MFI, Bollinger bands, pivot points, Chaikin, OSCP…), same model families (SVM-RBF, Random Forest, ANN), same 2010–2023 window, same data vendor — under four protocols. (Substitution disclosed: Yahoo's `^KSE` ticker returned zero rows at audit time, so the replication uses HBL, a liquid PSX blue-chip from the same source and window. Protocol effects are a property of the evaluation design, not of the series.)

| Protocol | SVM | Random Forest | ANN |
|---|---|---|---|
| **P — Proper:** chronological split, features lagged 1 day, scaler fitted on train only | 42.4% (bal 48.6) | 44.8% (bal 50.7) | 42.9% (bal 50.0) |
| L1 — Scaler fitted on **full data** before split | 47.8% | 44.8% | 42.9% |
| L2 — **Random shuffled** split | 52.6% | 52.1% | 52.2% |
| **L3 — Same-day:** day-t indicators predict day-t direction (no lag) | **78.5%** (bal 81.1) | **100.0%** | **81.6%** (bal 78.7) |
| *Paper's reported numbers* | *85%* | *84%* | *85%* |

**Findings:**

1. Under the correct protocol (P), the paper's own approach scores **43–52%** — chance level, consistent with StockVision's 32-model zoo and with the replicated international literature (≈52–58% is the realistic band for daily index direction).
2. Scaling leakage (L1) and shuffled splits (L2) inflate results only modestly here.
3. **Contemporaneous features (L3) reproduce the claimed range almost exactly (78–100%).** This happens mechanically: indicators such as Momentum (Close_t − Close_{t−4}), %K and Disparity are computed *from* day t's close, so "predicting" day t's direction from them is reading the answer off the question paper — Random Forest reaches a literally perfect 100%.
4. We do **not** claim to know the paper's code. The defensible statement is narrower and stronger: *the published numbers are consistent with the contemporaneous protocol and inconsistent with the correctly lagged one; under correct lagging, the same models, features and window yield ≈50%.* A result that only exists under one reading of an underspecified protocol is not a result a forecaster can trade on — or a student should copy.
5. Two further audit notes on the paper: its "Day of Week / Week of Month anomaly" features are defined as close ÷ mean close grouped over the **whole dataset** (test-period information inside the features by construction), and it reports no majority-class baseline and no balanced accuracy — the two numbers that would immediately reveal a chance-level classifier.

## The five questions that dissolve any accuracy claim

Ask these of any stock-prediction number, including ours:

1. **Accuracy of what?** Price level (meaningless — see Experiment 1) or direction/returns (meaningful)?
2. **Compared to which baseline?** Persistence for prices; majority class for direction. No baseline, no claim.
3. **Was the test set truly future and truly unseen?** Chronological split, no shuffling, no tuning on test.
4. **Could any feature know the future?** Scalers/indicators fitted on full data, same-day features, revised data.
5. **At what coverage?** Selective accuracy (e.g. our 63.9% at 4.5% coverage) must always travel with its coverage.

## What to say if the supervisor asks "Repo X got 91%, why is yours 53%?"

> "Sir, we audited that class of claim directly. A forecast that simply repeats today's price scores R² = 0.99 and MAPE = 1.7% on our unseen test data — higher than the repositories' 98% and 4.94% — so those metrics certify no skill. For the published 85% direction study, we replicated its models and indicators: with correct one-day lagging it scores about 50%, and the 78–100% range appears only when same-day indicators are allowed to 'predict' the same day's direction, which is leakage. Our 53% is measured on 11,244 forecasts the model never saw, against a 53% majority baseline, and where we do claim higher accuracy — 63.9% — we state its 4.5% coverage alongside. That is why our project's contribution is the Evidence Gate: it labels every forecast SUPPORTED, CAUTIOUS or INSUFFICIENT_EVIDENCE so the system can never present a leakage-grade number as knowledge."

## Limitations of this audit

- Experiment 2 uses HBL rather than the KSE-100 index itself (ticker unavailable at audit time); indicator implementations follow the paper's published formulas but minor parameter differences are possible. Neither caveat affects the qualitative gap between protocols (50% vs 78–100%).
- The audit evaluates *protocols*, not intentions. Honest researchers can publish inflated numbers through a single misplaced `shift()`; that is precisely why this project treats evaluation design as a first-class contribution.
