# Viva Answer Sheet — "What AI mechanisms or approaches did you use?"

*Short spoken answers. Each one names the mechanism, where it lives in the code, and the measured result. Numbers are from the untouched test set (2023-03-21 → 2026-11-20, 11,244 forecasts) unless stated.*

---

**Q: What AI is in this project?**
Not one model — a benchmarked system. I implemented and compared 20 regression models and 12 direction classifiers across every major supervised family, plus an LSTM neural network I wrote in PyTorch, unsupervised regime detection, anomaly detection, explainable AI, probability calibration, and a financial NLP sentiment module. All of it is my own code — **no external AI API or API key is used anywhere**, because a paid black-box API would not be my work and could not be examined.

**Q: Which supervised learning families did you cover?**
Linear models (Linear, Ridge, Lasso, ElasticNet, Huber, SGD), kernel methods (SVR with RBF kernel), instance-based learning (KNN), single decision trees, bagging ensembles (Random Forest, ExtraTrees), boosting ensembles (AdaBoost, Gradient Boosting, HistGB, XGBoost, LightGBM, CatBoost), and neural networks (MLP). Two meta-ensembles on top: soft **Voting** and **Stacking**, where a Ridge meta-learner learns how much to trust each base model from out-of-fold predictions.

**Q: Did you use deep learning?**
Yes — an LSTM (long short-term memory) recurrent network, lookback 20 sessions, written by me in PyTorch with early stopping. Result: test skill −4.32% versus the naive baseline, direction 48.6%. It was **rejected with evidence**, which is the scientifically correct outcome — on daily PSX data the fashionable model loses to simpler ones. (After the benchmark, the LSTM and the other losing models were removed from the final codebase to keep it simple — only the best performers were kept. The full measurements are preserved in `reports/MODEL_ZOO_REPORT.md` and the `results/` files.)

**Q: Any unsupervised AI?**
Yes. **KMeans clustering** detects market regimes (calm / normal / volatile) from volatility features with no labels. The production model's error is 0.0153 in calm regimes versus 0.0203 in volatile ones — so the regime detector tells the reliability gate when to be careful.

**Q: Anomaly detection?**
**Isolation Forest** flags anomalous symbol-days — 472 of them (4.2%) in the test period. Those are days where a forecast deserves extra suspicion.

**Q: Explainable AI?**
**Permutation importance**: shuffle one feature at a time on validation data and measure how much the error rises. Yesterday's return matters most, then close-position-in-range and 5-day return. It proves the model uses sensible signals and that no single feature carries fake predictive power.

**Q: How are the probabilities made trustworthy?**
**Isotonic calibration**, fitted only on the dedicated 5% calibration split — it maps raw model scores to honest probabilities (Brier score 0.2515 → 0.2511). Prediction intervals come from rolling residual quantiles, conformal-style: my "90%" intervals actually covered 85.2% of outcomes.

**Q: What is the Evidence Gate — your novelty?**
A reliability layer that labels every forecast **SUPPORTED, CAUTIOUS or INSUFFICIENT_EVIDENCE** from evidence: recent skill versus baseline, regime, calibration and coverage. Today it labels all 12 forecasts CAUTIOUS, with the reason printed, because recent skill is not positive. The system is designed to *refuse to overclaim*.

**Q: Can your system reach high accuracy at all?**
Yes — selectively. When the Random Forest classifier's confidence is at least 0.65, its direction accuracy is **63.9%** — but that covers only 4.5% of days. Accuracy without coverage is a meaningless number; the gate exists to manage exactly this trade-off openly.

**Q: Did you use NLP / sentiment?**
Yes, two channels. (1) A **lexicon-based financial sentiment analyser** (Loughran–McDonald style word lists with negation handling) that I wrote and unit-tested — demo headlines score +0.80 for HBL, −0.60 for OGDC. It is not a training feature because no key-free archive of 2008–2026 PSX headlines exists, and fabricating data would be dishonest. (2) **Market-implied sentiment proxies** — overnight gap, volume shock, range shock — plus market-trend features (breadth, relative strength, beta). In a controlled ablation they raised LightGBM's test balanced direction accuracy from 52.9% to 54.3%, but did not improve validation MAE, so by my own pre-set selection rule they were not promoted to the production model.

**Q: How are features and models weighted — by hand?**
Never by hand. Models learn feature weights from training data; the stacking meta-learner learns ensemble weights; permutation importance measures each feature's true contribution afterwards. Hand-weighting would be me injecting my opinion into the evidence.

**Q: Why is your accuracy "only" 53% when GitHub projects claim 91–98%?**
Because those numbers measure different things, and I audited them (see `CLAIMS_AUDIT.md`). Predicting "tomorrow = today" — no model at all — already scores price R² = 0.9902 and MAPE = 1.67% on my test set, *better* than the claimed 98% / 4.94%, so price-proximity metrics certify nothing. For the published 85% direction study, I replicated its models and indicators: correctly lagged, it scores ≈50%; the 78–100% range appears only when same-day indicators predict the same day — leakage. My 53% is on 11,244 forecasts the model never saw, reported next to the 53% majority baseline. An honest 53% defends better than a leaked 91%.

**Q: Why chronological split? Why never shuffle?**
Shuffling a time series lets the model train on the future and "predict" the past — neighbouring days are near-duplicates, so scores inflate. My split is strictly chronological (60/15/5/20), and a unit test proves that changing future rows cannot change any past feature.

**Q: What is your scientific conclusion?**
Across 32+ model configurations, next-day PSX returns are close to unpredictable from price and volume alone — every honest model ties the naive baseline. The contribution is therefore not a crystal ball; it is a forecasting system that *knows and states how much it knows*: the Evidence-Gated Reliability layer.
