# StockVision AI — PC par run karne ki guide (ZIP v2)

Ye ZIP **poora project code** hai. Training, validation, calibration,
testing aur model selection — sab kuch tumhare PC par hoga. Har script
apne results khud banata hai; kisi bani-hui report ki zaroorat nahi.

## 1. Setup (ek dafa)

```bat
cd StockVision_AI_FYP_v2
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 2. NewsAPI key (sirf live news logging ke liye)

`.env.example` ko copy karke `.env` banao aur apni NewsAPI key paste
kar do (quotes ki zaroorat nahi):

```
NEWSAPI_KEY=apni_key_yahan
```

## 3. Run order

Har command project folder se chalegi. Andazan auqaat ek achi
machine (16 GB RAM) par hain — VM par nahi, PC par.

| # | Command | Kya banta hai | Andazan waqt |
|---|---------|---------------|--------------|
| 1 | `python scripts/run_pipeline.py` | Headline run (Cycle 3 wala protocol): results/experiment_results.json | 1–2 ghante |
| 2 | `python scripts/run_option_b.py` | Option B (tumhara design) — results/option_b/ | 1–3 ghante |
| 3 | `python scripts/run_target_experiments.py` | Stage 1: target A/B/C/D muqabla | ~1 ghanta |
| 4 | `python scripts/run_horizon_experiments.py` | Stage 2: 1/5/10/20-day horizons | ~1 ghanta |
| 5 | `python scripts/run_direction_experiments.py` | Stage 3: direction track, three-class, conformal intervals, gate backtest | ~30 min |
| 6 | `python scripts/run_new_models.py` | Stage 4: ARIMA, CatBoost, GRU, LSTM, HMM regimes + naye baselines | 1–2 ghante |
| 7 | `python scripts/run_sentiment_experiments.py` | Stage 5: news sentiment ablation (lexicon + FinBERT scored files data mein mojood hain) | ~1 ghanta |
| 8 | `python scripts/run_event_experiments.py` | Stage 5: announcement events ablation (2021–2026) | ~30 min |
| 9 | `python scripts/run_macro_experiments.py` | Stage 6: KSE-100 / LOO proxy / policy rate / fundamentals arms A–G | 1–2 ghante |
| 10 | `python scripts/build_risk_report.py` | Stage 7: risk report — results/risk/ | < 1 min |
| 11 | `python scripts/build_portfolio_report.py` | Stage 7: portfolio report — results/portfolio/ | < 1 min |
| 12 | `python scripts/build_dashboard_data.py` | Stage 7: all-models dashboard data — results/dashboard_models.json | 1–3 ghante |
| 13 | `python scripts/log_daily_news.py` | Live news log (roz, optional) — data/news/live_log.csv | < 1 min |
| 14 | Stage 8 — neeche dekho | Final holdout evaluation (sab se aakhir mein, freeze ke baad) | ~30 min |

Note: `scripts/run_option_b_blocks.py` purana superseded script hai —
use **mat chalana**. Option B ke liye sirf `run_option_b.py` hai.

## 4. Dashboard dekhna

```
.venv\Scripts\activate
uvicorn stockvision.api.app:app --app-dir src --port 8000
```

Browser mein: http://127.0.0.1:8000/app/

## 5. Wapas kya bhejna hai

Saare runs ke baad ye chhoti JSON files bhej dena — inhi se EXPANSION
report aur viva notes banenge:

- results/experiment_results.json
- results/option_b/experiment_results.json
- results/targets/experiment_results.json
- results/horizons/experiment_results.json
- results/direction/experiment_results.json
- results/new_models/experiment_results.json
- results/sentiment/experiment_results.json
- results/events/experiment_results.json
- results/macro/experiment_results.json
- results/dashboard_models.json

## 6. Stage 8 — Final holdout (sab se aakhir mein — abhi nahi)

2026-11-20 ke baad ki sessions abhi data mein **nahi** hain — yahi
asli fresh holdout hai. Is ka code ZIP mein mojood hai:
`scripts/run_final_evaluation.py` + `FROZEN_CHAMPION_TEMPLATE.json`.

Tartib (script khud is ki pabandi karwata hai):

1. Upar wale saare runs mukammal karo aur results review ke liye bhejo.
2. Validation results ki bunyad par champion tay hoga —
   `FROZEN_CHAMPION_TEMPLATE.json` ko copy karke `FROZEN_CHAMPION.json`
   banaya jayega (family, features, shrinkage, threshold, cutoff).
3. Us ke BAAD: `python scripts/run_final_evaluation.py`
   — script pehle freeze file check karta hai (na ho to ruk jata hai,
   kuch download nahi hota), phir nayi data alag folder
   `data/final_holdout/` mein download karke holdout par **ek hi dafa**
   evaluation karta hai: results/final/holdout_evaluation.json

Is tartib ko mat torna — freeze se pehle data dekh liya to holdout
kharab ho jayega.
