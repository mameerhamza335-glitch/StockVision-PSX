# Option B retrain — run it on your PC (single go)

One command runs the whole Option B training from start to finish.
No pause/resume, no chunking to babysit — it just runs.

## 1. What you need
- Python **3.12** (3.11+ should also work) — check with `python --version`
- This project folder, unzipped anywhere

## 2. Setup (one time only)
Open a terminal / Command Prompt **inside the project folder**
(the folder that contains `requirements.txt`), then:

**Windows:**
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / Mac:**
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 3. Run (single go)
With the venv active:
```
python scripts/run_option_b.py
```
- It starts fresh, prints one line per step (`[step] ...` / `[done] ...`),
  32 steps in total (a few extra if the tuning guard triggers).
- Just leave it running until it prints **STATUS: COMPLETE**.
- On a strong PC expect roughly 1–3 hours (estimate — the tree models
  use all your CPU cores, so a good CPU finishes much sooner).

## 4. When it finishes
These files are created:
- `results/option_b/experiment_results.json`  ← the main result file
- `results/option_b/predictions.csv`
- `models_saved/option_b/winner_model.joblib`

**Send `results/option_b/experiment_results.json` back to Muse**
(or zip the whole `results/option_b` folder) — the comparison report
will be written from it.

## 5. If the PC is interrupted anyway (power cut, restart…)
Nothing is lost. Run this instead — it resumes from the last
finished step instead of starting over:
```
python scripts/run_option_b_chunked.py
```
(The single-go script leaves a checkpoint after every step, exactly
so this fallback exists. On your PC you should never need it.)

## Notes
- Same design, same code path as the verified chunked runner —
  `run_option_b.py` only drives the same steps in one process.
- Winner is selected on **validation only**; the test set is opened
  once, at the very end. Test rows are unseen, but by design this is
  unseen-data evaluation, not strictly chronological forecasting
  (Jan–May 2026 are in training; only Jun–Nov 2026 are held out).
