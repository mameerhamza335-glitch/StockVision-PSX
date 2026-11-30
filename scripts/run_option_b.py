"""Option B (CORRECTED design) — SINGLE-GO runner.

Runs the complete Option B retrain from start to finish in ONE process:
no budget cutoff, no pause/resume, no relaunching. Made for a machine
with plenty of RAM and CPU (e.g. the user's own PC), where the chunked
runner's crash insurance is unnecessary.

This script contains NO separate training logic of its own. It calls the
exact same step functions, in the exact same order (plan / run_chunk),
as scripts/run_option_b_chunked.py — the runner whose fidelity was
verified by smoke test (raw split counts exact; chunked-vs-monolithic
parity: persistence validation MAE identical to 12 decimals, RF seed-42
prediction arrays max diff < 1e-15; manual Stacking parity < 1e-9).
Same splits, same models, same selection rules:

  Train       = 2008-2019 complete + Jan-Jun of 2020-2025 + Jan-May 2026
  Validation  = Jul-Dec of 2020, 2021, 2022, 2023
  Calibration = Jul-Dec 2024
  Test        = Jul-Dec 2025 + Jun-Nov 2026

Families Persistence / RF / XGBoost / LightGBM / Stacking, seed
ensembles x3 (seeds 42/123/456), winner selected on VALIDATION only,
shrinkage {0.25, 0.5, 0.75} re-checked on validation wrapping the
ORIGINAL winner, calibration split for intervals, Evidence Gate, test
evaluated once at the end.

HONEST DESIGN NOTE: test rows are UNSEEN (never in training), but the
evaluation is NOT strictly chronological — some test months (Jul-Dec
2025) precede some training months (Jan-May 2026), by the user's
explicit design. This is unseen-data evaluation, never chronological
forecasting. Jan-May 2026 are in training per the user's explicit
design; only Jun-Nov 2026 are held out from 2026.

A single-go run starts FRESH: any previous partial Option B checkpoints
under results/option_b/chunks/ are deleted first. (If a run here is
ever interrupted anyway, scripts/run_option_b_chunked.py can resume
from the checkpoints this script leaves after each step.)

Outputs (headline Cycle 3/4 results are never overwritten):
  results/option_b/experiment_results.json
  results/option_b/predictions.csv
  results/option_b/experiment_manifest.json
  models_saved/option_b/winner_model.joblib

Usage (from project root, inside .venv):
    python scripts/run_option_b.py
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_option_b_chunked as ob


def main() -> None:
    # Fresh single run: drop any partial checkpoints from earlier
    # interrupted attempts so the run below is one clean pass.
    if ob.CH.exists():
        shutil.rmtree(ob.CH)
    ob.CH.mkdir(parents=True, exist_ok=True)
    state = ob.load_state()  # no state file exists now -> fresh state

    print("Option B single-go run: starting from scratch "
          f"({len(ob.plan(state))} steps planned)", flush=True)
    t_start = time.time()
    while True:
        # Re-plan after every step, exactly like the chunked runner:
        # the shrinkage step can add the Cycle 2c tuning steps, and
        # order matters (tuning BEFORE winner_val_frame / dev refits).
        ids = ob.plan(state)
        pending = [c for c in ids if c not in set(state["done"])]
        if not pending:
            break
        cid = pending[0]
        t0 = time.time()
        print(f"[step] {cid} ...", flush=True)
        ob.run_chunk(state, cid)
        state["durations"][cid] = round(time.time() - t0, 1)
        state["done"].append(cid)
        ob.save_state(state)
        print(f"[done] {cid} in {state['durations'][cid]}s "
              f"({len(state['done'])}/{len(ob.plan(state))})", flush=True)

    total = round(time.time() - t_start, 1)
    if state.get("complete"):
        print(f"STATUS: COMPLETE in {total}s")
        print("Results:  results/option_b/experiment_results.json")
        print("          results/option_b/predictions.csv")
        print("Winner:   models_saved/option_b/winner_model.joblib")
    else:
        print("STATUS: step loop ended without the completion flag — "
              "see the step output above for where it stopped.")


if __name__ == "__main__":
    main()
