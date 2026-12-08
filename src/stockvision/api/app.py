"""FastAPI backend — thin API layer over the saved experiment results.
Run:  uvicorn stockvision.api.app:app --app-dir src --port 8000
The frontend also works without this server by reading results/*.json directly.
"""
from __future__ import annotations
import csv
import io
import json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results" / "experiment_results.json"
HISTORY = ROOT / "data" / "processed" / "history.json"
PANEL = ROOT / "data" / "raw" / "kse100_panel.csv"
PANEL_FALLBACK = ROOT / "data" / "raw" / "psx_panel.csv"
RISK = ROOT / "results" / "risk" / "risk_report.json"
PORTFOLIO = ROOT / "results" / "portfolio" / "portfolio_report.json"

_PANEL_CACHE: dict[str, list[dict]] = {}


def _panel() -> dict[str, list[dict]]:
    """Raw OHLCV panel grouped by symbol (cached after first read)."""
    if not _PANEL_CACHE:
        src_panel = PANEL if PANEL.exists() else PANEL_FALLBACK
        if not src_panel.exists():
            raise HTTPException(503, "Raw panel not found.")
        with src_panel.open(newline="") as fh:
            for row in csv.DictReader(fh):
                _PANEL_CACHE.setdefault(row["symbol"], []).append({
                    "date": row["date"],
                    "open": float(row["open"]), "high": float(row["high"]),
                    "low": float(row["low"]), "close": float(row["close"]),
                    "adj_close": float(row["adj_close"]),
                    "volume": int(float(row["volume"]))})
        for rows in _PANEL_CACHE.values():
            rows.sort(key=lambda r: r["date"])
    return _PANEL_CACHE

app = FastAPI(title="StockVision AI", version="1.0.0",
              description="PSX forecasting with Evidence-Gated Reliability. Educational use only — not financial advice.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

_SYNC_LOCK = threading.Lock()
_LAST_SYNC_TS = 0.0


def _results() -> dict:
    if not RESULTS.exists():
        raise HTTPException(503, "No experiment results yet. Run scripts/run_pipeline.py first.")
    return json.loads(RESULTS.read_text())


@app.get("/health")
def health(): return {"status": "ok", "service": "StockVision AI", "results_available": RESULTS.exists()}

@app.get("/api/v1/symbols")
def symbols():
    r = _results()
    return [{"symbol": f["symbol"], "sector": f["sector"], "as_of": f["as_of"]} for f in r["forecasts"]]

@app.get("/api/v1/forecast")
def forecast(symbol: str):
    r = _results()
    for f in r["forecasts"]:
        if f["symbol"].upper() == symbol.upper():
            return {**f, "model": r["winner_model"], "disclaimer": "Estimate only — not financial advice."}
    raise HTTPException(404, f"Unsupported symbol '{symbol}'. See /api/v1/symbols")

@app.get("/api/v1/models")
def models():
    r = _results(); return {"winner": r["winner_model"], "validation_leaderboard": r["leaderboard_validation"]}

@app.get("/api/v1/forecast/all-models")
def forecast_all_models(symbol: str):
    dash = ROOT / "results" / "dashboard_models.json"
    if not dash.exists():
        raise HTTPException(503, "All-models data not built yet. Run scripts/build_dashboard_data.py first.")
    data = json.loads(dash.read_text())
    sym = symbol.upper()
    if sym not in data["symbols"]:
        raise HTTPException(404, f"Unsupported symbol '{symbol}'.")
    return {"symbol": sym, **data["symbols"][sym], "models_meta": data["models"],
            "winner_model": data["winner_model"], "method": data["method"],
            "disclaimer": "Estimate only — not financial advice."}

@app.get("/api/v1/performance")
def performance(symbol: str | None = None):
    r = _results()
    if symbol:
        for row in r["per_symbol_test"]:
            if row["symbol"].upper() == symbol.upper(): return row
        raise HTTPException(404, "Symbol not in test results")
    return {"test_metrics": r["test_metrics"], "per_symbol": r["per_symbol_test"],
            "gate_ablation": r["gate_ablation"], "walk_forward": r["walk_forward"]}

@app.get("/api/v1/history")
def history(symbol: str):
    if not HISTORY.exists(): raise HTTPException(503, "History not prepared yet")
    data = json.loads(HISTORY.read_text())
    if symbol.upper() not in data: raise HTTPException(404, "Symbol not found")
    return data[symbol.upper()]

@app.get("/api/v1/ohlc")
def ohlc(symbol: str, limit: int = 120):
    """Candlestick data (raw OHLCV) for the chart — Stage 7."""
    panel = _panel()
    sym = symbol.upper()
    if sym not in panel: raise HTTPException(404, f"Unsupported symbol '{symbol}'.")
    rows = panel[sym][-max(1, min(limit, 1000)):]
    return {"symbol": sym, "sessions": len(rows), "candles": rows}

@app.get("/api/v1/ohlc.csv")
def ohlc_csv(symbol: str):
    panel = _panel()
    sym = symbol.upper()
    if sym not in panel: raise HTTPException(404, f"Unsupported symbol '{symbol}'.")
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["date", "open", "high", "low", "close", "adj_close", "volume"])
    for r in panel[sym]:
        w.writerow([r["date"], r["open"], r["high"], r["low"], r["close"], r["adj_close"], r["volume"]])
    return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{sym}_ohlc.csv"'})

@app.get("/api/v1/forecasts.csv")
def forecasts_csv():
    r = _results()
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["symbol", "sector", "as_of", "model", "last_close_pkr", "predicted_price_pkr",
                "predicted_return", "direction", "prob_up", "status"])
    for f in r["forecasts"]:
        w.writerow([f["symbol"], f.get("sector", ""), f.get("as_of", ""), r["winner_model"],
                    f.get("last_close_pkr"), f.get("predicted_price_pkr"), f.get("predicted_return"),
                    f.get("direction"), f.get("prob_up"), f.get("status")])
    return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="stockvision_forecasts.csv"'})

@app.get("/api/v1/risk")
def risk():
    if not RISK.exists():
        raise HTTPException(503, "Risk report not built yet. Run scripts/build_risk_report.py first.")
    return json.loads(RISK.read_text())

@app.get("/api/v1/portfolio")
def portfolio():
    if not PORTFOLIO.exists():
        raise HTTPException(503, "Portfolio report not built yet. Run scripts/build_portfolio_report.py first.")
    return json.loads(PORTFOLIO.read_text())

@app.get("/api/v2/platform")
def v2_platform():
    p = ROOT / "results" / "v2_platform_data.json"
    if not p.exists():
        raise HTTPException(503, "V2 platform data not built yet. Run scripts/build_v2_platform.py first.")
    return json.loads(p.read_text())

@app.get("/api/v3/experiment")
def v3_experiment():
    p = ROOT / "results" / "v3_experiment_results.json"
    if not p.exists():
        raise HTTPException(503, "V3 experiment not built yet. Run scripts/run_v3_full_pipeline.py first.")
    return json.loads(p.read_text())

@app.get("/api/v2/ohlc")
def v2_ohlc(symbol: str, limit: int = 180):
    return ohlc(symbol=symbol, limit=limit)

@app.get("/api/v1/dual-horizon")
def dual_horizon():
    p = ROOT / "results" / "dual_horizon_dashboard.json"
    if not p.exists():
        raise HTTPException(503, "Dual-horizon data not built yet. Run scripts/build_dual_horizon_dashboard.py first.")
    return json.loads(p.read_text())

@app.get("/api/v1/learning")
def learning_summary():
    p = ROOT / "results" / "daily_learning_summary.json"
    if not p.exists():
        return {"total_graded_predictions": 0, "overall_hit_rate": None, "latest_market_date": None}
    return json.loads(p.read_text())

@app.post("/api/v1/sync-latest")
def sync_latest(force: bool = False):
    """Fetch any new PSX closes, run sequential grading/self-learning, and refresh dashboard JSON."""
    global _LAST_SYNC_TS
    now = time.time()
    if not force and (now - _LAST_SYNC_TS) < 300:
        p = ROOT / "results" / "daily_learning_summary.json"
        summary = json.loads(p.read_text()) if p.exists() else {}
        return {"status": "cached", "message": "Recently synced", **summary}
    with _SYNC_LOCK:
        if not force and (time.time() - _LAST_SYNC_TS) < 300:
            p = ROOT / "results" / "daily_learning_summary.json"
            summary = json.loads(p.read_text()) if p.exists() else {}
            return {"status": "cached", "message": "Recently synced", **summary}
        import sys
        scripts_dir = str(ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import daily_update_and_learn as dul
        import build_v2_platform as v2p
        dul.run_sequential_update(dry_run=False)
        v2p.main()
        _PANEL_CACHE.clear()
        _LAST_SYNC_TS = time.time()
        p = ROOT / "results" / "daily_learning_summary.json"
        summary = json.loads(p.read_text()) if p.exists() else {}
        return {"status": "synced", **summary}

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    p = ROOT / "frontend" / "favicon.svg"
    if p.exists():
        return FileResponse(p, media_type="image/svg+xml")
    raise HTTPException(404)


if (ROOT / "frontend").exists():
    app.mount("/app", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
