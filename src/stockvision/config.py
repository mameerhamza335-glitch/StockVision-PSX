"""Central configuration for StockVision AI. Single source of truth."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

@dataclass(frozen=True)
class Settings:
    seed: int = 42
    # 12 liquid, multi-sector PSX symbols (verified at download time; failures are audited, not hidden)
    # Final universe after coverage audit (2026-11-23): ENGRO/MEH have no Yahoo .KA series;
    # replaced by MARI (E&P) and SEARL (Pharma) — documented in reports/FINAL_REPORT.md
    symbols: tuple[str, ...] = ("HBL","MCB","UBL","OGDC","PPL","MARI","PSO","FFC","EFERT","LUCK","SYS","SEARL")
    sectors: dict = field(default_factory=lambda: {
        "HBL":"Banking","MCB":"Banking","UBL":"Banking","OGDC":"Oil & Gas Exploration",
        "PPL":"Oil & Gas Exploration","MARI":"Oil & Gas Exploration","PSO":"Oil Marketing",
        "FFC":"Fertilizer","EFERT":"Fertilizer","LUCK":"Cement","SEARL":"Pharmaceutical","SYS":"Technology"})
    history_period: str = "max"          # longest available; audit decides usable range
    min_rows_per_symbol: int = 750       # ~3 trading years minimum (blueprint §5.2)
    split: tuple[float,float,float,float] = (0.60, 0.15, 0.05, 0.20)  # train/val/cal/test
    interval_level: float = 0.90
    calibration_window: int = 150        # rolling residuals for interval (blueprint §9)
    raw_dir: Path = ROOT / "data" / "raw"
    processed_dir: Path = ROOT / "data" / "processed"
    results_dir: Path = ROOT / "results"
    models_dir: Path = ROOT / "models_saved"
    reports_dir: Path = ROOT / "reports"

SETTINGS = Settings()
