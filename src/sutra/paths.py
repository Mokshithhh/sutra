"""Canonical filesystem locations used across Sutra."""

from __future__ import annotations

import os
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_DIR: Path = ROOT / "configs"
REPORTS_DIR: Path = ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
DBT_DIR: Path = ROOT / "dbt"


def data_dir() -> Path:
    """Root data directory; overridable with SUTRA_DATA_DIR (used by tests and CI)."""
    return Path(os.environ.get("SUTRA_DATA_DIR", ROOT / "data"))


def raw_dir() -> Path:
    """Bronze landing zone for raw source files."""
    return data_dir() / "raw"


def external_dir() -> Path:
    """Optional third-party datasets (e.g. Olist)."""
    return ROOT / "data" / "external"


def artifacts_dir() -> Path:
    """Model artifacts, forecasts and intermediate outputs."""
    return data_dir() / "artifacts"


def warehouse_path() -> Path:
    """DuckDB warehouse file."""
    return data_dir() / "sutra.duckdb"


def ground_truth_path() -> Path:
    """Log of deliberately injected data-quality issues."""
    return data_dir() / "dq_ground_truth.json"
