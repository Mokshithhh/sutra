"""Phase 2: dbt medallion pipeline on the sample profile."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import duckdb
import pytest

from sutra.dq.run import run as run_dq
from sutra.pipeline.run import run_pipeline


@pytest.fixture(scope="module")
def warehouse(sample_dir: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    """Build the sample warehouse once for this module."""
    old = {k: os.environ.get(k) for k in ("SUTRA_DATA_DIR", "DBT_TARGET_PATH")}
    os.environ["SUTRA_DATA_DIR"] = str(sample_dir)
    os.environ["DBT_TARGET_PATH"] = str(sample_dir / "dbt_target")
    try:
        run_dq(
            raw_dir=sample_dir / "raw", out_dir=sample_dir / "reports"
        )  # agent gates the pipeline
        assert run_pipeline(docs=False), "dbt build failed"
        # dbt-duckdb keeps an in-process read-write handle, so match its configuration.
        con = duckdb.connect(str(sample_dir / "sutra.duckdb"))
        yield con
        con.close()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _scalar(con: duckdb.DuckDBPyConnection, sql: str) -> float:
    return con.execute(sql).fetchone()[0]


def test_quarantine_matches_ground_truth(
    warehouse: duckdb.DuckDBPyConnection, sample_dir: Path
) -> None:
    gt = json.loads((sample_dir / "dq_ground_truth.json").read_text())["tables"]["orders"]["issues"]
    mapping = {
        "DUPLICATE": "duplicate_order",
        "NEGATIVE_QUANTITY": "negative_quantity",
        "UNKNOWN_SKU": "unknown_sku",
        "NULL_STORE_ID": "null_store_id",
        "FUTURE_DATE": "future_date",
    }
    for code, issue in mapping.items():
        keys = {
            r[0]
            for r in warehouse.execute(
                "select record_key from silver.silver_quarantine where source_table='orders' and reason_code=?",
                [code],
            ).fetchall()
        }
        assert keys == set(gt[issue]["keys"]), code


def test_safe_fixes_applied(warehouse: duckdb.DuckDBPyConnection, sample_dir: Path) -> None:
    gt = json.loads((sample_dir / "dq_ground_truth.json").read_text())["tables"]["orders"]["issues"]
    converted = {
        r[0]
        for r in warehouse.execute(
            "select order_line_id from silver.silver_orders where was_unit_converted"
        ).fetchall()
    }
    assert converted == set(gt["unit_mismatch"]["keys"])
    late = {
        r[0]
        for r in warehouse.execute(
            "select order_line_id from silver.silver_orders where is_late_arriving"
        ).fetchall()
    }
    assert late == set(gt["late_arriving"]["keys"])
    assert (
        _scalar(
            warehouse, "select max(quantity) from silver.silver_orders where was_unit_converted"
        )
        < 500
    )


def test_silver_orders_clean(warehouse: duckdb.DuckDBPyConnection) -> None:
    assert _scalar(warehouse, "select count(*) from silver.silver_orders where quantity <= 0") == 0
    assert (
        _scalar(
            warehouse, "select count(*) - count(distinct order_line_id) from silver.silver_orders"
        )
        == 0
    )


def test_daily_demand_zero_filled(warehouse: duckdb.DuckDBPyConnection) -> None:
    rows = _scalar(warehouse, "select count(*) from gold.fct_daily_demand")
    pairs = _scalar(
        warehouse, "select count(distinct store_id || sku_id) from gold.fct_daily_demand"
    )
    days = _scalar(warehouse, "select count(distinct date_day) from gold.fct_daily_demand")
    assert rows == pairs * days
    assert _scalar(warehouse, "select count(*) from gold.fct_daily_demand where units_sold = 0") > 0


def test_marts_sane(warehouse: duckdb.DuckDBPyConnection) -> None:
    fill = _scalar(
        warehouse,
        "select sum(units_sold)/sum(units_sold+est_lost_units) from gold.mart_service_level",
    )
    assert 0.7 < fill <= 1.0
    worst = warehouse.execute(
        "select supplier_name from gold.mart_supplier_performance group by 1 order by avg(otif_rate) limit 1"
    ).fetchone()[0]
    assert worst == "Deccan Dairy & Sweets Co."  # the deliberately unreliable supplier
    assert (
        _scalar(warehouse, "select count(*) from gold.dim_city_calendar where is_festival_window")
        > 0
    )
