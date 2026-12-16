"""Read-only SQL guardrail for the agent.

Layers of defence:
1. Parse with sqlglot (DuckDB dialect); exactly one statement; must be a SELECT (CTEs/UNIONs allowed).
2. No DDL/DML/commands anywhere in the tree; no file/network table functions.
3. Every table must be schema-qualified ``gold.<allow-listed table>`` (CTE names excepted).
4. A LIMIT is enforced.
5. Execution uses a DuckDB connection opened read-only with external access disabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp

from sutra import paths

ALLOWED_SCHEMA = "gold"
ALLOWED_TABLES = {
    "dim_store",
    "dim_sku",
    "dim_supplier",
    "dim_date",
    "dim_city_calendar",
    "fct_daily_demand",
    "fct_inventory_position",
    "fct_shipments",
    "mart_supplier_performance",
    "mart_service_level",
    "v_forecast",
    "v_risk_alerts",
}
FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = tuple(
    t
    for t in (
        getattr(exp, n, None)
        for n in (
            "Insert",
            "Update",
            "Delete",
            "Merge",
            "Create",
            "Drop",
            "Alter",
            "Command",
            "Copy",
            "Pragma",
            "Attach",
            "Detach",
            "Set",
            "Use",
            "Transaction",
            "Commit",
            "Rollback",
            "TruncateTable",
            "Grant",
            "Install",
            "LoadData",
            "Into",
        )
    )
    if t is not None
)
FORBIDDEN_FUNCS = {
    "read_csv",
    "read_csv_auto",
    "read_parquet",
    "read_json",
    "read_json_auto",
    "read_text",
    "read_blob",
    "glob",
    "sniff_csv",
    "query",
    "query_table",
    "getenv",
    "current_setting",
    "parquet_scan",
    "csv_scan",
    "duckdb_secrets",
    "duckdb_settings",
    "pragma_database_list",
    "read_ndjson",
    "iceberg_scan",
    "delta_scan",
}
DEFAULT_LIMIT = 1000


class UnsafeSQLError(ValueError):
    """The SQL was rejected by the guardrail."""


@dataclass
class GuardResult:
    """Validated SQL ready to run."""

    sql: str
    tables: list[str]


def validate(sql: str, limit: int = DEFAULT_LIMIT) -> GuardResult:
    """Validate and normalise a query. Raises UnsafeSQLError if it is not a safe read-only gold query."""
    if not sql or not sql.strip():
        raise UnsafeSQLError("Empty query.")
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQLError(f"Could not parse SQL: {e}") from e
    if len(statements) != 1:
        raise UnsafeSQLError("Exactly one statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise UnsafeSQLError(f"Only SELECT queries are allowed (got {type(tree).__name__}).")
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeSQLError(f"Forbidden operation: {type(node).__name__}.")
        if isinstance(node, exp.Func):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name in FORBIDDEN_FUNCS:
                raise UnsafeSQLError(f"Function not allowed: {name}.")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    tables = []
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if not isinstance(t.this, exp.Identifier):
            raise UnsafeSQLError("Table functions are not allowed.")
        schema = (t.db or "").lower()
        if not schema and name in ctes:
            continue
        if t.catalog:
            raise UnsafeSQLError("Catalog-qualified tables are not allowed.")
        if schema != ALLOWED_SCHEMA or name not in ALLOWED_TABLES:
            raise UnsafeSQLError(
                f"Table not allowed: {t.sql()} (only {ALLOWED_SCHEMA}.<allow-listed tables>)."
            )
        tables.append(f"{schema}.{name}")
    if not tables:
        raise UnsafeSQLError("Query must read from at least one gold table.")
    if tree.args.get("limit") is None:
        tree = tree.limit(limit)
    return GuardResult(sql=tree.sql(dialect="duckdb", pretty=True), tables=sorted(set(tables)))


def run_sql(
    sql: str, db_path: Path | None = None, limit: int = DEFAULT_LIMIT
) -> tuple[pd.DataFrame, GuardResult]:
    """Validate then execute on a read-only connection with external access disabled."""
    g = validate(sql, limit)
    con = duckdb.connect(
        str(db_path or paths.warehouse_path()),
        read_only=True,
        config={"enable_external_access": False},
    )
    try:
        df = con.execute(g.sql).df()
    finally:
        con.close()
    return df, g


GOLD_VIEWS_SQL = [
    """create or replace view gold.v_forecast as
       select as_of_date, date_day, horizon_day, store_id, city, sku_id, category,
              yhat_B as forecast_units, yhat_A as forecast_units_no_india_signals, baseline as seasonal_naive_units,
              festival_name, is_festival_window
       from ml.forecasts""",
    """create or replace view gold.v_risk_alerts as
       select alert_id, as_of_date, alert_type, severity, location_id, store_id, store_name, city, sku_id, sku_name,
              category, probability, days_to_event, value_at_risk_inr, forecast_units, available_units,
              expected_lost_units, expected_waste_units, supplier_id, promised_date
       from ops.risk_alerts""",
]


def create_gold_views(db_path: Path | None = None) -> None:
    """Expose forecasts and risk alerts inside the gold allow-list as read-only views."""
    con = duckdb.connect(str(db_path or paths.warehouse_path()))
    try:
        for s in GOLD_VIEWS_SQL:
            con.execute(s)
    finally:
        con.close()


SCHEMA_DOC = """
gold.dim_store(store_id, store_name, city, region, warehouse_id, capacity_units)
gold.dim_sku(sku_id, sku_name, category, uom, shelf_life_days, is_perishable, unit_price_inr, unit_cost_inr, supplier_id, supplier_name, festival_tag)
gold.dim_city_calendar(date_day, city, festival_name, festival_intensity, is_festival_window, days_to_next_festival, temp_max_c, rainfall_mm, is_heatwave, is_heavy_rain)
gold.fct_daily_demand(date_day, store_id, city, sku_id, category, units_sold, revenue_inr, on_hand_eod, expired_units, wastage_value_inr, is_stockout)
gold.fct_inventory_position(snapshot_date, location_id, location_type, sku_id, category, on_hand_qty, in_transit_qty, expiring_1d_qty, expiring_3d_qty, avg_daily_sales_7d, days_of_cover)
gold.fct_shipments(shipment_id, po_id, supplier_id, warehouse_id, sku_id, promised_date, actual_arrival_date, delay_days, is_on_time, is_in_full, is_otif)
gold.mart_supplier_performance(supplier_id, supplier_name, year_month, shipments, otif_rate, on_time_rate, in_full_rate, avg_delay_days)
gold.mart_service_level(date_day, store_id, city, active_skus, stockout_skus, stockout_rate, units_sold, est_lost_units, fill_rate, revenue_inr, wastage_units, wastage_value_inr)
gold.v_forecast(as_of_date, date_day, horizon_day, store_id, city, sku_id, category, forecast_units, festival_name)
gold.v_risk_alerts(alert_id, as_of_date, alert_type, severity, store_id, store_name, city, sku_id, sku_name, category, probability, days_to_event, value_at_risk_inr, forecast_units, available_units, expected_lost_units)
""".strip()
