"""Deterministic tools the agent calls. The LLM never computes numbers; these do."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Any

import duckdb
import pandas as pd

from sutra import paths
from sutra.config import load_config

log = logging.getLogger(__name__)


def _ro() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(paths.warehouse_path()), read_only=True)


def _clean(d: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        if isinstance(v, float) and pd.isna(v) or v is pd.NaT:
            v = None
        elif isinstance(v, pd.Timestamp):
            v = str(v.date())
        elif hasattr(v, "item"):
            v = v.item()
        out[k] = v
    return out


def load_alerts(
    as_of: str | None = None, alert_ids: list[str] | None = None, top_n: int | None = None
) -> list[dict[str, Any]]:
    """Alerts from the risk register (``ops.risk_alerts``), highest priority first."""
    con = _ro()
    try:
        df = con.execute("select * from ops.risk_alerts").df()
    finally:
        con.close()
    if as_of:
        df = df[pd.to_datetime(df["as_of_date"]) == pd.Timestamp(as_of)]
    if alert_ids:
        df = df[df["alert_id"].isin(alert_ids)]
    if "priority_score" in df:
        df = df.sort_values("priority_score", ascending=False)
    if top_n:
        df = df.head(top_n)
    return [_clean(r) for r in df.to_dict("records")]


@lru_cache(maxsize=4)
def _snapshot(as_of: str) -> Any:
    from sutra.risk.snapshot import load_snapshot

    return load_snapshot(as_of)


def diagnose(alert: dict[str, Any]) -> dict[str, Any]:
    """Root-cause evidence: forecast drivers (SHAP), recent sales and supplier reliability."""
    as_of = pd.Timestamp(alert["as_of_date"])
    out: dict[str, Any] = {"drivers": [], "evidence": {}}
    con = _ro()
    try:
        if alert.get("store_id"):
            r = con.execute(
                "select sum(units_sold), sum(is_stockout::int), sum(expired_units) from gold.fct_daily_demand "
                "where store_id = ? and sku_id = ? and date_day > ?::date - 7 and date_day <= ?::date",
                [alert["store_id"], alert["sku_id"], as_of.date(), as_of.date()],
            ).fetchone()
            out["evidence"].update(
                {
                    "sales_last_7d": r[0],
                    "stockout_days_last_7d": r[1],
                    "expired_units_last_7d": r[2],
                }
            )
            out["evidence"]["forecast_next_3d"] = alert.get("forecast_units")
            try:
                from sutra.forecasting.explain import explain_forecast

                ex = explain_forecast(
                    alert["store_id"], alert["sku_id"], str((as_of + pd.Timedelta(days=1)).date())
                )
                out["drivers"] = ex["drivers"]
                out["forecast_tomorrow"] = ex["prediction"]
            except Exception as e:  # noqa: BLE001 - explanation is best effort
                log.warning("SHAP explanation unavailable: %s", e)
        sup = alert.get("supplier_id")
        if not sup:
            row = con.execute(
                "select supplier_id from gold.dim_sku where sku_id = ?", [alert["sku_id"]]
            ).fetchone()
            sup = row[0] if row else None
        if sup:
            r = con.execute(
                "select avg(is_otif::int), avg(is_on_time::int), avg(delay_days), count(*) from gold.fct_shipments "
                "where supplier_id = ? and actual_arrival_date > ?::date - 90 and actual_arrival_date <= ?::date",
                [sup, as_of.date(), as_of.date()],
            ).fetchone()
            name = con.execute(
                "select supplier_name from gold.dim_supplier where supplier_id = ?", [sup]
            ).fetchone()
            out["evidence"].update(
                {
                    "supplier_id": sup,
                    "supplier_name": name[0] if name else sup,
                    "supplier_otif_90d": r[0],
                    "supplier_on_time_90d": r[1],
                    "supplier_avg_delay_days": r[2],
                    "shipments_90d": r[3],
                }
            )
        fest = (
            con.execute(
                "select festival_name, min(date_day) from gold.dim_city_calendar where city = ? and festival_name is not null "
                "and date_day between ?::date and ?::date + 14 group by 1 order by 2 limit 1",
                [alert.get("city") or "Mumbai", as_of.date(), as_of.date()],
            ).fetchone()
            if alert.get("city")
            else None
        )
        if fest:
            out["evidence"]["upcoming_festival"] = {"name": fest[0], "starts": str(fest[1])}
    finally:
        con.close()
    out["evidence"] = _clean(out["evidence"])
    return out


def generate_options(alert: dict[str, Any], max_options: int = 3) -> dict[str, Any]:
    """Ranked action options from the OR-Tools optimiser for one alert."""
    from sutra.optimise.model import options_for_alert

    cfg = load_config("optimiser")
    res = options_for_alert(
        _snapshot(str(pd.Timestamp(alert["as_of_date"]).date())), pd.Series(alert), cfg
    )
    res["options"] = res["options"][:max_options]
    return json.loads(json.dumps(res, default=str))
