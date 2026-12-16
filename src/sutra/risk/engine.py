"""Daily risk engine.

* Stockout risk: forecast demand over the window vs on-hand + inbound, with forecast uncertainty
  (normal approximation) -> probability, expected lost units (normal loss function), days to stockout.
* Wastage risk (perishables): units expiring within 1-3 days vs expected sales before expiry (FIFO).
* Supplier-delay risk: open POs from suppliers with poor recent on-time rates, where a delay would
  leave the warehouse short.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from sutra.risk.snapshot import Snapshot


def _sd(mu: np.ndarray, cv: float) -> np.ndarray:
    """Demand std-dev: Poisson variance plus multiplicative forecast error."""
    return np.sqrt(np.maximum(mu, 0) + (cv * mu) ** 2) + 1e-6


def expected_shortfall(mu: np.ndarray, sd: np.ndarray, available: np.ndarray) -> np.ndarray:
    """E[(D - A)+] for D ~ N(mu, sd): the normal loss function."""
    z = (available - mu) / sd
    return sd * (norm.pdf(z) - z * (1 - norm.cdf(z)))


def _alert_id(*parts: Any) -> str:
    return "AL-" + hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:10].upper()


def stockout_risk(snap: Snapshot, cfg: dict[str, Any]) -> pd.DataFrame:
    """Per store-SKU stockout risk over the window."""
    T = cfg["window_days"]
    dem = snap.demand(T)
    df = snap.store_inv.merge(dem, on=["store_id", "sku_id"], how="inner")
    df = df.merge(
        snap.skus[
            ["sku_id", "sku_name", "category", "unit_price_inr", "unit_cost_inr", "is_perishable"]
        ],
        on="sku_id",
    )
    df = df.merge(snap.stores[["store_id", "store_name", "city"]], on="store_id")
    df = df.merge(snap.bau_inflow(T), on=["store_id", "sku_id"], how="left")
    available = (df["on_hand"].clip(lower=0) + df["in_transit"].fillna(0)).to_numpy(float)
    inflow = df["bau_inflow"].fillna(0).to_numpy(float)
    mu = df[f"cum_d{T}"].to_numpy(float)
    d1 = df["cum_d1"].to_numpy(float)
    rest = mu - d1
    # Day 1 is served only from stock on hand / in transit; the rest of the window also gets the
    # business-as-usual replenishment (order-up-to from the warehouse, rationed when it is short).
    sd1, sdr = _sd(d1, cfg["demand_cv"]), _sd(rest, cfg["demand_cv"])
    lost1 = expected_shortfall(d1, sd1, available)
    carry = np.maximum(available - d1, 0)
    lost_rest = expected_shortfall(rest, sdr, carry + inflow)
    p1 = 1 - norm.cdf((available - d1) / sd1)
    pr = 1 - norm.cdf((carry + inflow - rest) / sdr)
    df["available_units"] = available + inflow
    df["bau_inflow_units"] = inflow
    df["forecast_units"] = mu
    df["probability"] = 1 - (1 - p1) * (1 - pr)
    df["expected_lost_units"] = lost1 + lost_rest
    df["days_to_event"] = np.where(p1 >= 0.5, 1, np.where(pr >= 0.5, 2, T + 1))
    margin = df["unit_price_inr"] - df["unit_cost_inr"]
    df["value_at_risk_inr"] = df["expected_lost_units"] * (
        margin + cfg["goodwill"] * df["unit_price_inr"]
    )
    df["revenue_at_risk_inr"] = df["expected_lost_units"] * df["unit_price_inr"]
    out = df[
        (df["probability"] >= cfg["stockout_min_probability"])
        & (df["value_at_risk_inr"] >= cfg["stockout_min_value_inr"])
    ]
    out = out.assign(alert_type="stockout", location_id=out["store_id"])
    return out


def wastage_risk(snap: Snapshot, cfg: dict[str, Any]) -> pd.DataFrame:
    """Perishable wastage risk: stock that will expire before it can be sold (FIFO)."""
    dem = snap.demand(3)
    df = snap.store_inv.merge(dem, on=["store_id", "sku_id"], how="inner")
    df = df.merge(
        snap.skus[
            [
                "sku_id",
                "sku_name",
                "category",
                "unit_price_inr",
                "unit_cost_inr",
                "is_perishable",
                "shelf_life_days",
            ]
        ],
        on="sku_id",
    )
    df = df[df["is_perishable"]].merge(
        snap.stores[["store_id", "store_name", "city"]], on="store_id"
    )
    exp_units = np.zeros(len(df))
    horizon = np.full(len(df), 4)
    for k in (1, 2, 3):
        mu = df[f"cum_d{k}"].to_numpy()
        sd = _sd(mu, cfg["demand_cv"])
        expiring = df[f"expiring_{k}d"].to_numpy()
        # E[(expiring - demand)+] = expected unsold units among those expiring by day k.
        w = expected_shortfall(-mu, sd, -expiring)
        better = w > exp_units
        horizon = np.where(better & (w > 0.5), k, horizon)
        exp_units = np.maximum(exp_units, w)
    df["expected_waste_units"] = exp_units
    df["days_to_event"] = horizon
    df["forecast_units"] = df["cum_d3"]
    df["probability"] = np.clip(exp_units / np.maximum(df["expiring_3d"].to_numpy(), 1e-6), 0, 1)
    df["value_at_risk_inr"] = exp_units * (df["unit_cost_inr"] + cfg["disposal"])
    out = df[df["value_at_risk_inr"] >= cfg["wastage_min_value_inr"]]
    return out.assign(alert_type="wastage", location_id=out["store_id"])


def supplier_delay_risk(snap: Snapshot, cfg: dict[str, Any]) -> pd.DataFrame:
    """Open POs at risk of arriving late where the warehouse would run short meanwhile."""
    open_pos = snap.open_pos
    if open_pos.empty:
        return pd.DataFrame()
    # One risk per warehouse x SKU x supplier: the earliest open PO drives the exposure.
    open_pos = (
        open_pos.sort_values("promised_date")
        .groupby(["warehouse_id", "sku_id", "supplier_id"], as_index=False)
        .agg(
            po_id=("po_id", "first"),
            promised_date=("promised_date", "first"),
            qty_ordered=("qty_ordered", "sum"),
            n_open_pos=("po_id", "size"),
        )
    )
    po = open_pos.merge(snap.supplier_perf, on="supplier_id", how="left")
    po["on_time_rate"] = po["on_time_rate"].fillna(0.85)
    po["p_late"] = 1 - po["on_time_rate"]
    po = po[po["p_late"] >= cfg["supplier_late_min_probability"]]
    if po.empty:
        return pd.DataFrame()
    dem = snap.forecast.groupby(["sku_id", "store_id"])["yhat"].sum().reset_index()
    dem = dem.merge(snap.stores[["store_id", "warehouse_id"]], on="store_id")
    horizon = snap.forecast["horizon_day"].max()
    regional = (
        dem.groupby(["warehouse_id", "sku_id"])["yhat"]
        .sum()
        .div(horizon)
        .rename("regional_daily")
        .reset_index()
    )
    po = po.merge(regional, on=["warehouse_id", "sku_id"], how="left").merge(
        snap.wh_inv[["warehouse_id", "sku_id", "on_hand"]],
        on=["warehouse_id", "sku_id"],
        how="left",
    )
    po = po.merge(
        snap.skus[["sku_id", "sku_name", "category", "unit_price_inr", "unit_cost_inr"]],
        on="sku_id",
    )
    # Network cover: warehouse stock plus the stock already in the stores it serves.
    st = snap.store_inv.merge(snap.stores[["store_id", "warehouse_id"]], on="store_id")
    st["net"] = st["on_hand"].clip(lower=0) + st["in_transit"].fillna(0)
    store_stock = st.groupby(["warehouse_id", "sku_id"], as_index=False)["net"].sum()
    po = po.merge(store_stock, on=["warehouse_id", "sku_id"], how="left")
    days_to_promise = (pd.to_datetime(po["promised_date"]) - snap.as_of).dt.days.clip(lower=0)
    delay = po["avg_delay_when_late"].fillna(2).clip(lower=1)
    cover_days = (po["on_hand"].fillna(0) + po["net"].fillna(0)) / po["regional_daily"].replace(
        0, np.nan
    )
    gap_days = (days_to_promise + delay - cover_days).clip(lower=0)
    short_units = gap_days.clip(upper=delay) * po["regional_daily"].fillna(0)
    po["expected_lost_units"] = po["p_late"] * short_units
    po["probability"] = po["p_late"]
    po["days_to_event"] = days_to_promise + 1
    po["value_at_risk_inr"] = po["expected_lost_units"] * (
        po["unit_price_inr"] - po["unit_cost_inr"] + cfg["goodwill"] * po["unit_price_inr"]
    )
    po["cover_days"] = cover_days
    po["expected_delay_days"] = delay
    out = po[po["value_at_risk_inr"] >= cfg["stockout_min_value_inr"]]
    return out.assign(
        alert_type="supplier_delay", location_id=out["warehouse_id"], store_id=None, city=None
    )


def detect(snap: Snapshot, rcfg: dict[str, Any], costs: dict[str, Any]) -> pd.DataFrame:
    """Run all risk checks and return a ranked alert register."""
    cfg = {
        **rcfg,
        "goodwill": costs["stockout_goodwill_pct_of_price"],
        "disposal": costs["wastage_disposal_inr_per_unit"],
    }
    frames = [stockout_risk(snap, cfg), wastage_risk(snap, cfg), supplier_delay_risk(snap, cfg)]
    alerts = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if alerts.empty:
        return alerts
    # Priority: value at risk, discounted by how far away the event is.
    alerts["priority_score"] = (
        alerts["value_at_risk_inr"]
        * alerts["probability"].clip(0.2, 1)
        / alerts["days_to_event"].clip(lower=1)
    )
    pmax = alerts["priority_score"].max()
    alerts["severity"] = np.where(
        alerts["priority_score"] >= 0.25 * pmax,
        "high",
        np.where(alerts["priority_score"] >= 0.05 * pmax, "medium", "low"),
    )
    alerts["as_of_date"] = snap.as_of.date()
    alerts["alert_id"] = [
        _alert_id(snap.as_of.date(), t, loc, sku, extra)
        for t, loc, sku, extra in zip(
            alerts["alert_type"],
            alerts["location_id"],
            alerts["sku_id"],
            alerts.get("po_id", pd.Series([None] * len(alerts))),
            strict=True,
        )
    ]
    keep = [
        "alert_id",
        "as_of_date",
        "alert_type",
        "severity",
        "priority_score",
        "location_id",
        "store_id",
        "store_name",
        "city",
        "sku_id",
        "sku_name",
        "category",
        "probability",
        "days_to_event",
        "value_at_risk_inr",
        "forecast_units",
        "available_units",
        "on_hand",
        "expected_lost_units",
        "expected_waste_units",
        "expiring_1d",
        "expiring_3d",
        "supplier_id",
        "po_id",
        "promised_date",
        "expected_delay_days",
        "cover_days",
    ]
    for c in keep:
        if c not in alerts:
            alerts[c] = None
    alerts = alerts[keep].sort_values("priority_score", ascending=False).reset_index(drop=True)
    alerts["probability"] = alerts["probability"].astype(float).round(3)
    return alerts


def alert_details(row: pd.Series) -> str:
    """JSON payload of an alert row (for storage)."""
    return json.dumps({k: (None if pd.isna(v) else v) for k, v in row.items()}, default=str)
