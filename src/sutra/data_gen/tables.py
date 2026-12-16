"""Turn simulation arrays into source-system tables (as an OMS / WMS / procurement system would export)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sutra.data_gen.entities import Entities
from sutra.data_gen.supply import SupplyResult


def _ingest_ts(
    days: pd.Series | np.ndarray, rng: np.random.Generator, lag_days: int = 1
) -> pd.Series:
    """Ingestion timestamp: nightly file landing ~01:00-05:00 the day after the business date."""
    days = pd.to_datetime(pd.Series(days))
    minutes = rng.integers(60, 300, len(days))
    return days + pd.to_timedelta(lag_days, unit="D") + pd.to_timedelta(minutes, unit="m")


def build_orders(
    ent: Entities,
    dates: pd.DatetimeIndex,
    sup: SupplyResult,
    active: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Daily order lines per store x SKU (rows only where something sold)."""
    skus, stores = ent.skus, ent.stores
    # Round to sellable steps (0.5 kg or whole units); pro-rata allocation leaves fractions.
    step = np.where((skus["uom"] == "kg").values, 0.5, 1.0)[None, None, :]
    sold = np.round(sup.sales / step) * step
    d_idx, s_idx, k_idx = np.nonzero((sold > 0) & active[None])
    qty = sold[d_idx, s_idx, k_idx].astype(float)
    price = skus["unit_price_inr"].values[k_idx]
    is_kg = (skus["uom"] == "kg").values[k_idx]
    basket = rng.uniform(1.0, 1.6, len(qty))
    n_orders = np.maximum(1, np.ceil(qty / basket)).astype(int)
    order_date = dates.values[d_idx]
    df = pd.DataFrame(
        {
            "order_line_id": [f"OL{i:09d}" for i in range(1, len(qty) + 1)],
            "order_date": pd.to_datetime(order_date).date,
            "store_id": stores["store_id"].values[s_idx],
            "sku_id": skus["sku_id"].values[k_idx],
            "quantity": np.round(qty, 1),
            "unit": np.where(is_kg, "kg", "unit"),
            "unit_price_inr": price,
            "gross_value_inr": np.round(qty * price, 2),
            "n_customer_orders": n_orders,
            "channel": "quick_commerce_app",
        }
    )
    df["_ingested_at"] = _ingest_ts(order_date, rng).values
    df["_batch_id"] = "orders_" + pd.to_datetime(df["_ingested_at"]).dt.strftime("%Y%m%d")
    return df


def build_inventory(
    ent: Entities,
    dates: pd.DatetimeIndex,
    sup: SupplyResult,
    active: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """End-of-day inventory snapshots for dark stores and warehouses."""
    n_d, n_s, n_k = sup.store_on_hand.shape
    d_idx, s_idx, k_idx = np.nonzero(np.broadcast_to(active[None], (n_d, n_s, n_k)))
    skus, stores = ent.skus, ent.stores
    store_df = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(dates.values[d_idx]).date,
            "location_id": stores["store_id"].values[s_idx],
            "location_type": "dark_store",
            "sku_id": skus["sku_id"].values[k_idx],
            "on_hand_qty": np.round(sup.store_on_hand[d_idx, s_idx, k_idx], 1),
            "in_transit_qty": np.round(sup.store_in_transit[d_idx, s_idx, k_idx], 1),
            "received_qty": np.round(sup.store_received[d_idx, s_idx, k_idx], 1),
            "expired_qty": np.round(sup.store_expired[d_idx, s_idx, k_idx], 1),
            "expiring_1d_qty": np.round(sup.store_expiring[d_idx, s_idx, k_idx, 0], 1),
            "expiring_2d_qty": np.round(sup.store_expiring[d_idx, s_idx, k_idx, 1], 1),
            "expiring_3d_qty": np.round(sup.store_expiring[d_idx, s_idx, k_idx, 2], 1),
        }
    )
    n_w = sup.wh_on_hand.shape[1]
    d2, w2, k2 = np.nonzero(np.ones((n_d, n_w, n_k), bool))
    wh_ids = ent.warehouses["warehouse_id"].values
    wh_df = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(dates.values[d2]).date,
            "location_id": wh_ids[w2],
            "location_type": "warehouse",
            "sku_id": skus["sku_id"].values[k2],
            "on_hand_qty": np.round(sup.wh_on_hand[d2, w2, k2], 1),
            "in_transit_qty": np.round(sup.wh_on_order[d2, w2, k2], 1),
            "received_qty": np.round(sup.wh_received[d2, w2, k2], 1),
            "expired_qty": np.round(sup.wh_expired[d2, w2, k2], 1),
        }
    )
    # Warehouse snapshots carry no expiry buckets (NaN).
    exp_cols = ["expiring_1d_qty", "expiring_2d_qty", "expiring_3d_qty"]
    df = pd.concat([store_df.drop(columns=exp_cols), wh_df], ignore_index=True)
    for c in exp_cols:
        df[c] = np.concatenate([store_df[c].to_numpy(np.float64), np.full(len(wh_df), np.nan)])
    df["_ingested_at"] = _ingest_ts(pd.to_datetime(df["snapshot_date"]).values, rng).values
    df["_batch_id"] = "inventory_" + pd.to_datetime(df["_ingested_at"]).dt.strftime("%Y%m%d")
    return df


def build_procurement(
    ent: Entities, dates: pd.DatetimeIndex, sup: SupplyResult
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """purchase_orders and shipments (promised vs actual arrival) from the simulated PO log."""
    po = pd.DataFrame(sup.purchase_orders)
    skus = ent.skus
    wh_ids = ent.warehouses["warehouse_id"].values
    n_d = len(dates)
    day0 = dates[0]

    def to_date(t: pd.Series) -> pd.Series:
        return (day0 + pd.to_timedelta(t, unit="D")).dt.date

    po["po_id"] = po["po_seq"].map(lambda i: f"PO{i:07d}")
    po["order_date"] = to_date(po["t"])
    po["promised_date"] = to_date(po["t"] + po["lead"])
    po["sku_id"] = skus["sku_id"].values[po["k"]]
    po["supplier_id"] = skus["supplier_id"].values[po["k"]]
    po["warehouse_id"] = wh_ids[po["w"]]
    po["unit_cost_inr"] = skus["unit_cost_inr"].values[po["k"]]
    arrived = po["arrive_t"] < n_d
    po["status"] = np.where(
        arrived, np.where(po["recv"] < po["qty"], "partially_received", "received"), "open"
    )
    purchase_orders = po[
        [
            "po_id",
            "order_date",
            "supplier_id",
            "warehouse_id",
            "sku_id",
            "qty",
            "unit_cost_inr",
            "promised_date",
            "status",
        ]
    ].rename(columns={"qty": "qty_ordered"})

    dispatched = po["dispatch_t"] < n_d
    sh = po[dispatched].copy()
    sh["shipment_id"] = sh["po_seq"].map(lambda i: f"SH{i:07d}")
    sh["dispatch_date"] = to_date(sh["dispatch_t"])
    sh["actual_arrival_date"] = np.where(
        sh["arrive_t"] < n_d, to_date(sh["arrive_t"].clip(upper=n_d - 1)), None
    )
    sh["qty_shipped"] = np.where(sh["recv"] < sh["qty"], sh["recv"], sh["qty"])
    sh["qty_received"] = np.where(sh["arrive_t"] < n_d, sh["recv"], np.nan)
    shipments = sh[
        [
            "shipment_id",
            "po_id",
            "supplier_id",
            "warehouse_id",
            "sku_id",
            "dispatch_date",
            "promised_date",
            "actual_arrival_date",
            "qty_shipped",
            "qty_received",
        ]
    ].reset_index(drop=True)
    return purchase_orders.reset_index(drop=True), shipments


def public(df: pd.DataFrame) -> pd.DataFrame:
    """Drop latent simulator-only columns (prefixed with '_') from a master-data table."""
    return df[[c for c in df.columns if not c.startswith("_")]].copy()
