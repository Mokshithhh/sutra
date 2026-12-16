"""Optional: map the public Olist Brazilian e-commerce dataset into Sutra's orders schema.

Place the Kaggle CSVs (``olist_orders_dataset.csv``, ``olist_order_items_dataset.csv``,
``olist_products_dataset.csv``) in ``data/external/``. If they are absent this step is skipped.
Olist rows are tagged ``source_system = 'olist'`` and use ``OLIST-`` prefixed store/SKU IDs so they
never collide with the synthetic Indian network; they exercise the pipeline with real-world mess.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

REQUIRED = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_products_dataset.csv",
]
BRL_TO_INR = 16.5  # indicative conversion so value columns are comparable


def olist_available(ext_dir: Path) -> bool:
    """True if all required Olist files are present."""
    return all((ext_dir / f).exists() for f in REQUIRED)


def load_olist_orders(ext_dir: Path) -> pd.DataFrame | None:
    """Return Olist order lines aggregated to the Sutra orders schema, or None if absent."""
    if not olist_available(ext_dir):
        log.info("Olist dataset not found in %s - skipping (optional).", ext_dir)
        return None
    orders = pd.read_csv(
        ext_dir / REQUIRED[0],
        usecols=["order_id", "customer_id", "order_purchase_timestamp", "order_status"],
    )
    items = pd.read_csv(
        ext_dir / REQUIRED[1], usecols=["order_id", "product_id", "seller_id", "price"]
    )
    products = pd.read_csv(ext_dir / REQUIRED[2], usecols=["product_id", "product_category_name"])
    df = items.merge(orders, on="order_id").merge(products, on="product_id", how="left")
    df = df[df["order_status"] != "canceled"]
    df["order_date"] = pd.to_datetime(df["order_purchase_timestamp"]).dt.date
    agg = df.groupby(["order_date", "seller_id", "product_id"], as_index=False).agg(
        quantity=("order_id", "size"),
        gross_brl=("price", "sum"),
        n_customer_orders=("order_id", "nunique"),
    )
    out = pd.DataFrame(
        {
            "order_line_id": [f"OLIST{i:09d}" for i in range(1, len(agg) + 1)],
            "order_date": agg["order_date"],
            "store_id": "OLIST-" + agg["seller_id"].str[:8],
            "sku_id": "OLIST-" + agg["product_id"].str[:8],
            "quantity": agg["quantity"].astype(float),
            "unit": "unit",
            "unit_price_inr": (agg["gross_brl"] / agg["quantity"] * BRL_TO_INR).round(2),
            "gross_value_inr": (agg["gross_brl"] * BRL_TO_INR).round(2),
            "n_customer_orders": agg["n_customer_orders"],
            "channel": "marketplace",
        }
    )
    out["_ingested_at"] = pd.to_datetime(out["order_date"]) + pd.Timedelta(days=1, hours=3)
    out["_batch_id"] = "olist_" + pd.to_datetime(out["_ingested_at"]).dt.strftime("%Y%m%d")
    out["source_system"] = "olist"
    return out
