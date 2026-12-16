"""Data-quality checks: structural schemas (pandera) and row-level rules, plus the remediation policy.

Each row-level check returns a boolean mask over a batch. Checks are pure functions of the batch and
a ``DQContext`` (reference data + keys already seen), so the same code serves full-history backfills
and file-by-file streaming.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import pandas as pd
import pandera.pandas as pa

GRAM_UNITS = {"g", "gm", "gms", "gram", "grams"}
SILENT_UNIT_RATIO = 80.0  # qty / store-SKU median above this => grams labelled as kg
OUTLIER_RATIO = 25.0  # between this and SILENT_UNIT_RATIO => quarantine as a statistical outlier


class Action(StrEnum):
    """What the agent does with a detected issue."""

    AUTO_FIX = "auto_fixed"  # safe, deterministic repair
    ACCEPT_FLAG = "accepted_flagged"  # valid data, kept and flagged (e.g. late arrival)
    QUARANTINE = "quarantined"  # unsafe to guess; held for human review


# Remediation policy: only deterministic, loss-free repairs are automatic.
POLICY: dict[str, Action] = {
    "duplicate_order": Action.AUTO_FIX,  # drop exact re-sent copy
    "unit_mismatch": Action.AUTO_FIX,  # grams -> kg (/1000)
    "late_arriving": Action.ACCEPT_FLAG,  # route to its business date
    "negative_quantity": Action.QUARANTINE,  # return or keying error? ambiguous
    "unknown_sku": Action.QUARANTINE,  # cannot map to master
    "null_store_id": Action.QUARANTINE,  # cannot attribute demand
    "unknown_store": Action.QUARANTINE,
    "future_date": Action.QUARANTINE,  # year typo or wrong date: ambiguous
    "quantity_outlier": Action.QUARANTINE,  # statistical, needs a human
    "inventory_duplicate": Action.AUTO_FIX,
    "inventory_negative_on_hand": Action.QUARANTINE,
    "inventory_unknown_location": Action.QUARANTINE,
}

# Which quality dimension each issue erodes (for the trust score).
DIMENSION: dict[str, str] = {
    "duplicate_order": "uniqueness",
    "inventory_duplicate": "uniqueness",
    "null_store_id": "completeness",
    "late_arriving": "timeliness",
    "negative_quantity": "validity",
    "unknown_sku": "validity",
    "unknown_store": "validity",
    "unit_mismatch": "validity",
    "future_date": "validity",
    "quantity_outlier": "validity",
    "inventory_negative_on_hand": "consistency",
    "inventory_unknown_location": "consistency",
}

ORDERS_SCHEMA = pa.DataFrameSchema(
    {
        "order_line_id": pa.Column(str, nullable=False),
        "order_date": pa.Column(nullable=True),
        "store_id": pa.Column(object, nullable=True),
        "sku_id": pa.Column(str, nullable=True),
        "quantity": pa.Column(float, coerce=True, nullable=True),
        "unit": pa.Column(str, nullable=True),
        "unit_price_inr": pa.Column(float, pa.Check.ge(0), coerce=True),
        "_ingested_at": pa.Column("datetime64[ns]", coerce=True),
        "_batch_id": pa.Column(str),
    },
    strict=False,
    name="bronze_orders",
)

INVENTORY_SCHEMA = pa.DataFrameSchema(
    {
        "snapshot_date": pa.Column(nullable=False),
        "location_id": pa.Column(str, nullable=True),
        "location_type": pa.Column(str, pa.Check.isin(["dark_store", "warehouse"])),
        "sku_id": pa.Column(str),
        "on_hand_qty": pa.Column(float, coerce=True),
        "_ingested_at": pa.Column("datetime64[ns]", coerce=True),
        "_batch_id": pa.Column(str),
    },
    strict=False,
    name="bronze_inventory_snapshots",
)


@dataclass
class DQContext:
    """Reference data and streaming state used by the checks."""

    store_ids: set[str]
    warehouse_ids: set[str]
    sku_uom: dict[str, str]
    late_days: int = 2
    seen_order_keys: set[str] = field(default_factory=set)
    seen_inventory_keys: set[str] = field(default_factory=set)
    seen_order_content: set[str] = field(default_factory=set)
    sku_store_median: dict[tuple[str, str], float] = field(default_factory=dict)


def validate_schema(df: pd.DataFrame, schema: pa.DataFrameSchema) -> list[str]:
    """Run a pandera schema lazily; return a list of human-readable failures (empty = pass)."""
    try:
        schema.validate(df, lazy=True)
        return []
    except pa.errors.SchemaErrors as exc:
        fc = exc.failure_cases
        return [
            f"{r.column}: {r.check}" for r in fc[["column", "check"]].drop_duplicates().itertuples()
        ]


def _in_set(values: pd.Series, seen: set[str]) -> np.ndarray:
    """Hash-set membership (fast even when ``seen`` holds millions of keys)."""
    return np.fromiter((v in seen for v in values), dtype=bool, count=len(values))


def _ingest_date(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["_ingested_at"]).dt.normalize()


def order_checks(df: pd.DataFrame, ctx: DQContext) -> dict[str, np.ndarray]:
    """Row-level checks for an orders batch. Returns issue_type -> boolean mask."""
    unit = df["unit"].astype(str).str.strip().str.lower()
    qty = pd.to_numeric(df["quantity"], errors="coerce")
    store = df["store_id"]
    sku = df["sku_id"].astype(str).str.strip()
    odate = pd.to_datetime(df["order_date"], errors="coerce")
    ingest = _ingest_date(df)

    null_store = store.isna().to_numpy()
    unknown_store = (~null_store) & ~store.astype(str).isin(ctx.store_ids).to_numpy()
    unknown_sku = ~sku.isin(ctx.sku_uom.keys()).to_numpy()
    negative = (qty.isna() | (qty <= 0)).to_numpy()
    future = (odate > ingest).to_numpy()

    # Duplicates: (a) same line ID seen before; (b) re-keyed copies - same store x SKU x business
    # date already received (the OMS emits one line per store-SKU-day). Only trustworthy rows count.
    key = df["order_line_id"].astype(str)
    key_dup = key.duplicated(keep="first").to_numpy() | _in_set(key, ctx.seen_order_keys)
    eligible = ~(null_store | unknown_store | unknown_sku | future | negative | key_dup)
    content = order_content_keys(df)
    content_dup = eligible & (
        (content.where(eligible).duplicated(keep="first").to_numpy() & eligible)
        | _in_set(content, ctx.seen_order_content)
    )
    dup = key_dup | content_dup
    lag = (ingest - odate).dt.days
    late = (lag > ctx.late_days).to_numpy()

    sku_uom = sku.map(ctx.sku_uom)
    gram_label = unit.isin(GRAM_UNITS).to_numpy()
    # Silent unit errors: labelled kg but orders of magnitude above the usual store-SKU quantity
    # (real festival spikes stay below ~10x; a g-for-kg error is ~1000x).
    silent = np.zeros(len(df), dtype=bool)
    if ctx.sku_store_median:
        med = (
            pd.Series(list(zip(store.astype(str), sku, strict=True)))
            .map(ctx.sku_store_median)
            .to_numpy(float)
        )
        ratio = qty.to_numpy(float) / np.where(np.isnan(med) | (med <= 0), np.nan, med)
        silent = (unit == "kg").to_numpy() & (ratio > SILENT_UNIT_RATIO)
    unit_mismatch = (gram_label | silent) & (sku_uom == "kg").to_numpy()

    outlier = np.zeros(len(df), dtype=bool)
    if ctx.sku_store_median:
        outlier = (
            (~unit_mismatch) & (~negative) & (ratio > OUTLIER_RATIO) & (ratio <= SILENT_UNIT_RATIO)
        )

    # Each row is attributed to its most blocking issue first; secondary flags kept for timeliness.
    masks = {
        "duplicate_order": dup,
        "null_store_id": null_store & ~dup,
        "unknown_store": unknown_store & ~dup,
        "unknown_sku": unknown_sku & ~dup & ~null_store,
        "negative_quantity": negative & ~dup & ~null_store & ~unknown_sku,
        "future_date": future & ~dup,
        "unit_mismatch": unit_mismatch & ~dup & ~negative,
        "quantity_outlier": outlier & ~dup,
        "late_arriving": late & ~dup & ~future,
        "_rekeyed_duplicate": content_dup & ~key_dup,  # detail only, not an issue type
    }
    return masks


def order_content_keys(df: pd.DataFrame) -> pd.Series:
    """Business-content key of an order line: business date | store | SKU."""
    return (
        pd.to_datetime(df["order_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        + "|"
        + df["store_id"].astype(str)
        + "|"
        + df["sku_id"].astype(str).str.strip()
    )


def inventory_checks(df: pd.DataFrame, ctx: DQContext) -> dict[str, np.ndarray]:
    """Row-level checks for an inventory-snapshot batch."""
    key = (
        df["snapshot_date"].astype(str)
        + "|"
        + df["location_id"].astype(str)
        + "|"
        + df["sku_id"].astype(str)
    )
    dup = key.duplicated(keep="first").to_numpy() | _in_set(key, ctx.seen_inventory_keys)
    loc_ok = df["location_id"].isin(ctx.store_ids | ctx.warehouse_ids).to_numpy()
    neg = (pd.to_numeric(df["on_hand_qty"], errors="coerce") < 0).to_numpy()
    return {
        "inventory_duplicate": dup,
        "inventory_unknown_location": ~loc_ok & ~dup,
        "inventory_negative_on_hand": neg & ~dup,
    }


def inventory_keys(df: pd.DataFrame) -> pd.Series:
    """Business key of an inventory snapshot row."""
    return (
        df["snapshot_date"].astype(str)
        + "|"
        + df["location_id"].astype(str)
        + "|"
        + df["sku_id"].astype(str)
    )


def apply_order_fixes(
    df: pd.DataFrame, masks: dict[str, np.ndarray]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the remediation policy. Returns (clean_rows, quarantined_rows)."""
    out = df.copy()
    um = masks["unit_mismatch"]
    out.loc[um, "quantity"] = pd.to_numeric(out.loc[um, "quantity"]) / 1000.0
    out.loc[um, "unit"] = "kg"
    out["is_late_arriving"] = masks["late_arriving"]
    out["was_unit_converted"] = um
    drop = masks["duplicate_order"]
    quarantine = np.zeros(len(out), dtype=bool)
    for issue, m in masks.items():
        if not issue.startswith("_") and POLICY[issue] == Action.QUARANTINE:
            quarantine |= m
    return out[~drop & ~quarantine], out[quarantine & ~drop]
