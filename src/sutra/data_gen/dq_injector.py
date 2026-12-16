"""Deliberate data-quality corruption of bronze data, with an exact ground-truth log.

Every injected issue is recorded (issue type -> affected keys) so the DQ agent's precision and
recall can be measured later. Each row receives at most one issue.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

ORDER_ISSUES = [
    "duplicate_order",
    "negative_quantity",
    "unknown_sku",
    "late_arriving",
    "null_store_id",
    "unit_mismatch",
    "future_date",
]


def inject_order_issues(
    orders: pd.DataFrame, rates: dict[str, float], rng: np.random.Generator
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Corrupt the orders table. Returns (corrupted_orders, ground_truth_section)."""
    df = orders.copy()
    n = len(df)
    pool = rng.permutation(n)
    cursor = 0
    chosen: dict[str, np.ndarray] = {}

    kg_rows = np.flatnonzero(df["unit"].values == "kg")
    kg_set = set(kg_rows.tolist())

    for issue in ORDER_ISSUES:
        k = int(round(rates[issue] * n))
        if issue == "unit_mismatch":
            # Only weight-based SKUs can carry a kg/g mismatch.
            taken: list[int] = []
            while len(taken) < k and cursor < n:
                if pool[cursor] in kg_set:
                    taken.append(int(pool[cursor]))
                    pool[cursor] = -1
                cursor += 1
            chosen[issue] = np.array(taken, dtype=int)
            continue
        remaining = pool[pool >= 0]
        sel = remaining[:k]
        chosen[issue] = sel
        pool[np.isin(pool, sel)] = -1

    gt: dict[str, Any] = {}

    # Negative quantities (returns/booking errors mis-keyed as sales).
    idx = chosen["negative_quantity"]
    df.loc[df.index[idx], "quantity"] = -df["quantity"].values[idx]
    df.loc[df.index[idx], "gross_value_inr"] = -df["gross_value_inr"].values[idx]

    # Unknown SKU codes not present in the master.
    idx = chosen["unknown_sku"]
    df.loc[df.index[idx], "sku_id"] = [f"SKU-9{rng.integers(0, 1000):03d}" for _ in idx]

    # Late-arriving files: the record lands 3-10 days after the business date.
    idx = chosen["late_arriving"]
    lag = pd.to_timedelta(rng.integers(3, 11, len(idx)), unit="D")
    late_ts = (
        pd.to_datetime(df["order_date"].values[idx])
        + lag
        + pd.to_timedelta(rng.integers(60, 300, len(idx)), unit="m")
    )
    df.loc[df.index[idx], "_ingested_at"] = late_ts.values
    df.loc[df.index[idx], "_batch_id"] = "orders_" + pd.Series(late_ts).dt.strftime("%Y%m%d").values

    # Null store IDs.
    idx = chosen["null_store_id"]
    df.loc[df.index[idx], "store_id"] = None

    # Unit mismatch: grams recorded for a kg SKU (value x1000, unit label varies by source system).
    idx = chosen["unit_mismatch"]
    df.loc[df.index[idx], "quantity"] = df["quantity"].values[idx] * 1000
    # ~30% are "silent": the value is in grams but the label still says kg (only stats can catch it).
    labels = rng.choice(["g", "gm", "grams", "kg"], len(idx), p=[0.3, 0.2, 0.2, 0.3])
    df.loc[df.index[idx], "unit"] = labels

    # Future dates: year typos and mis-keyed dates beyond the ingestion date.
    idx = chosen["future_date"]
    shift = np.where(rng.random(len(idx)) < 0.5, 365, rng.integers(20, 200, len(idx)))
    df.loc[df.index[idx], "order_date"] = (
        pd.to_datetime(df["order_date"].values[idx]) + pd.to_timedelta(shift, unit="D")
    ).date

    for issue in ORDER_ISSUES:
        if issue == "duplicate_order":
            continue
        keys = df["order_line_id"].values[chosen[issue]].tolist()
        gt[issue] = {"count": len(keys), "keys": sorted(keys)}

    # Duplicates: the same order line re-sent in a later file (identical business content).
    idx = chosen["duplicate_order"]
    dups = df.iloc[idx].copy()
    # ~30% are re-keyed by the source system (new line ID, identical business content).
    rekey = rng.random(len(dups)) < 0.3
    dups.loc[rekey, "order_line_id"] = [f"OL8{i:08d}" for i in range(int(rekey.sum()))]
    dups["_ingested_at"] = pd.to_datetime(dups["_ingested_at"]) + pd.to_timedelta(
        rng.integers(5, 600, len(dups)), unit="m"
    )
    df = pd.concat([df, dups], ignore_index=True)
    dup_keys = dups["order_line_id"].tolist()
    gt["duplicate_order"] = {
        "count": len(dup_keys),
        "keys": sorted(dup_keys),
        "extra_rows": len(dup_keys),
    }

    df = df.sort_values(["_ingested_at", "order_line_id"], kind="stable").reset_index(drop=True)
    section = {
        "key": "order_line_id",
        "rows_before_injection": n,
        "rows_after_injection": len(df),
        "affected_rows": int(sum(v["count"] for v in gt.values())),
        "issues": gt,
    }
    return df, section


def inject_inventory_issues(
    inv: pd.DataFrame, rates: dict[str, float], rng: np.random.Generator
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Corrupt inventory snapshots with negative on-hand values and duplicate snapshot rows."""
    df = inv.copy()
    n = len(df)
    store_rows = np.flatnonzero(
        (df["location_type"].values == "dark_store") & (df["on_hand_qty"].values > 0)
    )
    perm = rng.permutation(store_rows)
    k_neg = int(round(rates["inventory_negative_on_hand"] * n))
    k_dup = int(round(rates["inventory_duplicate"] * n))
    neg = perm[:k_neg]
    dup = perm[k_neg : k_neg + k_dup]

    def keys(rows: np.ndarray) -> list[str]:
        sub = df.iloc[rows]
        return sorted(
            (
                sub["snapshot_date"].astype(str) + "|" + sub["location_id"] + "|" + sub["sku_id"]
            ).tolist()
        )

    df.loc[df.index[neg], "on_hand_qty"] = -df["on_hand_qty"].values[neg]
    gt = {
        "inventory_negative_on_hand": {"count": len(neg), "keys": keys(neg)},
        "inventory_duplicate": {"count": len(dup), "keys": keys(dup), "extra_rows": len(dup)},
    }
    df = pd.concat([df, df.iloc[dup]], ignore_index=True)
    section = {
        "key": "snapshot_date|location_id|sku_id",
        "rows_before_injection": n,
        "rows_after_injection": len(df),
        "affected_rows": len(neg) + len(dup),
        "issues": gt,
    }
    return df, section
