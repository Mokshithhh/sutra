"""The data-quality agent: profile -> check -> classify -> fix or quarantine -> score -> log.

The agent runs BEFORE forecasting. It processes bronze batches (nightly files) in ingestion order,
auto-fixes only safe issues (dedupe, unit conversion), accepts-and-flags late arrivals, quarantines
everything ambiguous, and produces a data trust score (0-100) before and after remediation.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sutra import paths
from sutra.dq import checks as C

log = logging.getLogger(__name__)

# A dimension scores 0 when its issue rate reaches the tolerance (rates are per row).
TOLERANCE = {
    "uniqueness": 0.02,
    "completeness": 0.02,
    "validity": 0.04,
    "timeliness": 0.03,
    "consistency": 0.01,
}
WEIGHTS = {
    "uniqueness": 0.2,
    "completeness": 0.2,
    "validity": 0.3,
    "timeliness": 0.1,
    "consistency": 0.2,
}
QUARANTINE_LOSS_TOLERANCE = 0.10  # post-fix completeness penalty for rows held back


def trust_score(issue_rates: dict[str, float]) -> tuple[float, dict[str, float]]:
    """Weighted 0-100 trust score from per-dimension issue rates."""
    dims = {d: 100.0 * max(0.0, 1.0 - issue_rates.get(d, 0.0) / TOLERANCE[d]) for d in TOLERANCE}
    return round(sum(WEIGHTS[d] * dims[d] for d in dims), 1), {
        d: round(v, 1) for d, v in dims.items()
    }


@dataclass
class BatchResult:
    """Outcome of processing one batch."""

    batch_id: str
    table: str
    profile: dict[str, Any]
    issues: pd.DataFrame  # record_key, issue_type, action
    clean: pd.DataFrame
    quarantined: pd.DataFrame
    schema_errors: list[str] = field(default_factory=list)


class DQAgent:
    """Profiles, validates, fixes and quarantines bronze data; scores trust; logs every decision."""

    def __init__(self, ctx: C.DQContext) -> None:
        self.ctx = ctx
        self.volume_history: dict[str, list[int]] = {"orders": [], "inventory_snapshots": []}

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_raw(cls, raw_dir: Path | None = None, orders: pd.DataFrame | None = None) -> DQAgent:
        """Build the context from master data (and per store-SKU medians for outlier detection)."""
        raw_dir = raw_dir or paths.raw_dir()
        stores = pd.read_csv(raw_dir / "master" / "stores.csv")
        skus = pd.read_csv(raw_dir / "master" / "skus.csv")
        whs = pd.read_csv(raw_dir / "master" / "warehouses.csv")
        ctx = C.DQContext(
            store_ids=set(stores["store_id"]),
            warehouse_ids=set(whs["warehouse_id"]),
            sku_uom=dict(zip(skus["sku_id"], skus["uom"], strict=True)),
        )
        if orders is not None:
            ok = orders[
                (orders["quantity"] > 0)
                & orders["unit"].isin(["kg", "unit"])
                & orders["store_id"].notna()
            ]
            med = ok.groupby(["store_id", "sku_id"])["quantity"].median()
            ctx.sku_store_median = {k: float(v) for k, v in med.items()}
        return cls(ctx)

    # ------------------------------------------------------------------ profiling
    def profile(self, df: pd.DataFrame, table: str, batch_id: str) -> dict[str, Any]:
        """Lightweight batch profile: volume, nulls, numeric ranges, freshness, volume anomaly."""
        n = len(df)
        hist = self.volume_history[table][-14:]
        median_vol = float(np.median(hist)) if hist else float(n)
        ratio = n / median_vol if median_vol else 1.0
        self.volume_history[table].append(n)
        qty_col = "quantity" if table == "orders" else "on_hand_qty"
        date_col = "order_date" if table == "orders" else "snapshot_date"
        q = pd.to_numeric(df[qty_col], errors="coerce")
        d = pd.to_datetime(df[date_col], errors="coerce")
        lag = (pd.to_datetime(df["_ingested_at"]).dt.normalize() - d).dt.days
        return {
            "batch_id": batch_id,
            "table": table,
            "n_rows": n,
            "volume_ratio_vs_14d_median": round(ratio, 3),
            "volume_anomaly": bool(hist) and (ratio < 0.5 or ratio > 2.0),
            "null_pct": {
                c: round(100 * float(df[c].isna().mean()), 3)
                for c in df.columns
                if not c.startswith("_")
            },
            f"{qty_col}_min": float(q.min()) if n else None,
            f"{qty_col}_p50": float(q.median()) if n else None,
            f"{qty_col}_max": float(q.max()) if n else None,
            "business_date_min": str(d.min().date()) if n and pd.notna(d.min()) else None,
            "business_date_max": str(d.max().date()) if n and pd.notna(d.max()) else None,
            "median_ingest_lag_days": float(lag.median()) if n else None,
        }

    # ------------------------------------------------------------------ processing
    def process_batch(
        self, df: pd.DataFrame, table: str, batch_id: str | None = None
    ) -> BatchResult:
        """Process one landed file/batch end to end and update streaming state."""
        batch_id = batch_id or str(df["_batch_id"].iloc[0])
        schema = C.ORDERS_SCHEMA if table == "orders" else C.INVENTORY_SCHEMA
        schema_errors = C.validate_schema(df, schema)
        prof = self.profile(df, table, batch_id)

        if table == "orders":
            masks = C.order_checks(df, self.ctx)
            keys = df["order_line_id"].astype(str)
            clean, quarantined = C.apply_order_fixes(df, masks)
            self.ctx.seen_order_keys.update(keys)
            self.ctx.seen_order_content.update(C.order_content_keys(clean))
        else:
            masks = C.inventory_checks(df, self.ctx)
            keys = C.inventory_keys(df)
            drop = masks["inventory_duplicate"]
            q = masks["inventory_negative_on_hand"] | masks["inventory_unknown_location"]
            clean, quarantined = df[~drop & ~q], df[q & ~drop]
            self.ctx.seen_inventory_keys.update(keys)

        details = {k: masks.pop(k) for k in list(masks) if k.startswith("_")}
        rekeyed = details.get("_rekeyed_duplicate", np.zeros(len(df), dtype=bool))
        parts = [
            pd.DataFrame(
                {
                    "record_key": keys[m].to_numpy(),
                    "issue_type": issue,
                    "action": C.POLICY[issue].value,
                    "detail": np.where(rekeyed[m], "rekeyed", "")
                    if issue == "duplicate_order"
                    else "",
                }
            )
            for issue, m in masks.items()
            if m.any()
        ]
        issues = (
            pd.concat(parts, ignore_index=True)
            if parts
            else pd.DataFrame(columns=["record_key", "issue_type", "action", "detail"])
        )
        issues.insert(0, "batch_id", batch_id)
        issues.insert(1, "table", table)

        counts = {k: int(v.sum()) for k, v in masks.items()}
        prof.update(
            {
                "issue_counts": counts,
                "rows_auto_fixed": int(
                    sum(counts[k] for k in counts if C.POLICY[k] == C.Action.AUTO_FIX)
                ),
                "rows_quarantined": len(quarantined),
                "rows_clean_out": len(clean),
                "schema_errors": schema_errors,
            }
        )
        prof["status"] = (
            "critical"
            if schema_errors or prof["rows_quarantined"] > 0.1 * max(len(df), 1)
            else "warning"
            if prof["volume_anomaly"] or prof["rows_quarantined"] > 0.02 * max(len(df), 1)
            else "ok"
        )
        return BatchResult(batch_id, table, prof, issues, clean, quarantined, schema_errors)

    def run(self, frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
        """Process every batch of every table in ingestion order; return the full DQ report."""
        all_issues: list[pd.DataFrame] = []
        profiles: list[dict[str, Any]] = []
        totals: dict[str, dict[str, int]] = {}
        for table, df in frames.items():
            df = df.sort_values("_ingested_at", kind="stable")
            n_fixed = n_quar = n_rows = 0
            for batch_id, batch in df.groupby("_batch_id", sort=False):
                res = self.process_batch(batch, table, str(batch_id))
                all_issues.append(res.issues)
                profiles.append(res.profile)
                n_rows += len(batch)
                n_fixed += res.profile["rows_auto_fixed"]
                n_quar += res.profile["rows_quarantined"]
            totals[table] = {
                "rows_in": n_rows,
                "rows_auto_fixed": n_fixed,
                "rows_quarantined": n_quar,
            }
        issues = pd.concat(all_issues, ignore_index=True)
        return self._summarise(issues, profiles, totals)

    # ------------------------------------------------------------------ reporting
    def _summarise(
        self,
        issues: pd.DataFrame,
        profiles: list[dict[str, Any]],
        totals: dict[str, dict[str, int]],
    ) -> dict[str, Any]:
        rows_total = sum(t["rows_in"] for t in totals.values())
        by_type = issues.groupby(["table", "issue_type", "action"]).size().reset_index(name="rows")
        dim_rows: dict[str, int] = {}
        for r in by_type.itertuples():
            dim = C.DIMENSION[r.issue_type]
            dim_rows[dim] = dim_rows.get(dim, 0) + int(r.rows)
        raw_rates = {d: v / rows_total for d, v in dim_rows.items()}
        raw_score, raw_dims = trust_score(raw_rates)

        # After remediation: fixed issues are gone, quarantined rows are removed from the clean set
        # (costing completeness), late rows remain correct but late.
        quarantined = sum(t["rows_quarantined"] for t in totals.values())
        late = int(by_type.loc[by_type["issue_type"] == "late_arriving", "rows"].sum())
        post_rates = {
            "completeness": quarantined
            / rows_total
            * TOLERANCE["completeness"]
            / QUARANTINE_LOSS_TOLERANCE,
            "timeliness": late
            / rows_total
            * 0.5,  # routed to the right date; residual freshness cost
        }
        post_score, post_dims = trust_score(post_rates)

        status_counts = pd.Series([p["status"] for p in profiles]).value_counts().to_dict()
        return {
            "rows_processed": rows_total,
            "batches_processed": len(profiles),
            "batch_status": {k: int(v) for k, v in status_counts.items()},
            "totals_by_table": totals,
            "issues_by_type": by_type.to_dict(orient="records"),
            "trust_score_raw": raw_score,
            "trust_dimensions_raw": raw_dims,
            "trust_score_post_remediation": post_score,
            "trust_dimensions_post": post_dims,
            "issue_log": issues,
            "batch_profiles": profiles,
        }


def narrative(report: dict[str, Any]) -> str:
    """Plain-English summary of a DQ run, written for an ops manager."""
    t = report["totals_by_table"]
    o = t.get("orders", {"rows_in": 0, "rows_auto_fixed": 0, "rows_quarantined": 0})
    top = sorted(report["issues_by_type"], key=lambda r: -r["rows"])[:3]
    top_txt = ", ".join(f"{r['issue_type'].replace('_', ' ')} ({r['rows']:,})" for r in top)
    return (
        f"Scanned {report['rows_processed']:,} rows across {report['batches_processed']:,} batches. "
        f"Raw data trust was {report['trust_score_raw']}/100; after remediation it is "
        f"{report['trust_score_post_remediation']}/100. In orders, {o['rows_auto_fixed']:,} rows were "
        f"auto-fixed (duplicates dropped, grams converted to kg) and {o['rows_quarantined']:,} were "
        f"quarantined for review. Most frequent issues: {top_txt}. Forecasts use only the cleaned data."
    )


def to_jsonable(report: dict[str, Any]) -> dict[str, Any]:
    """Drop DataFrames so the report can be written as JSON."""
    return json.loads(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("issue_log", "batch_profiles")},
            default=str,
        )
    )
