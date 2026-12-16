"""Generate the full synthetic Sutra dataset (bronze source files + DQ ground truth).

Usage::

    python -m sutra.data_gen.generate --profile full
    python -m sutra.data_gen.generate --profile sample --out data/sample
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sutra import paths
from sutra.config import active_profile, load_config
from sutra.data_gen.calendar import festival_calendar
from sutra.data_gen.demand import generate_demand
from sutra.data_gen.dq_injector import inject_inventory_issues, inject_order_issues
from sutra.data_gen.entities import build_entities
from sutra.data_gen.olist import load_olist_orders
from sutra.data_gen.supply import simulate_supply
from sutra.data_gen.tables import build_inventory, build_orders, build_procurement, public
from sutra.data_gen.weather import generate_weather

log = logging.getLogger("sutra.data_gen")


def _write_monthly(df: pd.DataFrame, folder: Path, prefix: str) -> int:
    """Write a table as one parquet file per ingestion month (how nightly files accumulate)."""
    folder.mkdir(parents=True, exist_ok=True)
    month = pd.to_datetime(df["_ingested_at"]).dt.strftime("%Y_%m")
    n_files = 0
    for m, part in df.groupby(month, sort=True):
        part.to_parquet(folder / f"{prefix}_{m}.parquet", index=False)
        n_files += 1
    return n_files


def generate(
    profile_name: str | None = None, out_dir: Path | None = None, seed: int | None = None
) -> dict[str, Any]:
    """Run the generator end to end and write all outputs. Returns a manifest dict."""
    t0 = time.time()
    cfg = load_config("data_gen")
    profile_name = profile_name or active_profile()
    profile = cfg["profiles"][profile_name]
    seed = cfg["seed"] if seed is None else seed
    out_dir = Path(out_dir) if out_dir else paths.data_dir()
    raw = out_dir / "raw"
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    (out_dir / "artifacts").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    dates = pd.date_range(profile["start_date"], profile["end_date"], freq="D")

    log.info("Building master data (%s profile)...", profile_name)
    ent = build_entities(cfg, profile, rng)
    cities = list(ent.cities["city"])

    log.info("Generating weather and festival calendar...")
    weather = generate_weather(cfg, dates, cities, rng)
    fest = festival_calendar(cfg, cities)

    log.info(
        "Simulating demand for %d days x %d stores x %d SKUs...",
        len(dates),
        len(ent.stores),
        len(ent.skus),
    )
    dem = generate_demand(cfg, ent, dates, weather, rng)

    log.info("Simulating supply chain (as-is replenishment policy)...")
    sup = simulate_supply(cfg, ent, dates, dem.demand, dem.expected, dem.active, rng)

    log.info("Building source tables...")
    orders = build_orders(ent, dates, sup, dem.active, rng)
    orders["source_system"] = "sutra_oms"
    inventory = build_inventory(ent, dates, sup, dem.active, rng)
    purchase_orders, shipments = build_procurement(ent, dates, sup)

    log.info("Injecting data-quality issues...")
    orders_bad, gt_orders = inject_order_issues(orders, cfg["dq_injection"], rng)
    inventory_bad, gt_inv = inject_inventory_issues(inventory, cfg["dq_injection"], rng)

    # --- Write bronze landing zone ----------------------------------------------------------
    master = raw / "master"
    master.mkdir()
    public(ent.stores).to_csv(master / "stores.csv", index=False)
    public(ent.skus).to_csv(master / "skus.csv", index=False)
    public(ent.suppliers).to_csv(master / "suppliers.csv", index=False)
    ent.warehouses.to_csv(master / "warehouses.csv", index=False)
    ref = raw / "reference"
    ref.mkdir()
    fest.to_csv(ref / "festival_calendar.csv", index=False)
    weather.to_csv(ref / "weather_daily.csv", index=False)

    n_order_files = _write_monthly(orders_bad, raw / "orders", "orders")
    n_inv_files = _write_monthly(inventory_bad, raw / "inventory_snapshots", "inventory")
    (raw / "procurement").mkdir()
    purchase_orders.to_parquet(raw / "procurement" / "purchase_orders.parquet", index=False)
    shipments.to_parquet(raw / "procurement" / "shipments.parquet", index=False)

    olist = load_olist_orders(paths.external_dir())
    if olist is not None:
        _write_monthly(olist, raw / "orders_olist", "orders_olist")

    # --- Ground truth (for DQ evaluation) and latent simulation truth (for impact evaluation) -
    ground_truth = {
        "seed": seed,
        "profile": profile_name,
        "date_range": [profile["start_date"], profile["end_date"]],
        "description": "Exact log of data-quality issues deliberately injected into bronze data.",
        "tables": {"orders": gt_orders, "inventory_snapshots": gt_inv},
    }
    with open(out_dir / "dq_ground_truth.json", "w", encoding="utf-8") as fh:
        json.dump(ground_truth, fh, indent=1, default=str)

    np.savez_compressed(
        out_dir / "artifacts" / "sim_truth.npz",
        demand=dem.demand,
        expected=dem.expected,
        active=dem.active,
        lost_sales=sup.lost_sales,
        dates=dates.values.astype("datetime64[D]").astype(str),
        store_ids=ent.stores["store_id"].values,
        sku_ids=ent.skus["sku_id"].values,
    )

    total_demand = float(dem.demand.sum())
    manifest = {
        "profile": profile_name,
        "seed": seed,
        "days": len(dates),
        "cities": len(cities),
        "stores": len(ent.stores),
        "warehouses": len(ent.warehouses),
        "suppliers": len(ent.suppliers),
        "skus": len(ent.skus),
        "rows": {
            "orders": len(orders_bad),
            "inventory_snapshots": len(inventory_bad),
            "purchase_orders": len(purchase_orders),
            "shipments": len(shipments),
            "weather_daily": len(weather),
            "festival_calendar": len(fest),
            "orders_olist": 0 if olist is None else len(olist),
        },
        "files": {"orders": n_order_files, "inventory_snapshots": n_inv_files},
        "dq_injected_order_rows": gt_orders["affected_rows"],
        "dq_injected_order_pct": round(
            100 * gt_orders["affected_rows"] / gt_orders["rows_before_injection"], 2
        ),
        "as_is_policy": {
            "fill_rate_pct": round(100 * float(sup.sales.sum()) / total_demand, 2),
            "store_wastage_units": round(float(sup.store_expired.sum()), 0),
            "stockout_cell_days_pct": round(
                100
                * float(((sup.lost_sales > 0) & dem.active[None]).sum())
                / float(dem.active.sum() * len(dates)),
                2,
            ),
        },
        "seconds": round(time.time() - t0, 1),
    }
    with open(raw / "_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Generate Sutra synthetic data")
    parser.add_argument(
        "--profile", default=None, help="full | sample (default: $SUTRA_PROFILE or full)"
    )
    parser.add_argument("--out", default=None, help="output data directory (default: data/)")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    manifest = generate(args.profile, Path(args.out) if args.out else None, args.seed)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
