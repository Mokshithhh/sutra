"""As-of network snapshot: everything the risk engine and optimiser need for one day.

All quantities come from the gold marts and the ml.forecasts table; nothing after ``as_of`` is used
except the forecast (which was produced from data up to ``as_of``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from sutra import paths


@dataclass
class Snapshot:
    """Network state as of a date."""

    as_of: pd.Timestamp
    stores: pd.DataFrame  # store_id, city, warehouse_id, capacity, free capacity
    skus: pd.DataFrame  # sku attributes
    store_inv: pd.DataFrame  # store_id, sku_id, on_hand, in_transit, expiring_1d..3d
    wh_inv: pd.DataFrame  # warehouse_id, sku_id, on_hand, on_order
    forecast: pd.DataFrame  # store_id, sku_id, date_day, horizon_day, yhat
    open_pos: pd.DataFrame  # open supplier POs / shipments as of the date
    supplier_perf: pd.DataFrame  # supplier_id, on_time_rate, avg_delay_late, n

    def demand(self, days: int) -> pd.DataFrame:
        """Forecast demand per store-SKU: day 1 and cumulative to day 1..``days``."""
        f = self.forecast[self.forecast["horizon_day"] <= days]
        piv = f.pivot_table(
            index=["store_id", "sku_id"], columns="horizon_day", values="yhat", aggfunc="sum"
        ).fillna(0)
        out = pd.DataFrame(index=piv.index)
        cum = piv.cumsum(axis=1)
        for d in range(1, days + 1):
            out[f"cum_d{d}"] = cum.get(d, 0.0)
        out["d1"] = piv.get(1, 0.0)
        return out.reset_index()


def load_snapshot(
    as_of: str | pd.Timestamp, db_path: Path | None = None, forecast_col: str = "yhat_B"
) -> Snapshot:
    """Load the as-of snapshot from the warehouse."""
    as_of = pd.Timestamp(as_of)
    d = as_of.date()
    con = duckdb.connect(str(db_path or paths.warehouse_path()), read_only=True)
    try:
        q = lambda sql, p=(): con.execute(sql, list(p)).df()  # noqa: E731
        skus = q("select * from gold.dim_sku")
        store_inv = q(
            """select location_id as store_id, sku_id, on_hand_qty as on_hand, in_transit_qty as in_transit,
                      coalesce(expiring_1d_qty,0) as expiring_1d, coalesce(expiring_2d_qty,0) as expiring_2d,
                      coalesce(expiring_3d_qty,0) as expiring_3d, avg_daily_sales_7d
               from gold.fct_inventory_position where snapshot_date = ? and location_type = 'dark_store'""",
            [d],
        )
        wh_inv = q(
            """select location_id as warehouse_id, sku_id, on_hand_qty as on_hand, in_transit_qty as on_order
               from gold.fct_inventory_position where snapshot_date = ? and location_type = 'warehouse'""",
            [d],
        )
        stores = q(
            """select s.store_id, s.store_name, s.city, s.warehouse_id, s.capacity_units, s.chiller_capacity_units,
                      sum(case when k.storage_type = 'ambient' then i.on_hand_qty else 0 end) as ambient_used,
                      sum(case when k.storage_type <> 'ambient' then i.on_hand_qty else 0 end) as chilled_used
               from gold.dim_store s
               left join gold.fct_inventory_position i on i.location_id = s.store_id and i.snapshot_date = ?
               left join gold.dim_sku k on k.sku_id = i.sku_id
               group by all""",
            [d],
        )
        forecast = q(
            f"select store_id, sku_id, date_day, horizon_day, {forecast_col} as yhat from ml.forecasts where as_of_date = ?",
            [as_of],
        )
        open_pos = q(
            """select shipment_id, po_id, supplier_id, warehouse_id, sku_id, po_date, promised_date,
                      qty_ordered, qty_shipped, unit_cost_inr
               from gold.fct_shipments
               where po_date <= ? and (actual_arrival_date > ? or actual_arrival_date is null)""",
            [d, d],
        )
        supplier_perf = q(
            """select supplier_id,
                      avg(case when is_on_time then 1.0 else 0.0 end) as on_time_rate,
                      coalesce(avg(case when delay_days > 0 then delay_days end), 0) as avg_delay_when_late,
                      count(*) as n_shipments
               from gold.fct_shipments
               where actual_arrival_date <= ? and promised_date > ? - interval 90 day
               group by 1""",
            [d, d],
        )
    finally:
        con.close()
    stores["ambient_free"] = (stores["capacity_units"] - stores["ambient_used"].fillna(0)).clip(
        lower=0
    )
    stores["chilled_free"] = (
        stores["chiller_capacity_units"] - stores["chilled_used"].fillna(0)
    ).clip(lower=0)
    if forecast.empty:
        raise ValueError(
            f"No forecasts for as_of={d}; run `make train` with forecast.as_of_date={d}."
        )
    return Snapshot(as_of, stores, skus, store_inv, wh_inv, forecast, open_pos, supplier_perf)
