"""As-of network snapshot: everything the risk engine and optimiser need for one day.

All quantities come from the gold marts and the ml.forecasts table; nothing after ``as_of`` is used
except the forecast (which was produced from data up to ``as_of``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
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

    def bau_requests(self, days: int) -> pd.DataFrame:
        """Expected business-as-usual store replenishment arriving on days 2..``days`` (unrationed).

        Mirrors the reorder-point / order-up-to policy: each evening a store orders
        ``avg7 x (cover + lead)`` minus its stock, delivered next morning. Uses forecast demand to
        roll stock forward; the policy itself only sees trailing sales (avg7), which is why it lags
        festival surges.
        """
        from sutra.config import load_config

        rcfg = load_config("data_gen")["replenishment"]
        dem = self.demand(days)
        df = self.store_inv.merge(dem, on=["store_id", "sku_id"], how="inner").merge(
            self.skus[["sku_id", "shelf_life_days", "is_perishable"]], on="sku_id"
        )
        shelf = df["shelf_life_days"].fillna(999).astype(float)
        cover = np.where(
            df["is_perishable"].fillna(False),
            np.clip(0.35 * shelf, 0.6, rcfg["store_cover_days"]["perishable"]),
            rcfg["store_cover_days"]["non_perishable"],
        )
        target = df["avg_daily_sales_7d"].fillna(0).to_numpy(float) * (
            cover + rcfg["store_lead_time_days"]
        )
        stock = df["on_hand"].clip(lower=0).to_numpy(float) + df["in_transit"].fillna(0).to_numpy(
            float
        )
        total = np.zeros(len(df))
        prev = np.zeros(len(df))
        for d in range(1, days):
            day = df[f"cum_d{d}"].to_numpy(float) - prev
            prev = df[f"cum_d{d}"].to_numpy(float)
            stock = np.maximum(stock - day, 0)
            order = np.maximum(target - stock, 0)
            stock = stock + order
            total += order
        out = df[["store_id", "sku_id"]].copy()
        out["bau_request"] = total
        return out

    def wh_supply(self, days: int) -> pd.DataFrame:
        """Expected warehouse supply for store replenishment in the window, per warehouse x SKU.

        on hand + open POs due in the window weighted by the supplier's on-time rate + routine
        warehouse reorders whose lead time fits inside the window (also on-time weighted).
        """
        sup = self.skus[["sku_id", "supplier_id"]].merge(
            self.supplier_perf[["supplier_id", "on_time_rate"]], on="supplier_id", how="left"
        )
        sup["on_time_rate"] = sup["on_time_rate"].fillna(0.85)
        op = self.open_pos
        lead = (
            (pd.to_datetime(op["promised_date"]) - pd.to_datetime(op["po_date"]))
            .dt.days.groupby(op["supplier_id"])
            .median()
            if len(op)
            else pd.Series(dtype=float)
        )
        sup["lead"] = sup["supplier_id"].map(lead).fillna(3).clip(lower=1)
        out = self.wh_inv[["warehouse_id", "sku_id", "on_hand"]].copy()
        out["on_hand"] = out["on_hand"].clip(lower=0)
        if len(op):
            due = op[
                pd.to_datetime(op["promised_date"]) <= self.as_of + pd.Timedelta(days=days - 1)
            ]
            due = (
                due.groupby(["warehouse_id", "sku_id"], as_index=False)["qty_ordered"]
                .sum()
                .rename(columns={"qty_ordered": "due"})
            )
            out = out.merge(due, on=["warehouse_id", "sku_id"], how="outer")
        else:
            out["due"] = 0.0
        out = out.fillna({"on_hand": 0.0, "due": 0.0}).merge(sup, on="sku_id", how="left")
        reg = self.forecast[self.forecast["horizon_day"] <= days].merge(
            self.stores[["store_id", "warehouse_id"]], on="store_id"
        )
        reg = (
            reg.groupby(["warehouse_id", "sku_id"], as_index=False)["yhat"]
            .sum()
            .rename(columns={"yhat": "regional_demand"})
        )
        out = out.merge(reg, on=["warehouse_id", "sku_id"], how="left").fillna(
            {"regional_demand": 0.0}
        )
        out["due_expected"] = out["due"] * out["on_time_rate"]
        out["reorder_expected"] = (
            out["regional_demand"] / days * np.maximum(days - out["lead"], 0) * out["on_time_rate"]
        )
        out["supply"] = out["on_hand"] + out["due_expected"] + out["reorder_expected"]
        return out

    def bau_inflow(self, days: int) -> pd.DataFrame:
        """BAU replenishment rationed pro rata by expected warehouse supply."""
        req = self.bau_requests(days).merge(
            self.stores[["store_id", "warehouse_id"]], on="store_id"
        )
        supply = self.wh_supply(days)
        tot = (
            req.groupby(["warehouse_id", "sku_id"], as_index=False)["bau_request"]
            .sum()
            .rename(columns={"bau_request": "req"})
        )
        r = req.merge(tot, on=["warehouse_id", "sku_id"]).merge(
            supply[["warehouse_id", "sku_id", "supply"]], on=["warehouse_id", "sku_id"], how="left"
        )
        ratio = np.minimum(1.0, r["supply"].fillna(0) / r["req"].replace(0, np.nan)).fillna(0.0)
        r["bau_inflow"] = r["bau_request"] * ratio
        return r[["store_id", "sku_id", "bau_inflow"]]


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
