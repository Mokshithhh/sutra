"""Day-by-day supply simulation producing sales, inventory, purchase orders and shipments.

The historical ("as-is") policy is deliberately naive: stores order up to a trailing-7-day average
times cover days; warehouses reorder from suppliers on a periodic review. Nothing is festival- or
weather-aware, which is exactly the gap the control tower closes. Perishable stock is tracked by
remaining shelf life (cohorts) and depleted FIFO, so expiry produces realistic wastage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from sutra.data_gen.entities import PERISHABLE_FAST, Entities


def take_fifo(stock: np.ndarray, qty: np.ndarray) -> np.ndarray:
    """Remove ``qty`` from cohort stock oldest-first (slot 0 = closest to expiry).

    Parameters
    ----------
    stock : (N, K, L) cohort quantities, modified in place.
    qty : (N, K) quantity requested.

    Returns
    -------
    taken : (N, K, L) quantities removed from each cohort.
    """
    cum = np.cumsum(stock, axis=2)
    prev = cum - stock
    taken = np.clip(qty[..., None] - prev, 0.0, stock)
    stock -= taken
    return taken


def age_stock(stock: np.ndarray, perishable: np.ndarray) -> np.ndarray:
    """Advance perishable cohorts by one day; return quantities that expired (N, K)."""
    expired = np.where(perishable[None, :], stock[:, :, 0], 0.0)
    shifted = np.concatenate([stock[:, :, 1:], np.zeros_like(stock[:, :, :1])], axis=2)
    stock[:] = np.where(perishable[None, :, None], shifted, stock)
    return expired


@dataclass
class SupplyResult:
    """Outputs of the supply simulation (arrays are indexed day x location x SKU)."""

    sales: np.ndarray
    lost_sales: np.ndarray
    store_on_hand: np.ndarray
    store_in_transit: np.ndarray
    store_received: np.ndarray
    store_expired: np.ndarray
    store_expiring: np.ndarray  # (D, S, K, 3): cumulative qty expiring within 1/2/3 days
    wh_on_hand: np.ndarray
    wh_on_order: np.ndarray
    wh_received: np.ndarray
    wh_expired: np.ndarray
    purchase_orders: list[dict[str, Any]] = field(default_factory=list)


def simulate_supply(
    cfg: dict[str, Any],
    ent: Entities,
    dates: pd.DatetimeIndex,
    demand: np.ndarray,
    expected: np.ndarray,
    active: np.ndarray,
    rng: np.random.Generator,
) -> SupplyResult:
    """Run the as-is replenishment policy over the whole horizon."""
    stores, skus, suppliers = ent.stores, ent.skus, ent.suppliers
    rcfg = cfg["replenishment"]
    n_d, n_s, n_k = demand.shape
    wh_ids = list(ent.warehouses["warehouse_id"])
    n_w = len(wh_ids)
    wh_of_store = stores["warehouse_id"].map({w: i for i, w in enumerate(wh_ids)}).values

    perishable = skus["is_perishable"].values.astype(bool)
    shelf = skus["shelf_life_days"].fillna(0).astype(int).values
    n_slots = int(max(shelf.max(), 2))
    fresh_slot = np.where(perishable, np.maximum(shelf - 1, 0), n_slots - 1)
    is_kg = (skus["uom"] == "kg").values
    case_pack = skus["case_pack"].values.astype(float)

    sup_idx = skus["supplier_id"].map({s: i for i, s in enumerate(suppliers["supplier_id"])}).values
    fast = skus["category"].isin(PERISHABLE_FAST).values
    lead = suppliers["base_lead_time_days"].values[sup_idx]
    lead = np.where(fast, np.minimum(lead, 2), lead).astype(int)
    on_time = suppliers["_on_time_prob"].values[sup_idx]
    mean_delay = suppliers["_mean_delay_days"].values[sup_idx]

    # Perishables: cover scales with shelf life (capped); warehouses cross-dock them with a thin buffer.
    store_cover = np.where(
        perishable,
        np.clip(0.35 * shelf, 0.6, rcfg["store_cover_days"]["perishable"]),
        rcfg["store_cover_days"]["non_perishable"],
    )
    wh_cover = np.where(perishable, 0.5, float(rcfg["warehouse_cover_days"]))
    wh_review = np.where(perishable, 1, rcfg["warehouse_review_days"]).astype(int)

    def put_fresh(stock: np.ndarray, qty: np.ndarray) -> None:
        """Add fresh stock to its full-shelf-life slot."""
        idx = np.broadcast_to(fresh_slot, qty.shape)
        np.put_along_axis(
            stock, idx[..., None], np.take_along_axis(stock, idx[..., None], 2) + qty[..., None], 2
        )

    # --- Initial state -------------------------------------------------------------------------
    exp0 = expected[:7].mean(axis=0)  # (S, K)
    store = np.zeros((n_s, n_k, n_slots))
    init_qty = np.ceil(exp0 * rcfg["initial_cover_days"]) * active
    put_fresh(store, init_qty)
    regional0 = np.zeros((n_w, n_k))
    np.add.at(regional0, wh_of_store, exp0)
    wh = np.zeros((n_w, n_k, n_slots))
    put_fresh(wh, np.ceil(regional0 * wh_cover))

    pending = np.zeros_like(store)  # shipped to stores today, arrives tomorrow
    horizon_pad = n_d + 40
    arr_recv = np.zeros((horizon_pad, n_w, n_k))
    arr_ord = np.zeros((horizon_pad, n_w, n_k))
    on_order = np.zeros((n_w, n_k))

    sales_hist = np.repeat(exp0[None], 7, axis=0)  # ring buffer of last 7 days of sales
    req_hist = np.repeat(regional0[None], 7, axis=0)

    out = SupplyResult(
        sales=np.zeros((n_d, n_s, n_k), np.float32),
        lost_sales=np.zeros((n_d, n_s, n_k), np.float32),
        store_on_hand=np.zeros((n_d, n_s, n_k), np.float32),
        store_in_transit=np.zeros((n_d, n_s, n_k), np.float32),
        store_received=np.zeros((n_d, n_s, n_k), np.float32),
        store_expired=np.zeros((n_d, n_s, n_k), np.float32),
        store_expiring=np.zeros((n_d, n_s, n_k, 3), np.float32),
        wh_on_hand=np.zeros((n_d, n_w, n_k), np.float32),
        wh_on_order=np.zeros((n_d, n_w, n_k), np.float32),
        wh_received=np.zeros((n_d, n_w, n_k), np.float32),
        wh_expired=np.zeros((n_d, n_w, n_k), np.float32),
    )
    po_seq = 0

    for t in range(n_d):
        # 1. Arrivals --------------------------------------------------------------------------
        received_store = pending.sum(axis=2)
        store += pending
        pending[:] = 0.0
        put_fresh(wh, arr_recv[t])
        on_order -= arr_ord[t]
        out.store_received[t] = received_store
        out.wh_received[t] = arr_recv[t]

        # 2. Customer sales (FIFO, censored by stock) ------------------------------------------
        sold = take_fifo(store, demand[t]).sum(axis=2)
        out.sales[t] = sold
        out.lost_sales[t] = demand[t] - sold
        sales_hist[t % 7] = sold

        # 3. Store replenishment request (order-up-to, naive trailing average) -----------------
        avg7 = np.maximum(sales_hist.mean(axis=0), 0.3) * active
        on_hand = store.sum(axis=2)
        req = np.maximum(avg7 * (store_cover + rcfg["store_lead_time_days"]) - on_hand, 0.0)
        req = np.where(is_kg[None], np.ceil(req * 2) / 2, np.ceil(req))

        # 4. Warehouse allocation (pro-rata when short) ----------------------------------------
        regional_req = np.zeros((n_w, n_k))
        np.add.at(regional_req, wh_of_store, req)
        req_hist[t % 7] = regional_req
        wh_avail = wh.sum(axis=2)
        ship_total = np.minimum(regional_req, wh_avail)
        taken = take_fifo(wh, ship_total)  # (W, K, L)
        share = np.divide(
            req,
            regional_req[wh_of_store],
            out=np.zeros_like(req),
            where=regional_req[wh_of_store] > 0,
        )
        pending += share[..., None] * taken[wh_of_store]

        # 5. Warehouse purchase orders (periodic review) ---------------------------------------
        wh_avg = req_hist.mean(axis=0)
        position = wh.sum(axis=2) + on_order
        review_today = ((t + np.arange(n_k)) % wh_review) == 0
        target = wh_avg * (wh_cover + lead)[None, :]
        need = (position < target) & review_today[None, :] & (wh_avg > 0)
        for w, k in zip(*np.nonzero(need), strict=True):
            qty = float(np.ceil((target[w, k] - position[w, k]) / case_pack[k]) * case_pack[k])
            late = rng.random() > on_time[k]
            delay = int(1 + rng.poisson(max(mean_delay[k] - 1, 0.1))) if late else 0
            if not late and rng.random() < 0.04:
                delay = -1  # occasionally early
            partial = rng.random() < (0.3 if late else 0.05)
            recv = float(np.floor(qty * (rng.uniform(0.6, 0.95) if partial else 1.0)))
            arrive = t + int(lead[k]) + delay
            if arrive <= t:
                arrive = t + 1
            po_seq += 1
            out.purchase_orders.append(
                {
                    "po_seq": po_seq,
                    "t": t,
                    "w": int(w),
                    "k": int(k),
                    "qty": qty,
                    "lead": int(lead[k]),
                    "arrive_t": arrive,
                    "recv": recv,
                    "dispatch_t": t + max(delay, 0) // 2,  # late POs are partly late at dispatch
                }
            )
            on_order[w, k] += qty
            if arrive < horizon_pad:
                arr_recv[arrive, w, k] += recv
                arr_ord[arrive, w, k] += qty

        # 6. End of day: ageing and expiry -----------------------------------------------------
        # Overnight store transfers do not lose a day of shelf life (cold-chain cross-dock).
        out.store_expired[t] = age_stock(store, perishable)
        out.wh_expired[t] = age_stock(wh, perishable)

        # 7. Snapshot ----------------------------------------------------------------------------
        out.store_on_hand[t] = store.sum(axis=2)
        out.store_in_transit[t] = pending.sum(axis=2)
        cum = np.cumsum(store[:, :, :3], axis=2) * perishable[None, :, None]
        out.store_expiring[t] = cum
        out.wh_on_hand[t] = wh.sum(axis=2)
        out.wh_on_order[t] = on_order

    return out
