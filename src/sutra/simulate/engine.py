"""Day-by-day Monte-Carlo network simulator (dark stores + regional warehouses).

Demand is drawn around the generator's *true* expected demand (``sim_truth.npz``), never around the
forecast, so a better forecast only helps if it is actually closer to reality.

Two routine replenishment policies:

* ``reorder_point`` (business as usual) mirrors the reorder-point / order-up-to policy that generated the
history: every evening each store orders ``avg7 x (cover + lead)`` minus stock from its warehouse
(rationed pro rata when the warehouse is short; arrives next morning) and warehouses reorder from
suppliers on a periodic review. Open supplier POs arrive on their promised date, or late with the
supplier's recent late probability and delay. Demand is sampled around the forecast (Gamma, same CV as
the risk engine). Perishable stock expiring in the next 3 days is consumed first (FIFO) and written off
if unsold.

Optional *actions* (from the optimiser) are layered on top: same-day transfers, warehouse top-ups,
expedited POs and markdowns. Policies are compared with common random numbers (same demand and
lateness samples), so differences are due to the decisions, not noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sutra import paths
from sutra.config import load_config
from sutra.risk.snapshot import Snapshot


@dataclass
class SimInputs:
    """Arrays indexed [store, sku] (or [warehouse, sku]) built from a snapshot."""

    stores: list[str]
    skus: list[str]
    whs: list[str]
    city: np.ndarray
    category: np.ndarray
    store_wh: np.ndarray
    on_hand: np.ndarray
    in_transit: np.ndarray
    exp_buckets: np.ndarray  # [S, K, 3] units of current stock expiring at end of day 1, 2, 3
    avg7: np.ndarray
    mu: np.ndarray  # [S, K, H] true expected demand (what actually happens, on average)
    fc: np.ndarray  # [S, K, H + cover] forecast available to the planner
    wh_stock: np.ndarray  # [W, K]
    pos: pd.DataFrame  # open POs: w, k, qty, offset, p_late, delay, po_id
    price: np.ndarray
    cost: np.ndarray
    perishable: np.ndarray
    store_cover: np.ndarray  # [K]
    wh_cover: np.ndarray
    wh_review: np.ndarray
    lead: np.ndarray  # [K] supplier lead time
    p_late: np.ndarray  # [K] supplier late probability
    delay: np.ndarray  # [K] delay when late
    horizon: int
    cv: float


def load_truth(
    as_of: pd.Timestamp, stores: list[str], skus: list[str], horizon: int
) -> np.ndarray | None:
    """True expected demand [S, K, H] for the days after ``as_of`` (None if unavailable)."""
    f = paths.artifacts_dir() / "sim_truth.npz"
    if not f.exists():
        return None
    t = np.load(f, allow_pickle=True)
    dates = pd.to_datetime(t["dates"])
    d0 = int((as_of + pd.Timedelta(days=1) - dates[0]).days)
    if d0 < 0 or d0 + horizon > len(dates):
        return None
    si = {s: i for i, s in enumerate(t["store_ids"])}
    ki = {k: i for i, k in enumerate(t["sku_ids"])}
    if any(s not in si for s in stores) or any(k not in ki for k in skus):
        return None
    e = t["expected"][d0 : d0 + horizon][:, [si[s] for s in stores]][:, :, [ki[k] for k in skus]]
    return np.transpose(e.astype(float), (1, 2, 0))


def build_inputs(
    snap: Snapshot, horizon: int = 7, truth_multiplier: np.ndarray | None = None
) -> SimInputs:
    """Vectorise a snapshot for simulation.

    ``truth_multiplier`` [S, K, H] scales the true demand (used by what-if shocks); without ground truth
    the forecast doubles as the demand mean.
    """
    rcfg = load_config("data_gen")["replenishment"]
    cv = load_config("optimiser")["risk"]["demand_cv"]
    st = snap.stores.sort_values("store_id").reset_index(drop=True)
    sk = snap.skus.sort_values("sku_id").reset_index(drop=True)
    S, K = len(st), len(sk)
    si = {s: i for i, s in enumerate(st["store_id"])}
    ki = {k: i for i, k in enumerate(sk["sku_id"])}
    whs = sorted(st["warehouse_id"].unique())
    wi = {w: i for i, w in enumerate(whs)}

    def grid(
        df: pd.DataFrame, col: str, key: str = "store_id", n: int = S, idx: dict | None = None
    ) -> np.ndarray:
        idx = idx or si
        a = np.zeros((n, K))
        d = df[df[key].isin(idx) & df["sku_id"].isin(ki)]
        a[d[key].map(idx).to_numpy(), d["sku_id"].map(ki).to_numpy()] = (
            d[col].fillna(0).to_numpy(float)
        )
        return a

    inv = snap.store_inv
    on_hand = np.maximum(grid(inv, "on_hand"), 0)
    e1, e2, e3 = grid(inv, "expiring_1d"), grid(inv, "expiring_2d"), grid(inv, "expiring_3d")
    e2, e3 = np.maximum(e2, e1), np.maximum(e3, np.maximum(e2, e1))
    e3 = np.minimum(e3, on_hand)
    e2, e1 = np.minimum(e2, e3), np.minimum(e1, np.minimum(e2, e3))
    buckets = np.stack([e1, e2 - e1, e3 - e2], axis=-1)

    hmax = int(snap.forecast["horizon_day"].max())
    f = snap.forecast[snap.forecast["store_id"].isin(si) & snap.forecast["sku_id"].isin(ki)]
    fc = np.zeros((S, K, hmax))
    np.add.at(
        fc,
        (
            f["store_id"].map(si).to_numpy(),
            f["sku_id"].map(ki).to_numpy(),
            f["horizon_day"].to_numpy(int) - 1,
        ),
        f["yhat"].to_numpy(float),
    )
    truth = load_truth(snap.as_of, list(st["store_id"]), list(sk["sku_id"]), horizon)
    mu = fc[..., :horizon].copy() if truth is None else truth
    if truth_multiplier is not None:
        mu = mu * truth_multiplier

    shelf = sk["shelf_life_days"].fillna(999).to_numpy(float)
    per = sk["is_perishable"].fillna(False).to_numpy(bool)
    store_cover = np.where(
        per,
        np.clip(0.35 * shelf, 0.6, rcfg["store_cover_days"]["perishable"]),
        rcfg["store_cover_days"]["non_perishable"],
    )

    sp = snap.supplier_perf.set_index("supplier_id")
    sup = sk["supplier_id"]
    p_late = (1 - sup.map(sp["on_time_rate"]).fillna(0.85)).to_numpy(float)
    delay = sup.map(sp["avg_delay_when_late"]).fillna(2).clip(lower=1).to_numpy(float)
    op = snap.open_pos
    lead_by_sup = (
        (pd.to_datetime(op["promised_date"]) - pd.to_datetime(op["po_date"]))
        .dt.days.groupby(op["supplier_id"])
        .median()
        if len(op)
        else pd.Series(dtype=float)
    )
    lead = sup.map(lead_by_sup).fillna(3).clip(lower=1).to_numpy(int)

    pos = op[op["warehouse_id"].isin(wi) & op["sku_id"].isin(ki)].copy()
    pos = pd.DataFrame(
        {
            "w": pos["warehouse_id"].map(wi).to_numpy(int),
            "k": pos["sku_id"].map(ki).to_numpy(int),
            "qty": pos["qty_ordered"].fillna(0).to_numpy(float),
            "offset": np.maximum(
                (pd.to_datetime(pos["promised_date"]) - snap.as_of).dt.days.to_numpy(int), 1
            ),
            "po_id": pos["po_id"].to_numpy(),
        }
    )
    pos["p_late"] = p_late[pos["k"]] if len(pos) else []
    pos["delay"] = delay[pos["k"]] if len(pos) else []

    return SimInputs(
        stores=list(st["store_id"]),
        skus=list(sk["sku_id"]),
        whs=whs,
        city=st["city"].to_numpy(),
        category=sk["category"].to_numpy(),
        store_wh=st["warehouse_id"].map(wi).to_numpy(int),
        on_hand=on_hand,
        in_transit=np.maximum(grid(inv, "in_transit"), 0),
        exp_buckets=buckets,
        avg7=grid(inv, "avg_daily_sales_7d"),
        mu=mu,
        fc=fc,
        wh_stock=np.maximum(grid(snap.wh_inv, "on_hand", "warehouse_id", len(whs), wi), 0),
        pos=pos,
        price=sk["unit_price_inr"].to_numpy(float),
        cost=sk["unit_cost_inr"].to_numpy(float),
        perishable=per,
        store_cover=store_cover,
        wh_cover=np.where(per, 0.5, float(rcfg["warehouse_cover_days"])),
        wh_review=np.where(per, 1, rcfg["warehouse_review_days"]).astype(int),
        lead=lead,
        p_late=p_late,
        delay=delay,
        horizon=horizon,
        cv=cv,
    )


def _forecast_target(inp: SimInputs, t: int, cover: np.ndarray) -> np.ndarray:
    """Forecast demand over ``cover`` days starting tomorrow (day t+1), fractional days allowed. [S, K]"""
    H = inp.fc.shape[-1]
    out = np.zeros(inp.fc.shape[:2])
    for k_days in range(int(np.ceil(cover.max())) + 1):
        day = min(t + 1 + k_days, H - 1)
        frac = np.clip(cover - k_days, 0, 1)
        out += inp.fc[..., day] * frac[None, :]
    return out


def simulate(
    inp: SimInputs,
    actions: list[dict[str, Any]] | None = None,
    n_samples: int = 40,
    seed: int = 7,
    policy: str = "reorder_point",
    safety_z: float = 0.5,
) -> dict[str, Any]:
    """Run the simulation; returns expected KPIs (means over samples) and per-sample totals.

    ``policy``: ``reorder_point`` (BAU, trailing sales) or ``forecast`` (Sutra, forward-looking).
    """
    if policy not in ("reorder_point", "forecast"):
        raise ValueError(policy)
    costs = load_config("optimiser")["costs"]
    cons = load_config("optimiser")["constraints"]
    rng = np.random.default_rng(seed)
    N, (S, K), H, Wn = n_samples, inp.on_hand.shape, inp.horizon, len(inp.whs)
    si, ki = {s: i for i, s in enumerate(inp.stores)}, {k: i for i, k in enumerate(inp.skus)}

    # Common random numbers: demand and lateness depend only on the seed.
    mu = inp.mu
    var = np.maximum(mu, 1e-9) + (inp.cv * mu) ** 2
    shape = np.where(mu > 0, mu**2 / var, 1.0)
    scale = np.where(mu > 0, var / np.maximum(mu, 1e-9), 0.0)
    demand = rng.gamma(np.broadcast_to(shape, (N, S, K, H)), np.broadcast_to(scale, (N, S, K, H)))
    u_po = rng.random((N, len(inp.pos)))
    u_new = rng.random((N, H, Wn, K))

    pos = inp.pos.copy()
    pad = H + 30
    # ----- actions
    stock = np.broadcast_to(inp.on_hand + inp.in_transit, (N, S, K)).copy()
    buckets = np.broadcast_to(inp.exp_buckets, (N, S, K, 3)).copy()
    wh = np.broadcast_to(inp.wh_stock, (N, Wn, K)).copy()
    arrive_store = np.zeros((N, S, K, pad))
    action_cost, md_units, md_cost = 0.0, 0.0, 0.0
    for a in actions or []:
        k = ki.get(a["sku_id"])
        if k is None:
            continue
        action_cost += float(a.get("cost_inr", 0.0))
        u = float(a["units"])
        if a["type"] == "transfer":
            i, j = si[a["from"]], si[a["to"]]
            mv = np.minimum(
                u, np.maximum(stock[:, i, k] - buckets[:, i, k].sum(-1), 0)
            )  # fresh stock only
            stock[:, i, k] -= mv
            stock[:, j, k] += mv
        elif a["type"] == "warehouse_replenishment":
            j = si[a["to"]]
            w = inp.store_wh[j]
            mv = np.minimum(u, wh[:, w, k])
            wh[:, w, k] -= mv
            arrive_store[:, j, k, 1] += mv  # lands on day 2
        elif a["type"] == "expedite_po":
            m = (pos["po_id"] == a.get("po_id")) & (pos["k"] == k)
            if not m.any():
                m = pos["k"] == k
            if m.any():
                r = pos[m].iloc[0]
                take = min(u, float(r["qty"]))
                pos.loc[r.name, "qty"] = r["qty"] - take
                pos.loc[len(pos) + 10_000] = {
                    "w": r["w"],
                    "k": k,
                    "qty": take,
                    "po_id": f"{r['po_id']}-EXP",
                    "offset": max(int(r["offset"]) - int(cons["expedite_days_saved"]), 1),
                    "p_late": 0.0,
                    "delay": 0.0,
                }
                u_po = np.concatenate([u_po, np.ones((N, 1))], axis=1)
        elif a["type"] == "markdown":
            i = si[a["at"]]
            left = np.full(N, u)
            for b in range(3):
                take = np.minimum(left, buckets[:, i, k, b])
                buckets[:, i, k, b] -= take
                stock[:, i, k] -= take
                left -= take
            sold = u - left
            md_units += float(sold.mean())
            md_cost += float(sold.mean()) * costs["markdown_discount_pct"] * inp.price[k]

    # ----- supplier arrivals (sampled lateness)
    arrive_wh = np.zeros((N, Wn, K, pad))
    if len(pos):
        pos = pos.reset_index(drop=True)
        late = u_po[:, : len(pos)] < pos["p_late"].to_numpy()[None, :]
        day = (pos["offset"].to_numpy()[None, :] - 1) + late * np.round(pos["delay"].to_numpy())[
            None, :
        ]
        day = np.clip(day, 0, pad - 1).astype(int)
        for n in range(N):
            np.add.at(
                arrive_wh[n],
                (pos["w"].to_numpy(), pos["k"].to_numpy(), day[n]),
                pos["qty"].to_numpy(),
            )

    avg7 = np.broadcast_to(inp.avg7, (N, S, K)).copy()
    obs_dem = np.zeros((N, S, K))
    obs_fc = np.zeros((N, S, K))
    sold_t = np.zeros((N, S, K))
    lost_t = np.zeros((N, S, K))
    waste_t = np.zeros((N, S, K))
    dem_t = np.zeros((N, S, K))
    daily_fill = []
    wh_onehot = np.zeros((Wn, S))
    wh_onehot[inp.store_wh, np.arange(S)] = 1
    for t in range(H):
        stock += arrive_store[..., t]
        wh += arrive_wh[..., t]
        d = demand[..., t]
        sales = np.minimum(stock, d)
        stock -= sales
        left = sales.copy()
        for b in range(3):  # FIFO: expiring buckets sell first
            take = np.minimum(left, buckets[..., b])
            buckets[..., b] -= take
            left -= take
        if t < 3:
            w_ = np.minimum(buckets[..., t], stock)
            stock -= w_
            waste_t += w_
            buckets[..., t] = 0
        sold_t += sales
        lost_t += d - sales
        dem_t += d
        daily_fill.append(float((sales.sum((1, 2)) / np.maximum(d.sum((1, 2)), 1e-9)).mean()))
        avg7 = (avg7 * 6 + sales) / 7
        # Evening: stores order up to target from their warehouse (rationed), arriving tomorrow.
        if policy == "reorder_point":
            req = np.maximum(avg7 * (inp.store_cover + 1)[None, None, :] - stock, 0)
        else:
            # Observed demand (quick-commerce apps log searches that hit an out-of-stock as demand).
            obs_dem += d
            obs_fc += inp.fc[..., t]
            bias = np.clip((obs_dem + 5) / (obs_fc + 5), 0.6, 1.8)
            tgt = _forecast_target(inp, t, inp.store_cover + 1)[None] * bias
            safety = safety_z * np.sqrt(np.maximum(tgt, 0) + (inp.cv * tgt) ** 2)
            req = np.maximum(tgt + safety - stock, 0)
        tot = np.einsum("ws,nsk->nwk", wh_onehot, req)
        ratio = np.where(tot > 0, np.minimum(1.0, wh / np.maximum(tot, 1e-9)), 0.0)
        alloc = req * ratio[:, inp.store_wh, :]
        wh -= np.einsum("ws,nsk->nwk", wh_onehot, alloc)
        if t + 1 < pad:
            arrive_store[..., t + 1] += alloc
        # Warehouses reorder on review days (arrives after supplier lead time, maybe late).
        review = (t % inp.wh_review) == 0
        if policy == "reorder_point":
            wh_avg = np.einsum("ws,nsk->nwk", wh_onehot, avg7)
        else:
            nxt = inp.fc[..., min(t + 1, inp.fc.shape[-1] - 1) : min(t + 8, inp.fc.shape[-1])].mean(
                -1
            )
            wh_avg = np.einsum("ws,nsk->nwk", wh_onehot, nxt[None] * bias)
        pipeline = arrive_wh[..., t + 1 :].sum(-1)
        target = wh_avg * (inp.wh_cover + inp.lead)[None, None, :]
        order = np.where(review[None, None, :], np.maximum(target - wh - pipeline, 0), 0)
        late = u_new[:, t] < inp.p_late[None, None, :]
        due = np.clip(
            t + inp.lead[None, None, :] + late * np.round(inp.delay)[None, None, :], 0, pad - 1
        ).astype(int)
        n_i, w_i, k_i = np.nonzero(order)
        np.add.at(arrive_wh, (n_i, w_i, k_i, due[n_i, w_i, k_i]), order[n_i, w_i, k_i])

    so_unit = (inp.price - inp.cost) + costs["stockout_goodwill_pct_of_price"] * inp.price
    w_unit = inp.cost + costs["wastage_disposal_inr_per_unit"]
    stockout_cost = (lost_t * so_unit).sum((1, 2))
    waste_cost = (waste_t * w_unit).sum((1, 2))
    total = stockout_cost + waste_cost + action_cost + md_cost

    def fill_by(groups: np.ndarray, axis: int) -> dict[str, float]:
        out = {}
        for g in sorted(set(groups)):
            m = groups == g
            dd = dem_t.take(np.where(m)[0], axis=axis).sum()
            ll = lost_t.take(np.where(m)[0], axis=axis).sum()
            out[str(g)] = float(100 * (1 - ll / max(dd, 1e-9)))
        return out

    return {
        "demand_units": float(dem_t.sum((1, 2)).mean()),
        "lost_units": float(lost_t.sum((1, 2)).mean()),
        "fill_rate_pct": float(100 * (1 - lost_t.sum() / max(dem_t.sum(), 1e-9))),
        "stockout_cost_inr": float(stockout_cost.mean()),
        "lost_sales_inr": float((lost_t * inp.price).sum((1, 2)).mean()),
        "waste_units": float(waste_t.sum((1, 2)).mean()),
        "waste_cost_inr": float(waste_cost.mean()),
        "action_cost_inr": float(action_cost),
        "markdown_units": md_units,
        "markdown_cost_inr": md_cost,
        "total_cost_inr": float(total.mean()),
        "total_cost_p10_p90_inr": [
            float(np.percentile(total, 10)),
            float(np.percentile(total, 90)),
        ],
        "daily_fill_rate_pct": [round(100 * x, 2) for x in daily_fill],
        "fill_by_city_pct": fill_by(inp.city, 1),
        "fill_by_category_pct": fill_by(inp.category, 2),
        "_total_by_sample": total,
    }
