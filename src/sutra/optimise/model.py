"""OR-Tools MIP that proposes supply actions for one SKU across a cluster of dark stores.

Two-stage stochastic programme over five demand scenarios (forecast deciles); two periods: P1 = tomorrow (only same-day intra-city transfers can help), P2 = the rest of the risk
window (warehouse top-ups and expedited POs land). Decisions:

* ``x[i,j]``  inter-store transfer i -> j (same city), with a fixed trip cost (binary ``y``)
* ``r[i]``    unscheduled warehouse -> store replenishment, fixed trip cost (binary ``z``)
* ``e``       expedite part of an open PO into the window (fixed + premium, binary ``u``)
* ``m[i]``    markdown of near-expiry units (perishables)

Objective: minimise stockout cost + wastage cost + action costs, subject to donor safety stock,
shelf-life (no transfer of nearly expired stock; no top-up beyond what sells before expiry),
store capacity, warehouse availability and lead times.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp

# (key, action set, constraint overrides, title, trade-off note)
OPTION_SPECS: list[tuple[str, set[str], dict[str, Any], str, str]] = [
    (
        "combined",
        {"transfer", "replenish", "expedite", "markdown"},
        {},
        "Optimal combined plan",
        "Lowest total expected cost across all levers.",
    ),
    (
        "transfer",
        {"transfer"},
        {},
        "Rebalance stock from nearby dark stores (same day)",
        "Fastest fix; donors keep a 1-day safety buffer.",
    ),
    (
        "transfer_lean",
        {"transfer"},
        {"donor_safety_days": 0.25},
        "Aggressive rebalance (donors keep 6 hours of cover)",
        "Fixes more today but raises stockout risk at donor stores.",
    ),
    (
        "replenish",
        {"replenish"},
        {},
        "Unscheduled top-up from the regional warehouse (next day)",
        "Lands tomorrow; uses shared warehouse stock.",
    ),
    (
        "replenish_lean",
        {"replenish"},
        {"replenish_share": 0.5},
        "Partial warehouse top-up (half the optimal quantity)",
        "Cheaper and keeps warehouse stock for other stores; accepts more stockout risk.",
    ),
    (
        "expedite",
        {"replenish", "expedite"},
        {},
        "Expedite the supplier PO and top up stores",
        "Pays an expedite premium to land stock inside the window.",
    ),
    (
        "markdown",
        {"markdown"},
        {},
        "Mark down near-expiry stock by 30%",
        "Converts likely wastage into discounted sales.",
    ),
    (
        "markdown_transfer",
        {"markdown", "transfer"},
        {},
        "Move near-expiry stock to faster-selling stores, mark down the rest",
        "Saves margin where another store will sell the stock in time.",
    ),
]
SCENARIO_Z = np.array([-1.2816, -0.5244, 0.0, 0.5244, 1.2816])  # deciles 10/30/50/70/90


@dataclass
class Cluster:
    """Inputs for one SKU across a set of stores (arrays indexed by store)."""

    sku_id: str
    sku_name: str
    store_ids: list[str]
    store_names: list[str]
    cities: list[str]
    on_hand: np.ndarray
    in_transit: np.ndarray
    expiring_1d: np.ndarray
    expiring_window: np.ndarray
    d1: np.ndarray
    d2: np.ndarray
    free_capacity: np.ndarray
    wh_available: float
    open_po_qty: float
    price: float
    unit_cost: float
    shelf_life_days: float | None
    window_days: int
    focus_store: str | None = None
    demand_cv: float = 0.35
    bau_inflow: np.ndarray | None = None  # business-as-usual replenishment landing in P2
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def bau(self) -> np.ndarray:
        return (
            np.zeros(len(self.store_ids))
            if self.bau_inflow is None
            else np.asarray(self.bau_inflow, float)
        )

    @property
    def n(self) -> int:
        return len(self.store_ids)

    @property
    def perishable(self) -> bool:
        return self.shelf_life_days is not None and not np.isnan(self.shelf_life_days)

    def scenarios(self) -> list[tuple[float, np.ndarray, np.ndarray]]:
        """Equally weighted demand scenarios (forecast uncertainty), as (weight, d1, d2)."""
        out = []
        for z in SCENARIO_Z:

            def q(mu: np.ndarray, z: float = z) -> np.ndarray:
                sd = np.sqrt(np.maximum(mu, 0) + (self.demand_cv * mu) ** 2)
                return np.maximum(mu + z * sd, 0.0)

            out.append((1.0 / len(SCENARIO_Z), q(self.d1), q(self.d2)))
        return out


def _costs(c: Cluster, costs: dict[str, Any]) -> tuple[float, float]:
    stockout = (c.price - c.unit_cost) + costs["stockout_goodwill_pct_of_price"] * c.price
    waste = c.unit_cost + costs["wastage_disposal_inr_per_unit"]
    return stockout, waste


def evaluate_plan(c: Cluster, plan: dict[str, Any], costs: dict[str, Any]) -> dict[str, np.ndarray]:
    """Expected outcome (lost units, waste, demand) of a plan over the demand scenarios."""
    n = c.n
    x = np.asarray(plan.get("x", np.zeros((n, n))))
    r = np.asarray(plan.get("r", np.zeros(n)))
    m = np.asarray(plan.get("m", np.zeros(n)))
    lost, waste, demand = np.zeros(n), np.zeros(n), np.zeros(n)
    flow = x.sum(axis=0) - x.sum(axis=1)
    for wgt, d1, d2 in c.scenarios():
        a1 = np.maximum(c.on_hand, 0) + c.in_transit + flow
        s1 = np.maximum(d1 - a1, 0)
        a2 = a1 - (d1 - s1) + r + c.bau
        s2 = np.maximum(d2 - a2, 0)
        sold = (d1 - s1) + (d2 - s2)
        w = (
            np.maximum(c.expiring_window + np.maximum(flow, 0) - np.maximum(-flow, 0) - sold - m, 0)
            if c.perishable
            else 0
        )
        lost += wgt * (s1 + s2)
        waste += wgt * w
        demand += wgt * (d1 + d2)
    return {"lost": lost, "waste": waste, "demand": demand}


def solve(
    c: Cluster,
    costs: dict[str, Any],
    cons: dict[str, Any],
    actions: set[str],
    time_limit_s: float = 5.0,
    replenish_cap: np.ndarray | None = None,
) -> dict[str, Any]:
    """Two-stage stochastic MIP restricted to an action set; minimises expected total cost."""
    solver = pywraplp.Solver.CreateSolver("SCIP")
    solver.SetTimeLimit(int(time_limit_s * 1000))
    n = c.n
    inf = solver.infinity()
    c_so, c_w = _costs(c, costs)
    scen = c.scenarios()
    daily = (c.d1 + c.d2) / max(c.window_days, 1)
    big_m = float(
        max(
            1.0,
            (c.on_hand.clip(min=0).sum() + c.wh_available + c.open_po_qty + 2 * (c.d1 + c.d2).sum())
            * 2,
        )
    )
    f = c.store_ids.index(c.focus_store) if c.focus_store in c.store_ids else None
    same_city = [
        [i != j and c.cities[i] == c.cities[j] and (f is None or f in (i, j)) for j in range(n)]
        for i in range(n)
    ]
    touch = [
        f is None or i == f for i in range(n)
    ]  # store-level actions limited to the alerting store

    x = {
        (i, j): solver.NumVar(0, inf, f"x_{i}_{j}")
        for i in range(n)
        for j in range(n)
        if same_city[i][j] and "transfer" in actions
    }
    y = {k: solver.BoolVar(f"y_{k[0]}_{k[1]}") for k in x}
    r_ub = [
        (float(replenish_cap[i]) if replenish_cap is not None else inf)
        if ("replenish" in actions and touch[i])
        else 0.0
        for i in range(n)
    ]
    r = [solver.NumVar(0, r_ub[i], f"r_{i}") for i in range(n)]
    z = [solver.BoolVar(f"z_{i}") for i in range(n)]
    m_ok = "markdown" in actions and c.perishable
    m = [
        solver.NumVar(0, float(c.expiring_window[i]) if (m_ok and touch[i]) else 0.0, f"m_{i}")
        for i in range(n)
    ]
    e = solver.NumVar(0, c.open_po_qty if "expedite" in actions else 0.0, "e")
    u = solver.BoolVar("u")

    def out_of(i: int):
        return solver.Sum([x[i, j] for j in range(n) if (i, j) in x])

    def into(j: int):
        return solver.Sum([x[i, j] for i in range(n) if (i, j) in x])

    for k in x:
        solver.Add(x[k] <= big_m * y[k])
    for i in range(n):
        oh = max(float(c.on_hand[i]), 0.0)
        surplus = max(
            0.0, oh + c.in_transit[i] - c.d1[i] - c.d2[i] - cons["donor_safety_days"] * daily[i]
        )
        movable = oh - (
            float(c.expiring_1d[i]) if c.perishable else 0.0
        )  # shelf life: no nearly-expired stock moves
        solver.Add(out_of(i) <= max(0.0, min(surplus, movable)))
        solver.Add(r[i] <= big_m * z[i])
        solver.Add(into(i) + r[i] <= float(c.free_capacity[i]))  # receiving-store capacity
        if c.perishable and "replenish" in actions:  # never top up beyond what sells before expiry
            sellable = float(daily[i] * min(c.shelf_life_days, c.window_days))
            solver.Add(
                r[i]
                <= max(
                    0.0, sellable + float(c.d1[i]) - oh - float(c.in_transit[i]) - float(c.bau[i])
                )
            )
        solver.Add(m[i] <= costs["markdown_max_uplift_pct_of_demand"] * float(c.d1[i] + c.d2[i]))
    solver.Add(solver.Sum(r) <= float(c.wh_available) + e)
    solver.Add(e <= big_m * u)

    expected = []
    for k, (wgt, d1, d2) in enumerate(scen):
        for i in range(n):
            s1 = solver.NumVar(0, float(d1[i]), f"s1_{k}_{i}")
            s2 = solver.NumVar(0, float(d2[i]), f"s2_{k}_{i}")
            a1 = max(float(c.on_hand[i]), 0.0) + float(c.in_transit[i]) + into(i) - out_of(i)
            solver.Add(s1 >= float(d1[i]) - a1)
            solver.Add(s2 >= float(d2[i]) - (a1 - float(d1[i]) + s1) - r[i] - float(c.bau[i]))
            term = c_so * (s1 + s2)
            if c.perishable:
                w = solver.NumVar(0, inf, f"w_{k}_{i}")
                sold = float(d1[i] + d2[i]) - s1 - s2
                # Transfers ship the oldest movable stock; received perishables are treated as near-expiry.
                solver.Add(w >= float(c.expiring_window[i]) + into(i) - out_of(i) - sold - m[i])
                term = term + c_w * w
            expected.append(wgt * term)

    obj = solver.Sum(
        expected
        + [costs["transfer_trip_inr"] * y[k] + costs["transfer_inr_per_unit"] * x[k] for k in x]
        + [costs["wh_trip_inr"] * z[i] + costs["wh_inr_per_unit"] * r[i] for i in range(n)]
        + [costs["markdown_discount_pct"] * c.price * m[i] for i in range(n)]
        + [
            costs["expedite_fixed_inr"] * u
            + costs["expedite_premium_pct_of_cost"] * c.unit_cost * e
        ]
    )
    solver.Minimize(obj)
    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError(f"optimiser failed with status {status}")

    xv = np.zeros((n, n))
    for (i, j), var in x.items():
        xv[i, j] = round(var.solution_value(), 1)
    plan = {
        "x": xv,
        "r": np.array([round(v.solution_value(), 1) for v in r]),
        "m": np.array([round(v.solution_value(), 1) for v in m]),
        "e": round(e.solution_value(), 1),
    }
    plan["action_cost_inr"] = action_cost(c, plan, costs)
    plan["status"] = "optimal" if status == pywraplp.Solver.OPTIMAL else "feasible"
    return plan


def action_cost(c: Cluster, plan: dict[str, Any], costs: dict[str, Any]) -> float:
    """Cash cost of executing a plan (trips, handling, markdown, expedite)."""
    x, r, m, e = (
        np.asarray(plan["x"]),
        np.asarray(plan["r"]),
        np.asarray(plan["m"]),
        float(plan.get("e", 0)),
    )
    return float(
        sum(
            costs["transfer_trip_inr"] + costs["transfer_inr_per_unit"] * q
            for q in x.ravel()
            if q > 0
        )
        + sum(costs["wh_trip_inr"] + costs["wh_inr_per_unit"] * q for q in r if q > 0)
        + costs["markdown_discount_pct"] * c.price * m.sum()
        + (
            costs["expedite_fixed_inr"] + costs["expedite_premium_pct_of_cost"] * c.unit_cost * e
            if e > 0
            else 0.0
        )
    )


def _describe_actions(c: Cluster, plan: dict[str, Any]) -> list[dict[str, Any]]:
    acts: list[dict[str, Any]] = []
    x, r, m = np.asarray(plan["x"]), np.asarray(plan["r"]), np.asarray(plan["m"])
    for i in range(c.n):
        for j in range(c.n):
            if x[i, j] > 0:
                acts.append(
                    {
                        "type": "transfer",
                        "from": c.store_ids[i],
                        "to": c.store_ids[j],
                        "units": float(x[i, j]),
                        "text": f"Move {x[i, j]:g} units from {c.store_names[i]} to {c.store_names[j]} today",
                    }
                )
    for i in range(c.n):
        if r[i] > 0:
            acts.append(
                {
                    "type": "warehouse_replenishment",
                    "to": c.store_ids[i],
                    "units": float(r[i]),
                    "text": f"Send {r[i]:g} units from the regional warehouse to {c.store_names[i]} (lands day 2, on top of the routine replenishment)",
                }
            )
    if plan["e"] > 0:
        acts.append(
            {
                "type": "expedite_po",
                "po_id": c.meta.get("po_id"),
                "units": float(plan["e"]),
                "text": f"Expedite {plan['e']:g} units on PO {c.meta.get('po_id') or ''} with the supplier",
            }
        )
    for i in range(c.n):
        if m[i] > 0:
            acts.append(
                {
                    "type": "markdown",
                    "at": c.store_ids[i],
                    "units": float(m[i]),
                    "text": f"Mark down {m[i]:g} near-expiry units at {c.store_names[i]} by 30%",
                }
            )
    return acts


def propose_options(
    c: Cluster, costs: dict[str, Any], cons: dict[str, Any], max_options: int = 3
) -> dict[str, Any]:
    """Solve under several action sets / policies and return up to ``max_options`` distinct ranked options."""
    c_so, c_w = _costs(c, costs)
    base = evaluate_plan(c, {}, costs)
    base_loss = float(c_so * base["lost"].sum() + c_w * base["waste"].sum())
    focus = c.store_ids.index(c.focus_store) if c.focus_store in c.store_ids else None

    def fill(out: dict[str, np.ndarray], idx: int | None) -> float:
        dem = out["demand"] if idx is None else out["demand"][[idx]]
        ls = out["lost"] if idx is None else out["lost"][[idx]]
        return float(100 * (1 - ls.sum() / dem.sum())) if dem.sum() > 0 else 100.0

    options: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    full_r: np.ndarray | None = None
    for key, acts, override, title, note in OPTION_SPECS:
        if ("markdown" in acts and not c.perishable) or (
            "expedite" in acts and c.open_po_qty <= 0 and key == "expedite"
        ):
            continue
        cap = None
        if "replenish_share" in override:
            if full_r is None or full_r.sum() <= 0:
                continue
            cap = full_r * override["replenish_share"]
        plan = solve(c, costs, {**cons, **override}, acts, replenish_cap=cap)
        if key == "replenish":
            full_r = plan["r"]
        out = evaluate_plan(c, plan, costs)
        loss = float(c_so * out["lost"].sum() + c_w * out["waste"].sum())
        actions = _describe_actions(c, plan)
        sig = tuple(
            sorted(
                (a["type"], a.get("from"), a.get("to"), a.get("at"), round(a["units"]))
                for a in actions
            )
        )
        if not actions or sig in seen:
            continue
        seen.add(sig)
        avoided = base_loss - loss
        options.append(
            {
                "option_key": key,
                "title": title,
                "trade_off": note,
                "actions": actions,
                "action_cost_inr": round(plan["action_cost_inr"], 0),
                "loss_avoided_inr": round(avoided, 0),
                "net_benefit_inr": round(avoided - plan["action_cost_inr"], 0),
                "stockout_units_avoided": round(float(base["lost"].sum() - out["lost"].sum()), 1),
                "waste_units_avoided": round(float(base["waste"].sum() - out["waste"].sum()), 1),
                "units_saved": round(
                    float(
                        base["lost"].sum()
                        - out["lost"].sum()
                        + base["waste"].sum()
                        - out["waste"].sum()
                    ),
                    1,
                ),
                "fill_rate_before_pct": round(fill(base, focus), 1),
                "fill_rate_after_pct": round(fill(out, focus), 1),
                "cluster_fill_rate_before_pct": round(fill(base, None), 1),
                "cluster_fill_rate_after_pct": round(fill(out, None), 1),
                "plan": {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in plan.items()
                },
            }
        )
    options = [o for o in options if o["net_benefit_inr"] > 0]
    options.sort(key=lambda o: -o["net_benefit_inr"])
    for rank, o in enumerate(options[:max_options], 1):
        o["rank"] = rank
    return {
        "sku_id": c.sku_id,
        "sku_name": c.sku_name,
        "stores": c.store_ids,
        "focus_store": c.focus_store,
        "do_nothing_loss_inr": round(base_loss, 0),
        "do_nothing_lost_units": round(float(base["lost"].sum()), 1),
        "do_nothing_waste_units": round(float(base["waste"].sum()), 1),
        "window_demand_units": round(float(base["demand"].sum()), 1),
        "options": options[:max_options],
    }


def cluster_from_snapshot(
    snap: Any,
    sku_id: str,
    *,
    city: str | None = None,
    warehouse_id: str | None = None,
    window_days: int = 3,
    focus_store: str | None = None,
    po_id: str | None = None,
    wh_delay: bool = False,
    demand_cv: float = 0.35,
) -> Cluster:
    """Build a cluster for one SKU: the stores of a city (or of a warehouse) plus warehouse stock.

    For a city cluster the warehouse's stock is shared pro-rata to the city's share of regional demand.
    With ``wh_delay`` (supplier-delay alerts) the open PO is assumed late: it does not land in the window
    unless expedited.
    """
    st = snap.stores if city is None else snap.stores[snap.stores["city"] == city]
    if warehouse_id is not None:
        st = st[st["warehouse_id"] == warehouse_id]
    wh = warehouse_id or st["warehouse_id"].iloc[0]
    sku = snap.skus.set_index("sku_id").loc[sku_id]
    dem = snap.demand(window_days)
    dem = dem[dem["sku_id"] == sku_id].set_index("store_id")
    inv = snap.store_inv[snap.store_inv["sku_id"] == sku_id].set_index("store_id")
    ids = [s for s in st["store_id"] if s in inv.index and s in dem.index]
    st = st.set_index("store_id").loc[ids]
    cap_col = "ambient_free" if sku["storage_type"] == "ambient" else "chilled_free"

    ws = snap.wh_supply(window_days)
    ws = ws[(ws["warehouse_id"] == wh) & (ws["sku_id"] == sku_id)]
    w = ws.iloc[0] if not ws.empty else None
    share = 1.0
    if city is not None:
        region_stores = snap.stores[snap.stores["warehouse_id"] == wh]["store_id"]
        all_dem = snap.demand(window_days)
        all_dem = all_dem[(all_dem["sku_id"] == sku_id) & all_dem["store_id"].isin(region_stores)]
        share = float(
            dem.loc[ids, f"cum_d{window_days}"].sum()
            / max(all_dem[f"cum_d{window_days}"].sum(), 1e-6)
        )
    pos = snap.open_pos[(snap.open_pos["sku_id"] == sku_id) & (snap.open_pos["warehouse_id"] == wh)]
    if po_id:
        pos = pos[pos["po_id"] == po_id]
    p_on_time = float(w["on_time_rate"]) if w is not None else 0.85
    due_qty = float(
        pos.loc[
            pd.to_datetime(pos["promised_date"]) <= snap.as_of + pd.Timedelta(days=window_days - 1),
            "qty_ordered",
        ].sum()
    )
    wh_supply = share * (float(w["supply"]) if w is not None else 0.0)
    # Expediting makes the part of the PO that would otherwise arrive late land inside the window.
    open_po_qty = (1 - p_on_time) * float(pos["qty_ordered"].sum()) if wh_delay else 0.0
    if not wh_delay:
        open_po_qty = float(pos["qty_ordered"].sum()) - due_qty
    req = snap.bau_requests(window_days).set_index(["store_id", "sku_id"])["bau_request"]
    bau_req = np.array([float(req.get((s, sku_id), 0.0)) for s in ids])
    # Routine replenishment is served first from the (city share of) expected warehouse supply, pro rata.
    ratio = min(1.0, wh_supply / bau_req.sum()) if bau_req.sum() > 0 else 0.0
    bau = bau_req * ratio

    shelf = sku["shelf_life_days"]
    return Cluster(
        sku_id=sku_id,
        sku_name=str(sku["sku_name"]),
        store_ids=ids,
        store_names=list(st["store_name"]),
        cities=list(st["city"]),
        on_hand=inv.loc[ids, "on_hand"].to_numpy(float),
        in_transit=inv.loc[ids, "in_transit"].fillna(0).to_numpy(float),
        expiring_1d=inv.loc[ids, "expiring_1d"].to_numpy(float),
        expiring_window=inv.loc[ids, f"expiring_{min(window_days, 3)}d"].to_numpy(float),
        d1=dem.loc[ids, "d1"].to_numpy(float),
        d2=(dem.loc[ids, f"cum_d{window_days}"] - dem.loc[ids, "d1"]).to_numpy(float),
        free_capacity=st[cap_col].to_numpy(float),
        wh_available=max(wh_supply - float(bau.sum()), 0.0),
        bau_inflow=bau,
        open_po_qty=open_po_qty,
        price=float(sku["unit_price_inr"]),
        unit_cost=float(sku["unit_cost_inr"]),
        shelf_life_days=None if pd.isna(shelf) else float(shelf),
        window_days=window_days,
        focus_store=focus_store,
        demand_cv=demand_cv,
        meta={
            "po_id": po_id or (pos["po_id"].iloc[0] if not pos.empty else None),
            "warehouse_id": wh,
            "city": city,
        },
    )


def options_for_alert(
    snap: Any, alert: pd.Series | dict[str, Any], cfg: dict[str, Any]
) -> dict[str, Any]:
    """Ranked options (top 3) for one alert from the risk engine."""
    a = dict(alert)
    T = cfg["risk"]["window_days"]
    cv = cfg["risk"]["demand_cv"]
    if a["alert_type"] == "supplier_delay":
        c = cluster_from_snapshot(
            snap,
            a["sku_id"],
            warehouse_id=a["location_id"],
            window_days=T,
            po_id=a.get("po_id"),
            wh_delay=True,
            demand_cv=cv,
        )
    else:
        c = cluster_from_snapshot(
            snap,
            a["sku_id"],
            city=a["city"],
            window_days=T,
            focus_store=a["store_id"],
            demand_cv=cv,
        )
    res = propose_options(c, cfg["costs"], cfg["constraints"])
    res["alert_id"] = a.get("alert_id")
    return res
