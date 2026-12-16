"""Phase 5: risk engine maths and optimiser constraints."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sutra.config import load_config
from sutra.optimise.model import Cluster, evaluate_plan, propose_options, solve
from sutra.risk.engine import expected_shortfall, stockout_risk, wastage_risk
from sutra.risk.snapshot import Snapshot

CFG = load_config("optimiser")
COSTS, CONS = CFG["costs"], CFG["constraints"]
ALL = {"transfer", "replenish", "expedite", "markdown"}


def _cluster(**kw) -> Cluster:
    base = dict(
        sku_id="K1",
        sku_name="Milk",
        store_ids=["A", "B", "C"],
        store_names=["A", "B", "C"],
        cities=["Delhi", "Delhi", "Mumbai"],
        on_hand=np.array([2.0, 80.0, 90.0]),
        in_transit=np.zeros(3),
        expiring_1d=np.zeros(3),
        expiring_window=np.zeros(3),
        d1=np.array([20.0, 10.0, 10.0]),
        d2=np.array([40.0, 20.0, 20.0]),
        free_capacity=np.array([500.0, 500.0, 500.0]),
        wh_available=1000.0,
        open_po_qty=0.0,
        price=60.0,
        unit_cost=45.0,
        shelf_life_days=None,
        window_days=3,
    )
    base.update(kw)
    return Cluster(**base)


def _flow(plan):
    return np.asarray(plan["x"])


def test_expected_shortfall_matches_monte_carlo() -> None:
    rng = np.random.default_rng(0)
    d = rng.normal(50, 10, 400_000)
    mc = np.maximum(d - 45, 0).mean()
    assert expected_shortfall(np.array([50.0]), np.array([10.0]), np.array([45.0]))[
        0
    ] == pytest.approx(mc, rel=0.01)


def test_transfers_respect_donor_surplus_and_city() -> None:
    c = _cluster(wh_available=0.0)
    plan = solve(c, COSTS, CONS, {"transfer"})
    x = _flow(plan)
    daily_b = (10 + 20) / 3
    surplus_b = 80 - 30 - CONS["donor_safety_days"] * daily_b
    assert x[1, 0] > 0 and x[1, 0] <= surplus_b + 1e-6
    assert x[2, 0] == 0 and x[0, 2] == 0  # Mumbai store never trades with Delhi


def test_warehouse_and_capacity_limits() -> None:
    c = _cluster(wh_available=15.0, free_capacity=np.array([500.0, 500.0, 500.0]))
    plan = solve(c, COSTS, CONS, {"replenish"})
    assert np.sum(plan["r"]) <= 15.0 + 1e-6
    c2 = _cluster(free_capacity=np.array([12.0, 500.0, 500.0]))
    plan2 = solve(c2, COSTS, CONS, ALL)
    assert plan2["r"][0] + _flow(plan2)[:, 0].sum() <= 12.0 + 1e-6


def test_shelf_life_caps_top_up_and_blocks_expiring_transfers() -> None:
    c = _cluster(
        shelf_life_days=2.0,
        on_hand=np.array([0.0, 80.0, 0.0]),
        expiring_1d=np.array([0.0, 60.0, 0.0]),
    )
    plan = solve(c, COSTS, CONS, ALL)
    daily_a = (20 + 40) / 3
    assert plan["r"][0] <= daily_a * 2 + 20 + 1e-6  # never more than sells before expiry
    assert _flow(plan)[1, 0] <= 80 - 60 + 1e-6  # nearly-expired units do not move


def test_no_action_when_well_stocked() -> None:
    c = _cluster(on_hand=np.array([500.0, 500.0, 500.0]), free_capacity=np.array([1000.0] * 3))
    res = propose_options(c, COSTS, CONS)
    assert res["options"] == []


def test_markdown_bounded_by_expiring_stock() -> None:
    c = _cluster(
        shelf_life_days=3.0,
        on_hand=np.array([100.0, 0.0, 0.0]),
        expiring_window=np.array([90.0, 0.0, 0.0]),
        d1=np.array([5.0, 0.1, 0.1]),
        d2=np.array([10.0, 0.1, 0.1]),
        wh_available=0.0,
        focus_store="A",
    )
    plan = solve(c, COSTS, CONS, {"markdown"})
    assert 0 < plan["m"][0] <= 90.0
    assert plan["m"][0] <= COSTS["markdown_max_uplift_pct_of_demand"] * 15.0 + 1e-6


def test_focus_restricts_actions_to_alerting_store() -> None:
    c = _cluster(focus_store="A", on_hand=np.array([2.0, 80.0, 0.0]), cities=["Delhi"] * 3)
    plan = solve(c, COSTS, CONS, ALL)
    x = _flow(plan)
    assert x[1, 2] == 0 and x[2, 1] == 0
    assert plan["r"][1] == 0 and plan["r"][2] == 0


def test_options_ranked_and_improve_outcome() -> None:
    c = _cluster(focus_store="A", wh_available=200.0)
    res = propose_options(c, COSTS, CONS)
    nets = [o["net_benefit_inr"] for o in res["options"]]
    assert nets == sorted(nets, reverse=True) and len(nets) >= 2
    best = res["options"][0]
    assert best["fill_rate_after_pct"] > best["fill_rate_before_pct"]
    assert best["action_cost_inr"] > 0 and best["units_saved"] > 0
    base = evaluate_plan(c, {}, COSTS)
    after = evaluate_plan(c, best["plan"], COSTS)
    assert after["lost"].sum() < base["lost"].sum()


def _snapshot() -> Snapshot:
    stores = pd.DataFrame(
        {
            "store_id": ["A", "B"],
            "store_name": ["A", "B"],
            "city": ["Delhi"] * 2,
            "warehouse_id": ["W"] * 2,
            "ambient_free": [500, 500],
            "chilled_free": [500, 500],
        }
    )
    skus = pd.DataFrame(
        {
            "sku_id": ["K1"],
            "sku_name": ["Milk"],
            "category": ["dairy"],
            "unit_price_inr": [60.0],
            "unit_cost_inr": [45.0],
            "is_perishable": [True],
            "shelf_life_days": [3],
            "storage_type": ["chilled"],
            "supplier_id": ["SUP-X"],
        }
    )
    inv = pd.DataFrame(
        {
            "store_id": ["A", "B"],
            "sku_id": ["K1"] * 2,
            "on_hand": [3.0, 200.0],
            "in_transit": [0.0, 0.0],
            "expiring_1d": [0.0, 120.0],
            "expiring_2d": [0.0, 160.0],
            "expiring_3d": [0.0, 200.0],
            "avg_daily_sales_7d": [20.0, 20.0],
        }
    )
    fc = pd.DataFrame(
        [
            {"store_id": s, "sku_id": "K1", "date_day": None, "horizon_day": h, "yhat": 20.0}
            for s in ["A", "B"]
            for h in range(1, 15)
        ]
    )
    wh = pd.DataFrame(
        {"warehouse_id": ["W"], "sku_id": ["K1"], "on_hand": [0.0], "on_order": [0.0]}
    )
    pos = pd.DataFrame(
        columns=[
            "shipment_id",
            "po_id",
            "supplier_id",
            "warehouse_id",
            "sku_id",
            "po_date",
            "promised_date",
            "qty_ordered",
            "qty_shipped",
            "unit_cost_inr",
        ]
    )
    perf = pd.DataFrame(
        {
            "supplier_id": ["SUP-X"],
            "on_time_rate": [0.9],
            "avg_delay_when_late": [1.0],
            "n_shipments": [10],
        }
    )
    return Snapshot(pd.Timestamp("2025-10-12"), stores, skus, inv, wh, fc, pos, perf)


def test_risk_engine_flags_stockout_and_wastage() -> None:
    cfg = {**CFG["risk"], "goodwill": 0.3, "disposal": 2.0}
    snap = _snapshot()
    so = stockout_risk(snap, cfg)
    assert list(so["store_id"]) == ["A"]
    assert so["days_to_event"].iloc[0] == 1 and so["probability"].iloc[0] > 0.9
    wa = wastage_risk(snap, cfg)
    assert list(wa["store_id"]) == ["B"]
    assert wa["expected_waste_units"].iloc[0] > 50
