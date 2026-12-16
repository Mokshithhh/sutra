"""Phase 7: what-if shocks and the day-by-day simulator (synthetic network, no warehouse needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sutra.risk.snapshot import Snapshot
from sutra.simulate import engine
from sutra.simulate.whatif import apply_shocks, truth_multiplier

H = 7


def _snap(on_hand: float = 40.0) -> Snapshot:
    stores = pd.DataFrame(
        {
            "store_id": ["A", "B", "C"],
            "store_name": ["A", "B", "C"],
            "city": ["Delhi", "Delhi", "Mumbai"],
            "warehouse_id": ["W"] * 3,
            "ambient_free": [999] * 3,
            "chilled_free": [999] * 3,
        }
    )
    skus = pd.DataFrame(
        {
            "sku_id": ["K1", "K2"],
            "sku_name": ["Milk", "Atta"],
            "category": ["dairy", "staples"],
            "unit_price_inr": [60.0, 300.0],
            "unit_cost_inr": [45.0, 240.0],
            "is_perishable": [True, False],
            "shelf_life_days": [3.0, None],
            "storage_type": ["chilled", "ambient"],
            "supplier_id": ["SUP-D", "SUP-A"],
            "supplier_name": ["Deccan Dairy", "Annapurna"],
        }
    )
    inv = pd.DataFrame(
        [
            {
                "store_id": s,
                "sku_id": k,
                "on_hand": on_hand,
                "in_transit": 0.0,
                "expiring_1d": 0.0,
                "expiring_2d": 0.0,
                "expiring_3d": 0.0,
                "avg_daily_sales_7d": 20.0,
            }
            for s in ["A", "B", "C"]
            for k in ["K1", "K2"]
        ]
    )
    wh = pd.DataFrame(
        {
            "warehouse_id": ["W", "W"],
            "sku_id": ["K1", "K2"],
            "on_hand": [2000.0, 2000.0],
            "on_order": [0.0, 0.0],
        }
    )
    fc = pd.DataFrame(
        [
            {"store_id": s, "sku_id": k, "date_day": None, "horizon_day": h, "yhat": 20.0}
            for s in ["A", "B", "C"]
            for k in ["K1", "K2"]
            for h in range(1, 15)
        ]
    )
    pos = pd.DataFrame(
        {
            "shipment_id": ["S1"],
            "po_id": ["PO1"],
            "supplier_id": ["SUP-D"],
            "warehouse_id": ["W"],
            "sku_id": ["K1"],
            "po_date": [pd.Timestamp("2025-10-10")],
            "promised_date": [pd.Timestamp("2025-10-14")],
            "qty_ordered": [500.0],
            "qty_shipped": [500.0],
            "unit_cost_inr": [45.0],
        }
    )
    perf = pd.DataFrame(
        {
            "supplier_id": ["SUP-D", "SUP-A"],
            "on_time_rate": [0.9, 0.95],
            "avg_delay_when_late": [1.0, 1.0],
            "n_shipments": [20, 20],
        }
    )
    return Snapshot(pd.Timestamp("2025-10-12"), stores, skus, inv, wh, fc, pos, perf)


@pytest.fixture(autouse=True)
def _no_truth(monkeypatch):
    monkeypatch.setattr(
        engine, "load_truth", lambda *a, **k: None
    )  # demand mean = forecast in these tests


def test_demand_shock_hits_only_filtered_rows_and_does_not_mutate_input() -> None:
    base = _snap()
    s = apply_shocks(
        base, [{"type": "demand", "pct": 50, "cities": ["Delhi"], "categories": ["dairy"]}]
    )
    f = s.forecast.set_index(["store_id", "sku_id", "horizon_day"])["yhat"]
    assert f[("A", "K1", 1)] == pytest.approx(30) and f[("B", "K1", 5)] == pytest.approx(30)
    assert f[("C", "K1", 1)] == 20 and f[("A", "K2", 1)] == 20
    assert (base.forecast["yhat"] == 20).all()


def test_supplier_delay_makes_lateness_certain() -> None:
    s = apply_shocks(_snap(), [{"type": "supplier_delay", "supplier": "Deccan", "days": 3}])
    r = s.supplier_perf.set_index("supplier_id").loc["SUP-D"]
    assert r["on_time_rate"] == 0 and r["avg_delay_when_late"] == 3
    assert s.supplier_perf.set_index("supplier_id").loc["SUP-A", "on_time_rate"] == 0.95
    with pytest.raises(ValueError):
        apply_shocks(_snap(), [{"type": "supplier_delay", "supplier": "Nobody", "days": 3}])


def test_store_closure_moves_retained_demand_to_same_city() -> None:
    s = apply_shocks(
        _snap(), [{"type": "store_closure", "store_id": "A", "days": 2, "retained_pct": 70}]
    )
    f = s.forecast.set_index(["store_id", "sku_id", "horizon_day"])["yhat"]
    assert f[("A", "K1", 1)] == 0 and f[("A", "K1", 3)] == 20
    assert f[("B", "K1", 1)] == pytest.approx(20 + 14)  # 70% of A's demand, one Delhi peer
    assert f[("C", "K1", 1)] == 20  # other city untouched


def test_warehouse_loss_and_truth_multiplier() -> None:
    base = _snap()
    s = apply_shocks(
        base, [{"type": "warehouse_loss", "warehouse_id": "W", "pct": 50, "categories": ["dairy"]}]
    )
    w = s.wh_inv.set_index("sku_id")["on_hand"]
    assert w["K1"] == 1000 and w["K2"] == 2000
    d = apply_shocks(base, [{"type": "demand", "pct": 20}])
    m = truth_multiplier(base, d, H)
    assert m.shape == (3, 2, H) and np.allclose(m, 1.2)


def test_common_random_numbers_and_no_op_actions() -> None:
    inp = engine.build_inputs(_snap(), H)
    a = engine.simulate(inp, None, n_samples=10, seed=3)
    b = engine.simulate(inp, None, n_samples=10, seed=3)
    c = engine.simulate(inp, [], n_samples=10, seed=3)
    assert a["total_cost_inr"] == b["total_cost_inr"] == c["total_cost_inr"]
    assert np.array_equal(a["_total_by_sample"], b["_total_by_sample"])
    assert 0 <= a["fill_rate_pct"] <= 100 and len(a["daily_fill_rate_pct"]) == H


def test_forecast_policy_beats_reorder_point_under_surge() -> None:
    base = _snap(on_hand=30.0)
    surged = apply_shocks(base, [{"type": "demand", "pct": 60}])
    inp = engine.build_inputs(surged, H)
    rop = engine.simulate(inp, None, n_samples=20, policy="reorder_point")
    fc = engine.simulate(inp, None, n_samples=20, policy="forecast")
    assert fc["fill_rate_pct"] > rop["fill_rate_pct"] + 0.5
    assert fc["stockout_cost_inr"] < rop["stockout_cost_inr"]
    with pytest.raises(ValueError):
        engine.simulate(inp, None, policy="magic")


def test_actions_move_stock_and_charge_cost() -> None:
    inp = engine.build_inputs(_snap(on_hand=5.0), H)
    inp.on_hand[2, 1] = 300.0  # store C holds plenty of K2 to donate
    base = engine.simulate(inp, None, n_samples=10)
    acts = [
        {
            "type": "warehouse_replenishment",
            "to": "A",
            "sku_id": "K2",
            "units": 60,
            "cost_inr": 510.0,
        },
        {"type": "transfer", "from": "C", "to": "A", "sku_id": "K2", "units": 50, "cost_inr": 0.0},
    ]
    after = engine.simulate(inp, acts, n_samples=10)
    assert after["action_cost_inr"] == 510.0
    assert after["lost_units"] < base["lost_units"]
