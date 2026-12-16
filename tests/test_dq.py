"""Phase 3: data-quality agent checks, remediation policy, trust score and evaluation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sutra.dq import checks as C
from sutra.dq.agent import DQAgent, trust_score
from sutra.dq.evaluate import evaluate


def _ctx() -> C.DQContext:
    return C.DQContext(
        store_ids={"S1", "S2"},
        warehouse_ids={"W1"},
        sku_uom={"K1": "kg", "K2": "unit"},
        sku_store_median={("S1", "K1"): 5.0, ("S1", "K2"): 10.0},
    )


def _batch(rows: list[dict]) -> pd.DataFrame:
    base = {
        "order_date": "2025-01-10",
        "store_id": "S1",
        "sku_id": "K2",
        "quantity": 10.0,
        "unit": "unit",
        "unit_price_inr": 50.0,
        "_ingested_at": pd.Timestamp("2025-01-11 02:00"),
        "_batch_id": "orders_20250111",
    }
    return pd.DataFrame([{**base, "order_line_id": f"L{i}", **r} for i, r in enumerate(rows)])


def test_each_issue_detected() -> None:
    df = _batch(
        [
            {},  # clean
            {"store_id": None},
            {"sku_id": "K999"},
            {"quantity": -3.0},
            {"order_date": "2026-01-10"},
            {"order_date": "2025-01-03"},  # 8 days late
            {"sku_id": "K1", "quantity": 4000.0, "unit": "g", "order_date": "2025-01-09"},
            {"sku_id": "K1", "quantity": 5000.0, "unit": "kg", "store_id": "S1"},  # silent grams
            {"store_id": "S9"},
        ]
    )
    m = C.order_checks(df, _ctx())
    flagged = {
        k: list(df.loc[v, "order_line_id"])
        for k, v in m.items()
        if not k.startswith("_") and v.any()
    }
    assert flagged == {
        "null_store_id": ["L1"],
        "unknown_sku": ["L2"],
        "negative_quantity": ["L3"],
        "future_date": ["L4"],
        "late_arriving": ["L5"],
        "unit_mismatch": ["L6", "L7"],
        "unknown_store": ["L8"],
    }


def test_duplicates_exact_and_rekeyed() -> None:
    ctx = _ctx()
    first = _batch([{}])
    ctx.seen_order_keys.update(first["order_line_id"])
    ctx.seen_order_content.update(C.order_content_keys(first))
    second = _batch([{}, {}])  # L0 again (same id) and L1 (new id, same store/SKU/date)
    m = C.order_checks(second, ctx)
    assert m["duplicate_order"].tolist() == [True, True]
    assert m["_rekeyed_duplicate"].tolist() == [False, True]


def test_quarantined_row_does_not_poison_duplicate_state() -> None:
    agent = DQAgent(_ctx())
    future = _batch([{"order_date": "2025-02-01"}])  # future-dated: quarantined
    agent.process_batch(future, "orders")
    genuine = _batch([{"order_line_id": "X", "order_date": "2025-02-01"}])
    genuine["_ingested_at"] = pd.Timestamp("2025-02-02 02:00")
    res = agent.process_batch(genuine, "orders")
    assert res.profile["issue_counts"]["duplicate_order"] == 0


def test_policy_safe_fixes_only() -> None:
    df = _batch([{"sku_id": "K1", "quantity": 4000.0, "unit": "g"}, {"quantity": -1.0}, {}])
    df.loc[2, "order_line_id"] = "L0"  # exact duplicate of row 0
    m = C.order_checks(df, _ctx())
    clean, quarantined = C.apply_order_fixes(df, m)
    assert clean["order_line_id"].tolist() == ["L0"]
    assert clean["quantity"].iloc[0] == pytest.approx(4.0) and clean["unit"].iloc[0] == "kg"
    assert quarantined["order_line_id"].tolist() == ["L1"]
    assert C.POLICY["negative_quantity"] == C.Action.QUARANTINE
    assert C.POLICY["duplicate_order"] == C.Action.AUTO_FIX


def test_schema_validation_catches_structure() -> None:
    bad = _batch([{}]).drop(columns=["unit_price_inr"])
    assert C.validate_schema(bad, C.ORDERS_SCHEMA)
    assert C.validate_schema(_batch([{}]), C.ORDERS_SCHEMA) == []


def test_trust_score_bounds() -> None:
    perfect, _ = trust_score({})
    assert perfect == 100.0
    worst, dims = trust_score(
        {d: 1.0 for d in ["uniqueness", "completeness", "validity", "timeliness", "consistency"]}
    )
    assert worst == 0.0 and all(v == 0 for v in dims.values())
    mid, _ = trust_score({"validity": 0.02})
    assert 0 < mid < 100


def test_agent_on_sample_meets_quality_bar(sample_dir: Path) -> None:
    from sutra.dq.run import load_bronze

    frames = load_bronze(sample_dir / "raw")
    agent = DQAgent.from_raw(sample_dir / "raw", frames["orders"])
    report = agent.run(frames)
    ev = evaluate(report["issue_log"], sample_dir / "dq_ground_truth.json").set_index("issue_type")
    assert ev.loc["OVERALL (micro)", "recall"] >= 0.98
    assert ev.loc["OVERALL (micro)", "precision"] >= 0.95
    assert report["trust_score_post_remediation"] > report["trust_score_raw"]
