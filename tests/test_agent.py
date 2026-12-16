"""Phase 6: SQL guardrail, approval gate and approval-gated LangGraph flow."""

from __future__ import annotations

import pandas as pd
import pytest

from sutra.agent import graph as graph_mod
from sutra.agent.llm import MockBrain
from sutra.agent.sql_guard import UnsafeSQLError, validate
from sutra.fmt import indian_grouping, inr
from sutra.store.db import ApprovalRequired, Store

# ---------------------------------------------------------------- SQL guardrail
SAFE = [
    "select * from gold.dim_sku",
    "with t as (select city, sum(units_sold) u from gold.fct_daily_demand group by 1) select * from t",
    "select s.city, count(*) from gold.v_risk_alerts a join gold.dim_store s using (store_id) group by 1",
]
UNSAFE = [
    "drop table gold.dim_sku",
    "delete from gold.dim_sku",
    "update gold.dim_sku set unit_price_inr = 0",
    "insert into gold.dim_sku select * from gold.dim_sku",
    "create table gold.x as select 1",
    "select * from silver.silver_orders",
    "select * from bronze.orders",
    "select * from dim_sku",
    "select * from main.gold.dim_sku",
    "select * from read_csv('secrets.csv')",
    "select * from read_parquet('data/raw/**/*.parquet')",
    "select getenv('ANTHROPIC_API_KEY')",
    "select 1; drop table gold.dim_sku",
    "attach 'other.db'",
    "copy gold.dim_sku to 'out.csv'",
    "pragma database_list",
    "install httpfs",
    "",
]


@pytest.mark.parametrize("sql", SAFE)
def test_guard_allows_gold_selects(sql: str) -> None:
    g = validate(sql)
    assert "LIMIT" in g.sql.upper()
    assert all(t.startswith("gold.") for t in g.tables)


@pytest.mark.parametrize("sql", UNSAFE)
def test_guard_blocks_unsafe(sql: str) -> None:
    with pytest.raises(UnsafeSQLError):
        validate(sql)


def test_mock_nl_to_sql_is_always_guard_safe() -> None:
    brain = MockBrain()
    for q in [
        "Which stores in Mumbai will stock out of milk this weekend?",
        "worst supplier",
        "fill rate by city",
        "dairy wastage",
        "sweets forecast in Delhi",
        "festival coming up in Kolkata",
        "top sales in Chennai",
        "hello",
    ]:
        validate(brain.nl_to_sql(q))


# ---------------------------------------------------------------- approval gate
def _store(tmp_path) -> Store:
    s = Store(tmp_path / "ops.sqlite")
    s.upsert_alert(
        {
            "alert_id": "AL-1",
            "as_of_date": "2025-10-12",
            "alert_type": "stockout",
            "severity": "high",
            "location_id": "DS-1",
            "sku_id": "K1",
        }
    )
    opts = {
        "options": [
            {
                "rank": 1,
                "title": "t",
                "actions": [{"type": "transfer", "units": 5}],
                "net_benefit_inr": 10,
            }
        ]
    }
    s.save_recommendation("AL-1", {}, opts, "explanation", "mock", "RUN")
    return s


def test_no_execution_without_approval(tmp_path) -> None:
    s = _store(tmp_path)
    with pytest.raises(ApprovalRequired):
        s.execute_action("AL-1", "AP-DOES-NOT-EXIST")
    assert s.get_alert("AL-1")["actions"] == []
    assert any(r["step"] == "execute_blocked" for r in s.audit_trail("AL-1"))


def test_rejection_cannot_be_executed_and_needs_reason(tmp_path) -> None:
    s = _store(tmp_path)
    with pytest.raises(ValueError):
        s.record_decision("AL-1", "reject", "Priya (ops)")
    ap = s.record_decision("AL-1", "reject", "Priya (ops)", reason="already handled")
    with pytest.raises(ApprovalRequired):
        s.execute_action("AL-1", ap)
    assert s.get_alert("AL-1")["status"] == "rejected"


def test_agent_cannot_approve_itself(tmp_path) -> None:
    s = _store(tmp_path)
    for who in ("agent", "LLM", "system", ""):
        with pytest.raises(ApprovalRequired):
            s.record_decision("AL-1", "approve", who, option_rank=1)


def test_approval_executes_once_and_only_listed_options(tmp_path) -> None:
    s = _store(tmp_path)
    with pytest.raises(ValueError):
        s.record_decision("AL-1", "approve", "Priya (ops)", option_rank=7)
    ap = s.record_decision("AL-1", "approve", "Priya (ops)", option_rank=1)
    s.execute_action("AL-1", ap)
    with pytest.raises(ApprovalRequired):
        s.execute_action("AL-1", ap)
    a = s.get_alert("AL-1")
    assert (
        a["status"] == "executed"
        and len(a["actions"]) == 1
        and a["actions"][0]["status"] == "simulated_executed"
    )


def test_audit_log_is_append_only(tmp_path) -> None:
    import sqlite3

    s = _store(tmp_path)
    s.audit("x")
    with s.conn() as c, pytest.raises(sqlite3.DatabaseError):
        c.execute("delete from audit_log")


# ---------------------------------------------------------------- graph flow (tools stubbed)
ALERT = {
    "alert_id": "AL-G",
    "as_of_date": "2025-10-12",
    "alert_type": "stockout",
    "severity": "high",
    "location_id": "DS-1",
    "store_id": "DS-1",
    "store_name": "Test Store",
    "sku_id": "K1",
    "sku_name": "Milk",
    "city": "Delhi",
    "probability": 0.9,
    "days_to_event": 1,
    "forecast_units": 100,
    "available_units": 10,
    "value_at_risk_inr": 5000.0,
}
OPTIONS = {
    "do_nothing_loss_inr": 5000,
    "options": [
        {
            "rank": 1,
            "title": "Rebalance",
            "actions": [{"type": "transfer", "units": 40, "text": "Move 40"}],
            "action_cost_inr": 240,
            "loss_avoided_inr": 3000,
            "net_benefit_inr": 2760,
            "units_saved": 40,
            "fill_rate_before_pct": 10,
            "fill_rate_after_pct": 60,
        },
        {
            "rank": 2,
            "title": "Top up",
            "actions": [{"type": "warehouse_replenishment", "units": 30, "text": "Send 30"}],
            "action_cost_inr": 480,
            "loss_avoided_inr": 2000,
            "net_benefit_inr": 1520,
            "units_saved": 30,
            "fill_rate_before_pct": 10,
            "fill_rate_after_pct": 45,
        },
    ],
}


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setattr(graph_mod.tools, "load_alerts", lambda **kw: [dict(ALERT)])
    monkeypatch.setattr(
        graph_mod.tools, "diagnose", lambda a: {"drivers": [], "evidence": {"sales_last_7d": 300}}
    )
    monkeypatch.setattr(graph_mod.tools, "generate_options", lambda a: OPTIONS)
    monkeypatch.setenv("SUTRA_LLM_PROVIDER", "mock")
    return graph_mod.ControlTowerAgent(Store(tmp_path / "ops.sqlite"), str(tmp_path / "cp.sqlite"))


def test_graph_pauses_at_approval_gate(agent) -> None:
    r = agent.triage("AL-G")
    assert r["status"] == "awaiting_approval" and r["graph_next"] == ["await_human_approval"]
    assert r["actions"] == [] and r["approvals"] == []
    steps = [x["step"] for x in agent.store.audit_trail("AL-G")][::-1]
    assert steps == [
        "detect_alerts",
        "diagnose",
        "generate_options",
        "explain",
        "await_human_approval",
    ]
    assert "Nothing happens until you approve" in r["recommendation"]["explanation"]
    # re-running triage must not advance past the gate
    assert agent.triage("AL-G")["actions"] == []


def test_graph_approve_executes_chosen_option(agent) -> None:
    agent.triage("AL-G")
    r = agent.decide("AL-G", "approve", "Priya (ops)", option_rank=2)
    assert (
        r["status"] == "executed" and r["actions"][0]["option_rank"] == 2 and r["graph_next"] == []
    )
    with pytest.raises(ApprovalRequired):
        agent.decide("AL-G", "approve", "Priya (ops)", option_rank=1)


def test_graph_reject_records_reason(agent) -> None:
    agent.triage("AL-G")
    r = agent.decide("AL-G", "reject", "Priya (ops)", reason="Festival stock arriving tonight")
    assert r["status"] == "rejected" and r["actions"] == []
    assert r["approvals"][0]["reason"] == "Festival stock arriving tonight"


def test_decide_requires_paused_alert(agent) -> None:
    with pytest.raises(ApprovalRequired):
        agent.decide("AL-G", "approve", "Priya (ops)", option_rank=1)


def test_mock_answer_and_inr_format() -> None:
    assert indian_grouping(12345678) == "1,23,45,678"
    assert inr(450000) == "₹4.5 lakh" and inr(23_400_000) == "₹2.34 crore" and inr(999) == "₹999"
    df = pd.DataFrame(
        {
            "supplier_name": ["X"],
            "otif_rate": [0.5],
            "on_time_rate": [0.6],
            "avg_delay_days": [1.2],
            "shipments": [9],
        }
    )
    assert "Worst supplier: X" in MockBrain().answer("q", df, "")
