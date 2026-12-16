"""LangGraph control-tower agent.

detect_alerts -> diagnose -> generate_options -> explain -> await_human_approval
    -> approve (write action log, simulated execution) | reject (record reason) | monitor (nothing to do)

``await_human_approval`` calls ``interrupt()``: the graph pauses, its state is checkpointed to SQLite
(one thread per alert) and it only continues when a human decision is supplied with
``Command(resume=...)``. Execution additionally goes through ``Store.execute_action``, which refuses to
act without a stored approval - two independent gates.
"""

from __future__ import annotations

import logging
import sqlite3
import uuid
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from sutra import paths
from sutra.agent import tools
from sutra.agent.llm import get_brain
from sutra.store.db import ApprovalRequired, Store

log = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    """State carried through the graph for one alert."""

    run_id: str
    alert_id: str
    alert: dict[str, Any]
    diagnosis: dict[str, Any]
    options: dict[str, Any]
    explanation: str
    model_used: str
    decision: dict[str, Any]
    outcome: dict[str, Any]


class ControlTowerAgent:
    """Builds and runs the approval-gated graph."""

    def __init__(self, store: Store | None = None, checkpoint_path: str | None = None) -> None:
        self.store = store or Store()
        self.brain = get_brain()
        cp = checkpoint_path or str(paths.data_dir() / "agent_checkpoints.sqlite")
        self._cp_conn = sqlite3.connect(cp, check_same_thread=False)
        self.graph = self._build().compile(checkpointer=SqliteSaver(self._cp_conn))

    # ------------------------------------------------------------------ nodes
    def _audit(
        self,
        s: AgentState,
        step: str,
        inputs: Any = None,
        outputs: Any = None,
        model: str | None = None,
    ) -> None:
        self.store.audit(
            step,
            run_id=s.get("run_id"),
            alert_id=s.get("alert_id"),
            inputs=inputs,
            outputs=outputs,
            model_used=model,
        )

    def detect_alerts(self, s: AgentState) -> AgentState:
        found = tools.load_alerts(alert_ids=[s["alert_id"]])
        if not found:
            raise KeyError(f"Alert {s['alert_id']} not in risk register; run `make risk` first.")
        alert = found[0]
        self.store.upsert_alert(alert)
        self._audit(
            s,
            "detect_alerts",
            {"alert_id": s["alert_id"]},
            {
                k: alert.get(k)
                for k in (
                    "alert_type",
                    "severity",
                    "location_id",
                    "sku_id",
                    "probability",
                    "value_at_risk_inr",
                )
            },
        )
        return {"alert": alert}

    def diagnose(self, s: AgentState) -> AgentState:
        d = tools.diagnose(s["alert"])
        self._audit(
            s,
            "diagnose",
            {"alert_id": s["alert_id"]},
            {
                "evidence": d["evidence"],
                "top_drivers": [(x["description"], x["impact_pct"]) for x in d["drivers"][:4]],
            },
        )
        return {"diagnosis": d}

    def generate_options(self, s: AgentState) -> AgentState:
        o = tools.generate_options(s["alert"])
        self._audit(
            s,
            "generate_options",
            {"alert_id": s["alert_id"]},
            {
                "do_nothing_loss_inr": o["do_nothing_loss_inr"],
                "options": [
                    {
                        k: x[k]
                        for k in (
                            "rank",
                            "title",
                            "action_cost_inr",
                            "net_benefit_inr",
                            "units_saved",
                        )
                    }
                    for x in o["options"]
                ],
            },
        )
        return {"options": o}

    def explain(self, s: AgentState) -> AgentState:
        text = self.brain.explain_alert(s["alert"], s["diagnosis"], s["options"])
        self.store.save_recommendation(
            s["alert_id"], s["diagnosis"], s["options"], text, self.brain.name, s["run_id"]
        )
        self._audit(
            s, "explain", {"alert_id": s["alert_id"]}, {"explanation": text}, model=self.brain.name
        )
        return {"explanation": text, "model_used": self.brain.name}

    def await_human_approval(self, s: AgentState) -> AgentState:
        if not s["options"]["options"]:
            self.store.set_status(s["alert_id"], "monitor")
            self._audit(
                s,
                "await_human_approval",
                outputs={"status": "monitor", "reason": "no cost-effective option"},
            )
            return {"decision": {"decision": "none"}}
        self.store.set_status(s["alert_id"], "awaiting_approval")
        self._audit(
            s,
            "await_human_approval",
            outputs={"status": "awaiting_approval", "options": len(s["options"]["options"])},
        )
        decision = interrupt(
            {
                "alert_id": s["alert_id"],
                "explanation": s["explanation"],
                "options": [
                    {k: o[k] for k in ("rank", "title", "net_benefit_inr")}
                    for o in s["options"]["options"]
                ],
            }
        )
        return {"decision": decision}

    def approve(self, s: AgentState) -> AgentState:
        d = s["decision"]
        approval_id = self.store.record_decision(
            s["alert_id"],
            "approve",
            d["approver"],
            option_rank=int(d["option_rank"]),
            reason=d.get("reason"),
        )
        action_id = self.store.execute_action(s["alert_id"], approval_id, run_id=s.get("run_id"))
        return {
            "outcome": {"status": "executed", "approval_id": approval_id, "action_id": action_id}
        }

    def reject(self, s: AgentState) -> AgentState:
        d = s["decision"]
        approval_id = self.store.record_decision(
            s["alert_id"], "reject", d["approver"], reason=d.get("reason")
        )
        self._audit(s, "reject", inputs=d, outputs={"approval_id": approval_id})
        return {
            "outcome": {"status": "rejected", "approval_id": approval_id, "reason": d.get("reason")}
        }

    @staticmethod
    def _route(s: AgentState) -> Literal["approve", "reject", "__end__"]:
        d = (s.get("decision") or {}).get("decision")
        if d == "approve":
            return "approve"
        if d == "reject":
            return "reject"
        return END

    def _build(self) -> StateGraph:
        g = StateGraph(AgentState)
        for name in (
            "detect_alerts",
            "diagnose",
            "generate_options",
            "explain",
            "await_human_approval",
            "approve",
            "reject",
        ):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "detect_alerts")
        g.add_edge("detect_alerts", "diagnose")
        g.add_edge("diagnose", "generate_options")
        g.add_edge("generate_options", "explain")
        g.add_edge("explain", "await_human_approval")
        g.add_conditional_edges(
            "await_human_approval",
            self._route,
            {"approve": "approve", "reject": "reject", END: END},
        )
        g.add_edge("approve", END)
        g.add_edge("reject", END)
        return g

    # ------------------------------------------------------------------ public API
    @staticmethod
    def _cfg(alert_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": alert_id}}

    def triage(self, alert_id: str, run_id: str | None = None) -> dict[str, Any]:
        """Run the graph for one alert until it pauses for human approval (or finishes)."""
        run_id = run_id or "RUN-" + uuid.uuid4().hex[:8].upper()
        snap = self.graph.get_state(self._cfg(alert_id))
        if snap.next:  # already paused at the approval gate
            return self.status(alert_id)
        self.graph.invoke({"run_id": run_id, "alert_id": alert_id}, self._cfg(alert_id))
        return self.status(alert_id)

    def triage_top(self, top_n: int = 10, as_of: str | None = None) -> list[dict[str, Any]]:
        """Triage the highest-priority alerts in one run."""
        run_id = "RUN-" + uuid.uuid4().hex[:8].upper()
        self.store.audit(
            "run_started",
            run_id=run_id,
            inputs={"top_n": top_n, "as_of": as_of},
            model_used=self.brain.name,
        )
        out = [
            self.triage(a["alert_id"], run_id) for a in tools.load_alerts(as_of=as_of, top_n=top_n)
        ]
        self.store.audit("run_finished", run_id=run_id, outputs={"alerts": len(out)})
        return out

    def decide(
        self,
        alert_id: str,
        decision: str,
        approver: str,
        option_rank: int | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Resume a paused alert with a human decision ('approve' + option_rank, or 'reject' + reason)."""
        if decision not in ("approve", "reject"):
            raise ValueError("decision must be 'approve' or 'reject'")
        snap = self.graph.get_state(self._cfg(alert_id))
        if "await_human_approval" not in (snap.next or ()):
            raise ApprovalRequired(f"Alert {alert_id} is not waiting for approval.")
        self.graph.invoke(
            Command(
                resume={
                    "decision": decision,
                    "approver": approver,
                    "option_rank": option_rank,
                    "reason": reason,
                }
            ),
            self._cfg(alert_id),
        )
        return self.status(alert_id)

    def status(self, alert_id: str) -> dict[str, Any]:
        """Stored alert, recommendation, decisions and actions, plus graph position."""
        a = self.store.get_alert(alert_id) or {"alert_id": alert_id}
        a["graph_next"] = list(self.graph.get_state(self._cfg(alert_id)).next or [])
        return a
