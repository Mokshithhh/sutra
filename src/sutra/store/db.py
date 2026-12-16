"""SQLite operational store.

The approval gate lives here: ``execute_action`` refuses to run unless an ``approve`` record exists for
exactly that alert and option. Every agent step is appended to ``audit_log`` (append-only).
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sutra import paths

SCHEMA = """
create table if not exists alerts (
    alert_id text primary key,
    as_of_date text not null,
    alert_type text not null,
    severity text,
    location_id text,
    sku_id text,
    status text not null default 'open',   -- open | awaiting_approval | approved | rejected | executed
    payload text not null,
    created_at text not null,
    updated_at text not null
);
create table if not exists recommendations (
    alert_id text primary key references alerts(alert_id),
    diagnosis text,
    options text not null,
    explanation text,
    model_used text,
    run_id text,
    created_at text not null
);
create table if not exists approvals (
    approval_id text primary key,
    alert_id text not null references alerts(alert_id),
    option_rank integer,
    decision text not null check (decision in ('approve', 'reject')),
    approver text not null,
    reason text,
    decided_at text not null
);
create table if not exists action_log (
    action_id text primary key,
    alert_id text not null references alerts(alert_id),
    approval_id text not null references approvals(approval_id),
    option_rank integer not null,
    actions text not null,
    status text not null,                  -- simulated_executed
    executed_at text not null
);
create table if not exists audit_log (
    audit_id integer primary key autoincrement,
    ts text not null,
    run_id text,
    step text not null,
    actor text not null,
    alert_id text,
    inputs text,
    outputs text,
    model_used text
);
create trigger if not exists audit_no_update before update on audit_log
begin select raise(abort, 'audit_log is append-only'); end;
create trigger if not exists audit_no_delete before delete on audit_log
begin select raise(abort, 'audit_log is append-only'); end;
"""


class ApprovalRequired(PermissionError):
    """Raised when an action is attempted without a matching human approval."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=str)


def store_path() -> Path:
    """Location of the SQLite store (alongside the warehouse)."""
    return paths.data_dir() / "sutra_ops.sqlite"


class Store:
    """Thin data-access layer over the operational SQLite database."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or store_path())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()

    # ------------------------------------------------------------------ audit
    def audit(
        self,
        step: str,
        *,
        run_id: str | None = None,
        actor: str = "agent",
        alert_id: str | None = None,
        inputs: Any = None,
        outputs: Any = None,
        model_used: str | None = None,
    ) -> None:
        """Append one audit record."""
        with self.conn() as c:
            c.execute(
                "insert into audit_log (ts, run_id, step, actor, alert_id, inputs, outputs, model_used) values (?,?,?,?,?,?,?,?)",
                (
                    _now(),
                    run_id,
                    step,
                    actor,
                    alert_id,
                    _dumps(inputs),
                    _dumps(outputs),
                    model_used,
                ),
            )

    def audit_trail(self, alert_id: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        """Audit records, newest first (optionally for one alert)."""
        with self.conn() as c:
            if alert_id:
                rows = c.execute(
                    "select * from audit_log where alert_id = ? order by audit_id desc limit ?",
                    (alert_id, limit),
                )
            else:
                rows = c.execute("select * from audit_log order by audit_id desc limit ?", (limit,))
            return [dict(r) for r in rows.fetchall()]

    # ------------------------------------------------------------------ alerts
    def upsert_alert(self, alert: dict[str, Any]) -> None:
        """Insert an alert or refresh its payload (status is preserved)."""
        now = _now()
        with self.conn() as c:
            c.execute(
                """insert into alerts (alert_id, as_of_date, alert_type, severity, location_id, sku_id, payload, created_at, updated_at)
                   values (?,?,?,?,?,?,?,?,?)
                   on conflict(alert_id) do update set payload = excluded.payload, severity = excluded.severity,
                   updated_at = excluded.updated_at""",
                (
                    alert["alert_id"],
                    str(alert["as_of_date"]),
                    alert["alert_type"],
                    alert.get("severity"),
                    alert.get("location_id"),
                    alert.get("sku_id"),
                    _dumps(alert),
                    now,
                    now,
                ),
            )

    def set_status(self, alert_id: str, status: str) -> None:
        with self.conn() as c:
            c.execute(
                "update alerts set status = ?, updated_at = ? where alert_id = ?",
                (status, _now(), alert_id),
            )

    def save_recommendation(
        self,
        alert_id: str,
        diagnosis: Any,
        options: Any,
        explanation: str,
        model_used: str,
        run_id: str,
    ) -> None:
        with self.conn() as c:
            c.execute(
                """insert into recommendations (alert_id, diagnosis, options, explanation, model_used, run_id, created_at)
                   values (?,?,?,?,?,?,?)
                   on conflict(alert_id) do update set diagnosis = excluded.diagnosis, options = excluded.options,
                   explanation = excluded.explanation, model_used = excluded.model_used, run_id = excluded.run_id,
                   created_at = excluded.created_at""",
                (
                    alert_id,
                    _dumps(diagnosis),
                    _dumps(options),
                    explanation,
                    model_used,
                    run_id,
                    _now(),
                ),
            )

    def get_alert(self, alert_id: str) -> dict[str, Any] | None:
        """Alert with its recommendation, approvals and executed actions."""
        with self.conn() as c:
            a = c.execute("select * from alerts where alert_id = ?", (alert_id,)).fetchone()
            if a is None:
                return None
            out = dict(a)
            out["payload"] = json.loads(out["payload"])
            r = c.execute(
                "select * from recommendations where alert_id = ?", (alert_id,)
            ).fetchone()
            if r is not None:
                rec = dict(r)
                rec["diagnosis"] = json.loads(rec["diagnosis"]) if rec["diagnosis"] else None
                rec["options"] = json.loads(rec["options"])
                out["recommendation"] = rec
            out["approvals"] = [
                dict(x)
                for x in c.execute(
                    "select * from approvals where alert_id = ? order by decided_at", (alert_id,)
                )
            ]
            out["actions"] = [
                {**dict(x), "actions": json.loads(x["actions"])}
                for x in c.execute(
                    "select * from action_log where alert_id = ? order by executed_at", (alert_id,)
                )
            ]
            return out

    def list_alerts(self, status: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self.conn() as c:
            q = "select a.*, r.explanation from alerts a left join recommendations r using (alert_id)"
            rows = c.execute(
                q
                + (" where a.status = ?" if status else "")
                + " order by a.updated_at desc limit ?",
                ((status, limit) if status else (limit,)),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d["payload"])
                out.append(d)
            return out

    # ------------------------------------------------------------------ approval gate
    def record_decision(
        self,
        alert_id: str,
        decision: str,
        approver: str,
        option_rank: int | None = None,
        reason: str | None = None,
    ) -> str:
        """Store a human decision. Approvals must name an option that exists; rejections need a reason."""
        if decision not in ("approve", "reject"):
            raise ValueError("decision must be 'approve' or 'reject'")
        if not approver or approver.strip().lower() in ("agent", "system", "llm"):
            raise ApprovalRequired("Decisions must be made by a named human approver.")
        alert = self.get_alert(alert_id)
        if alert is None:
            raise KeyError(alert_id)
        if alert["status"] in ("executed", "rejected"):
            raise ValueError(f"Alert {alert_id} is already {alert['status']}.")
        if decision == "approve":
            ranks = [
                o["rank"]
                for o in alert.get("recommendation", {}).get("options", {}).get("options", [])
            ]
            if option_rank not in ranks:
                raise ValueError(
                    f"Option {option_rank} is not one of the proposed options {ranks}."
                )
        elif not reason:
            raise ValueError("A rejection must include a reason.")
        approval_id = "AP-" + uuid.uuid4().hex[:10].upper()
        with self.conn() as c:
            c.execute(
                "insert into approvals (approval_id, alert_id, option_rank, decision, approver, reason, decided_at) values (?,?,?,?,?,?,?)",
                (approval_id, alert_id, option_rank, decision, approver, reason, _now()),
            )
        self.set_status(alert_id, "approved" if decision == "approve" else "rejected")
        self.audit(
            "human_decision",
            actor=approver,
            alert_id=alert_id,
            inputs={"decision": decision, "option_rank": option_rank, "reason": reason},
            outputs={"approval_id": approval_id},
        )
        return approval_id

    def execute_action(self, alert_id: str, approval_id: str, run_id: str | None = None) -> str:
        """Simulated execution. Hard gate: requires a matching 'approve' record that has not been used."""
        with self.conn() as c:
            ap = c.execute(
                "select * from approvals where approval_id = ? and alert_id = ?",
                (approval_id, alert_id),
            ).fetchone()
            used = c.execute(
                "select 1 from action_log where approval_id = ?", (approval_id,)
            ).fetchone()
        if ap is None or ap["decision"] != "approve":
            self.audit(
                "execute_blocked",
                run_id=run_id,
                alert_id=alert_id,
                inputs={"approval_id": approval_id},
                outputs={"reason": "no matching approval"},
            )
            raise ApprovalRequired(
                f"No human approval {approval_id} for alert {alert_id}; refusing to act."
            )
        if used is not None:
            raise ApprovalRequired(f"Approval {approval_id} was already used.")
        alert = self.get_alert(alert_id)
        option = next(
            o
            for o in alert["recommendation"]["options"]["options"]
            if o["rank"] == ap["option_rank"]
        )
        action_id = "AC-" + uuid.uuid4().hex[:10].upper()
        with self.conn() as c:
            c.execute(
                "insert into action_log (action_id, alert_id, approval_id, option_rank, actions, status, executed_at) values (?,?,?,?,?,?,?)",
                (
                    action_id,
                    alert_id,
                    approval_id,
                    ap["option_rank"],
                    _dumps(option["actions"]),
                    "simulated_executed",
                    _now(),
                ),
            )
        self.set_status(alert_id, "executed")
        self.audit(
            "execute_action",
            run_id=run_id,
            alert_id=alert_id,
            inputs={"approval_id": approval_id, "option_rank": ap["option_rank"]},
            outputs={
                "action_id": action_id,
                "actions": option["actions"],
                "status": "simulated_executed",
            },
        )
        return action_id
