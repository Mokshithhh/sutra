"""Small read-and-action API for the Sutra control tower."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sutra.agent.chat import ask
from sutra.paths import REPORTS_DIR
from sutra.store.db import ApprovalRequired, Store

app = FastAPI(
    title="Sutra Control Tower",
    version="0.1.0",
    description="Trust-first supply-chain alerts with human-approved actions.",
)


class Decision(BaseModel):
    approver: str = Field(min_length=2)
    option_rank: int | None = None
    reason: str | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)


def _json(name: str) -> Any:
    path = Path(REPORTS_DIR) / name
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Report not generated: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "sutra"}


@app.get("/alerts")
def alerts(status: str | None = None, limit: int = 200) -> dict[str, Any]:
    return {"alerts": Store().list_alerts(status=status, limit=max(1, min(limit, 1000)))}


@app.get("/alerts/{alert_id}")
def alert_detail(alert_id: str) -> dict[str, Any]:
    item = Store().get_alert(alert_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Alert not found")
    return item


@app.post("/alerts/{alert_id}/approve")
def approve(alert_id: str, decision: Decision) -> dict[str, Any]:
    try:
        return Store().record_decision(
            alert_id,
            "approve",
            decision.approver,
            option_rank=decision.option_rank,
            reason=decision.reason,
        )
    except (ValueError, ApprovalRequired) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/alerts/{alert_id}/reject")
def reject(alert_id: str, decision: Decision) -> dict[str, Any]:
    try:
        return Store().record_decision(
            alert_id,
            "reject",
            decision.approver,
            reason=decision.reason,
        )
    except (ValueError, ApprovalRequired) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    return ask(req.question)


@app.get("/reports/risk")
def risk_report() -> Any:
    return _json("risk_summary.json")


@app.get("/reports/forecast")
def forecast_report() -> Any:
    return _json("forecast_metrics.json")


@app.get("/reports/whatif")
def whatif_report() -> Any:
    return _json("whatif_scenarios.json")
