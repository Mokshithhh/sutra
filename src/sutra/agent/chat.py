"""Chat mode: natural-language question -> guarded read-only SQL on gold -> grounded answer.

Usage::

    python -m sutra.agent.chat "Which dark stores in Mumbai will stock out of milk this weekend, and why?"
"""

from __future__ import annotations

import argparse
import json
import uuid
from typing import Any

from sutra.agent.llm import MockBrain, get_brain
from sutra.agent.sql_guard import UnsafeSQLError, run_sql
from sutra.store.db import Store


def ask(
    question: str, brain: MockBrain | None = None, store: Store | None = None
) -> dict[str, Any]:
    """Answer a question; every step (SQL, guard verdict, rows, answer) is audited."""
    brain = brain or get_brain()
    store = store or Store()
    run_id = "CHAT-" + uuid.uuid4().hex[:8].upper()
    sql = brain.nl_to_sql(question)
    store.audit(
        "chat_nl_to_sql",
        run_id=run_id,
        actor="agent",
        inputs={"question": question},
        outputs={"sql": sql},
        model_used=brain.name,
    )
    try:
        df, guard = run_sql(sql)
    except UnsafeSQLError as e:
        store.audit(
            "chat_sql_blocked", run_id=run_id, inputs={"sql": sql}, outputs={"error": str(e)}
        )
        return {
            "question": question,
            "sql": sql,
            "blocked": True,
            "answer": f"I can't run that query safely: {e}",
            "rows": [],
        }
    store.audit(
        "chat_sql_executed",
        run_id=run_id,
        inputs={"sql": guard.sql},
        outputs={"rows": len(df), "tables": guard.tables},
    )

    extra = None
    if {"store_id", "sku_id"} <= set(df.columns) and len(df) and "probability" in df.columns:
        from sutra.agent.tools import diagnose

        top = df.iloc[0]
        try:
            d = diagnose(
                {
                    "as_of_date": _as_of(),
                    "store_id": top["store_id"],
                    "sku_id": top["sku_id"],
                    "city": top.get("city"),
                    "forecast_units": top.get("forecast_units"),
                }
            )
            extra = {
                "store_id": top["store_name"],
                "sku_id": top["sku_name"],
                "drivers": d["drivers"],
            }
        except Exception:  # noqa: BLE001 - explanation is optional
            extra = None
    answer = brain.answer(question, df, guard.sql, extra)
    store.audit("chat_answer", run_id=run_id, outputs={"answer": answer}, model_used=brain.name)
    return {
        "question": question,
        "sql": guard.sql,
        "tables": guard.tables,
        "blocked": False,
        "answer": answer,
        "rows": json.loads(df.head(50).to_json(orient="records", date_format="iso")),
        "model_used": brain.name,
    }


def _as_of() -> str:
    from sutra.config import load_config

    return str(load_config("forecast")["as_of_date"])


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="+")
    r = ask(" ".join(p.parse_args().question))
    print(r["sql"], "\n")
    print(r["answer"])


if __name__ == "__main__":
    main()
