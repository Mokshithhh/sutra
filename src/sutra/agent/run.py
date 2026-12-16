"""Triage the top alerts with the agent; each pauses at the human-approval gate.

Usage::

    python -m sutra.agent.run [--top 10]
    python -m sutra.agent.run --approve AL-XXXX --option 1 --approver "name"
    python -m sutra.agent.run --reject AL-XXXX --reason "..." --approver "name"
"""

from __future__ import annotations

import argparse

from sutra.agent.graph import ControlTowerAgent
from sutra.fmt import inr


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser()
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--approve")
    p.add_argument("--reject")
    p.add_argument("--option", type=int, default=1)
    p.add_argument("--reason")
    p.add_argument("--approver", default=None)
    a = p.parse_args()
    agent = ControlTowerAgent()
    if a.approve or a.reject:
        if not a.approver:
            p.error("--approver (a named human) is required to approve or reject")
        r = (
            agent.decide(a.approve, "approve", a.approver, option_rank=a.option)
            if a.approve
            else agent.decide(a.reject, "reject", a.approver, reason=a.reason)
        )
        print(r["alert_id"], r["status"])
        return
    for r in agent.triage_top(a.top):
        opts = r.get("recommendation", {}).get("options", {}).get("options", [])
        best = f"best net {inr(opts[0]['net_benefit_inr'])}" if opts else "no action"
        print(f"{r['alert_id']}  {r['alert_type']:<14} {r['severity']:<6} {r['status']:<18} {best}")
    print(
        f"\nModel: {agent.brain.name}. Nothing is executed until a human approves (see --approve / --reject)."
    )


if __name__ == "__main__":
    main()
