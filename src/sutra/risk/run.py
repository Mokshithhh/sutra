"""Run the daily risk engine as of the configured date and pre-compute options for top alerts.

Usage::

    python -m sutra.risk.run [--as-of 2025-10-12]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

import duckdb
import pandas as pd

from sutra import paths
from sutra.config import load_config
from sutra.optimise.model import options_for_alert
from sutra.risk.engine import detect
from sutra.risk.snapshot import load_snapshot

log = logging.getLogger("sutra.risk")


def run(as_of: str | None = None) -> dict[str, Any]:
    """Detect risks, solve options for the top alerts, persist to ``ops`` schema. Returns a summary."""
    t0 = time.time()
    cfg = load_config("optimiser")
    as_of = as_of or load_config("forecast")["as_of_date"]
    snap = load_snapshot(as_of)
    alerts = detect(snap, cfg["risk"], cfg["costs"])
    top = alerts.head(cfg["risk"]["max_alerts"]).copy()
    opts = []
    for _, row in top.iterrows():
        res = options_for_alert(snap, row, cfg)
        opts.append(
            {
                "alert_id": row["alert_id"],
                "options_json": json.dumps(res, default=str),
                "n_options": len(res["options"]),
                "best_net_benefit_inr": res["options"][0]["net_benefit_inr"]
                if res["options"]
                else 0.0,
            }
        )
    options = pd.DataFrame(opts)

    con = duckdb.connect(str(paths.warehouse_path()))
    try:
        con.execute("create schema if not exists ops")
        for name, d in {"risk_alerts": alerts, "alert_options": options}.items():
            d = d.copy()
            for c in d.columns:
                if d[c].dtype == object:
                    d[c] = d[c].astype(str).where(d[c].notna(), None)
            con.register("tmp_df", d)
            con.execute(f"create or replace table ops.{name} as select * from tmp_df")
            con.unregister("tmp_df")
    finally:
        con.close()
    from sutra.agent.sql_guard import create_gold_views

    create_gold_views()

    summary = {
        "as_of": str(as_of),
        "alerts_total": len(alerts),
        "by_type": alerts.groupby("alert_type").size().to_dict(),
        "by_severity": alerts.groupby("severity").size().to_dict(),
        "value_at_risk_inr": {
            k: round(v, 0)
            for k, v in alerts.groupby("alert_type")["value_at_risk_inr"].sum().items()
        },
        "top_alerts_with_options": int((options["n_options"] > 0).sum()) if len(options) else 0,
        "top_alerts_net_benefit_inr": round(float(options["best_net_benefit_inr"].sum()), 0)
        if len(options)
        else 0.0,
        "seconds": round(time.time() - t0, 1),
    }
    (paths.REPORTS_DIR / "risk_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("--as-of", default=None)
    print(json.dumps(run(p.parse_args().as_of), indent=2))


if __name__ == "__main__":
    main()
