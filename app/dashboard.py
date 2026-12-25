"""Streamlit executive and operations dashboard for Sutra."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from sutra.agent.chat import ask
from sutra.paths import REPORTS_DIR
from sutra.store.db import Store

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_FULL_WAREHOUSE = _PROJECT_ROOT / "data" / "sutra.duckdb"
_SAMPLE_WAREHOUSE = _PROJECT_ROOT / "data" / "demo" / "sutra.duckdb"
if not _FULL_WAREHOUSE.exists() and _SAMPLE_WAREHOUSE.exists():
    os.environ["SUTRA_DATA_DIR"] = str(_PROJECT_ROOT / "data" / "demo")


@st.cache_data(ttl=30)
def load_json(name: str) -> dict:
    path = REPORTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


st.set_page_config(page_title="Sutra Control Tower", page_icon="S", layout="wide")
st.title("Sutra — Supply Chain Control Tower")
st.caption("Synthetic FMCG / quick-commerce operations • every action remains human-approved")

risk = load_json("risk_summary.json")
forecast = load_json("forecast_metrics.json")
whatif = load_json("whatif_scenarios.json")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Open alerts", risk.get("alerts_total", 0))
col2.metric("High severity", risk.get("by_severity", {}).get("high", 0))
col3.metric("Top alerts with options", risk.get("top_alerts_with_options", 0))
col4.metric("Value at risk", f"₹{risk.get('value_at_risk_inr', {}).get('stockout', 0):,.0f}")

left, right = st.columns(2)
with left:
    st.subheader("Alerts by type")
    types = risk.get("by_type", {})
    if types:
        st.plotly_chart(
            px.pie(names=list(types), values=list(types.values()), hole=0.45),
            width="stretch",
        )
    else:
        st.info("Run `make risk` to generate the risk summary.")

with right:
    st.subheader("What-if savings")
    if isinstance(whatif, list) and whatif:
        rows = []
        for scenario in whatif:
            baseline = scenario.get("baseline") or {}
            saving = baseline.get("sutra_saving_inr") if isinstance(baseline, dict) else None
            rows.append({"scenario": scenario["scenario"], "saving": saving or 0})
        if rows:
            st.plotly_chart(px.bar(pd.DataFrame(rows), x="scenario", y="saving"), width="stretch")
    else:
        st.info("Run `make whatif` to generate scenario results.")

st.subheader("Forecast accuracy")
sku = forecast.get("sku", {}).get("overall", {})
if sku:
    a, b = st.columns(2)
    a.metric("Seasonal-naive WAPE", f"{sku.get('baseline', {}).get('wape', 0):.1f}%")
    b.metric("LightGBM B WAPE", f"{sku.get('B', {}).get('wape', 0):.1f}%")

st.subheader("Operational alerts")
alerts = Store().list_alerts(limit=100)
if alerts:
    rows = []
    for alert in alerts:
        payload = alert.get("payload", {})
        rows.append(
            {
                "alert_id": alert["alert_id"],
                "severity": alert.get("severity"),
                "type": alert.get("alert_type"),
                "status": alert.get("status"),
                "location": payload.get("location_id") or payload.get("store_name"),
                "SKU": payload.get("sku_name"),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
else:
    st.info("Run `make agent` to load alerts into the approval store.")

st.subheader("Ask Sutra")
question = st.text_input(
    "Natural-language question", placeholder="Which Mumbai stores may stock out of milk?"
)
if question:
    try:
        result = ask(question)
        st.write(result["answer"])
        if result.get("rows"):
            st.dataframe(pd.DataFrame(result["rows"]), width="stretch", hide_index=True)
    except Exception as exc:
        st.error(f"The query could not be answered: {exc}")
