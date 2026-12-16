"""LLM layer. Provider chosen by SUTRA_LLM_PROVIDER = mock (default) | anthropic | openai.

The agent only ever asks the model for three things: an alert explanation, NL -> SQL, and an answer
summary. ``MockBrain`` does all three deterministically (no API key needed); ``LLMBrain`` uses a real
chat model and falls back to the mock if a call fails. Whatever the model writes, SQL still passes the
guardrail and actions still need human approval.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import timedelta
from typing import Any

import pandas as pd

from sutra.agent.sql_guard import SCHEMA_DOC
from sutra.config import load_config
from sutra.fmt import inr, units

log = logging.getLogger(__name__)

CITIES = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Kolkata", "Hyderabad"]
CATEGORY_WORDS = {
    "dairy": "dairy",
    "produce": "fresh_produce",
    "vegetable": "fresh_produce",
    "fruit": "fresh_produce",
    "bakery": "bakery",
    "bread": "bakery",
    "staple": "staples",
    "tea": "tea_coffee",
    "coffee": "tea_coffee",
    "snack": "snacks",
    "beverage": "beverages",
    "drink": "beverages",
    "ice cream": "ice_cream",
    "personal care": "personal_care",
    "sweet": "sweets_dry_fruits",
    "mithai": "sweets_dry_fruits",
    "dry fruit": "sweets_dry_fruits",
}
SKU_WORDS = [
    "milk",
    "curd",
    "paneer",
    "lassi",
    "butter",
    "atta",
    "rice",
    "dal",
    "sugar",
    "onion",
    "tomato",
    "potato",
    "kaju",
    "laddoo",
    "rasgulla",
    "soan",
    "cola",
    "water",
    "chips",
    "bhujia",
    "kulfi",
    "bread",
    "pav",
    "ghee",
]


def _as_of() -> pd.Timestamp:
    return pd.Timestamp(load_config("forecast")["as_of_date"])


class MockBrain:
    """Deterministic, rule-based stand-in for an LLM."""

    name = "mock-llm (deterministic)"

    # ------------------------------------------------------------------ explanations
    def explain_alert(
        self, alert: dict[str, Any], diagnosis: dict[str, Any], options: dict[str, Any]
    ) -> str:
        t = alert["alert_type"]
        where = alert.get("store_name") or alert.get("location_id")
        what = alert.get("sku_name") or alert.get("sku_id")
        p = float(alert.get("probability") or 0)
        days = int(alert.get("days_to_event") or 1)
        lines = []
        if t == "stockout":
            lines.append(
                f"{what} at {where} is likely to stock out within {days} day{'s' if days > 1 else ''} "
                f"({p:.0%} probability): forecast demand {units(alert.get('forecast_units') or 0)} units vs "
                f"{units(alert.get('available_units') or 0)} on hand or arriving. Value at risk {inr(alert['value_at_risk_inr'])}."
            )
        elif t == "wastage":
            lines.append(
                f"{what} at {where} has stock expiring before it can sell: about "
                f"{units(alert.get('expected_waste_units') or 0)} units ({inr(alert['value_at_risk_inr'])}) likely to be written off."
            )
        else:
            lines.append(
                f"Supplier risk on {what} into {where}: the supplier delivered on time only "
                f"{1 - p:.0%} of the time recently, and a {float(alert.get('expected_delay_days') or 0):.0f}-day delay "
                f"would leave the warehouse short (value at risk {inr(alert['value_at_risk_inr'])})."
            )
        drivers = [d for d in diagnosis.get("drivers", []) if abs(d.get("impact_pct", 0)) >= 3][:3]
        if drivers:
            why = "; ".join(f"{d['description']} ({d['impact_pct']:+.0f}%)" for d in drivers)
            lines.append(f"Why: {why}.")
        ev = diagnosis.get("evidence", {})
        if ev.get("sales_last_7d") is not None and ev.get("forecast_next_3d") is not None:
            lines.append(
                f"Evidence: sold {units(ev['sales_last_7d'])} units in the last 7 days; "
                f"next 3 days forecast {units(ev['forecast_next_3d'])}."
            )
        if ev.get("supplier_otif_90d") is not None:
            lines.append(f"Supplier OTIF (last 90 days): {ev['supplier_otif_90d']:.0%}.")
        opts = options.get("options", [])
        if opts:
            best = opts[0]
            lines.append(
                f"Recommended: {best['title']} - costs {inr(best['action_cost_inr'])}, avoids {inr(best['loss_avoided_inr'])} of loss "
                f"(net {inr(best['net_benefit_inr'])}); fill rate {best['fill_rate_before_pct']:.0f}% -> {best['fill_rate_after_pct']:.0f}%. "
                f"{len(opts)} option(s) ranked. Nothing happens until you approve one."
            )
        else:
            lines.append("No cost-effective action found; recommend monitoring.")
        return " ".join(lines)

    # ------------------------------------------------------------------ NL -> SQL
    def nl_to_sql(self, question: str) -> str:
        q = question.lower()
        as_of = _as_of()
        d = as_of.date()
        city = next(
            (c for c in CITIES if c.lower() in q or (c == "Bengaluru" and "bangalore" in q)), None
        )
        cat = next((v for k, v in CATEGORY_WORDS.items() if k in q), None)
        sku = next((w for w in SKU_WORDS if w in q), None)

        def filt(prefix: str = "", city_col: str = "city", with_sku: bool = True) -> str:
            f = []
            if city:
                f.append(f"{prefix}{city_col} = '{city}'")
            if with_sku and sku:
                f.append(f"{prefix}sku_name ilike '%{sku}%'")
            elif cat:
                f.append(f"{prefix}category = '{cat}'")
            return "".join(f" and {x}" for x in f)

        if re.search(r"stock ?out|run out|out of stock|short", q):
            horizon = 3
            if "weekend" in q:
                sat = as_of + timedelta(days=(5 - as_of.dayofweek) % 7)
                horizon = max(1, min(3, (sat - as_of).days + 1))
            return (
                "select store_name, city, sku_name, round(probability, 2) as probability, days_to_event,\n"
                "       round(forecast_units, 0) as forecast_units, round(available_units, 0) as available_units,\n"
                "       round(value_at_risk_inr, 0) as value_at_risk_inr, store_id, sku_id\n"
                f"from gold.v_risk_alerts where alert_type = 'stockout' and days_to_event <= {horizon}{filt()}\n"
                "order by probability desc, value_at_risk_inr desc limit 15"
            )
        if "waste" in q or "wastage" in q or "expir" in q:
            return (
                "select d.city, d.category, round(sum(d.expired_units), 0) as wasted_units,\n"
                "       round(sum(d.wastage_value_inr), 0) as wastage_value_inr\n"
                f"from gold.fct_daily_demand d where d.date_day > date '{d}' - interval 30 day and d.date_day <= date '{d}'"
                f"{filt('d.', with_sku=False)}\n"
                "group by 1, 2 having sum(d.expired_units) > 0 order by wastage_value_inr desc limit 15"
            )
        if "supplier" in q or "otif" in q or "late" in q or "delay" in q:
            return (
                "select supplier_name, round(avg(otif_rate), 3) as otif_rate, round(avg(on_time_rate), 3) as on_time_rate,\n"
                "       round(avg(avg_delay_days), 2) as avg_delay_days, sum(shipments) as shipments\n"
                f"from gold.mart_supplier_performance where year_month >= '{(as_of - timedelta(days=90)).strftime('%Y-%m')}'\n"
                "group by 1 order by otif_rate asc limit 10"
            )
        if "fill rate" in q or "service level" in q:
            return (
                "select city, round(sum(units_sold) / sum(units_sold + est_lost_units), 4) as fill_rate,\n"
                "       round(avg(stockout_rate), 4) as stockout_rate, round(sum(wastage_value_inr), 0) as wastage_value_inr\n"
                f"from gold.mart_service_level where date_day > date '{d}' - interval 28 day and date_day <= date '{d}'"
                f"{filt(with_sku=False) if city else ''}\n"
                "group by 1 order by fill_rate asc"
            )
        if "forecast" in q or "demand" in q or "next week" in q:
            return (
                "select date_day, festival_name, round(sum(forecast_units), 0) as forecast_units,\n"
                "       round(sum(forecast_units_no_india_signals), 0) as forecast_without_india_signals\n"
                f"from gold.v_forecast where as_of_date = date '{d}'{filt()}\n"
                "group by 1, 2 order by 1"
            )
        if "festival" in q:
            return (
                "select city, festival_name, min(date_day) as window_starts, max(days_to_next_festival) as days_ahead\n"
                f"from gold.dim_city_calendar where date_day between date '{d}' and date '{d}' + interval 21 day\n"
                f"  and festival_name is not null{(' and city = ' + repr(city)) if city else ''}\n"
                "group by 1, 2 order by 3"
            )
        if "sales" in q or "sold" in q or "revenue" in q or "top" in q:
            return (
                "select d.sku_id, k.sku_name, round(sum(d.units_sold), 0) as units_sold, round(sum(d.revenue_inr), 0) as revenue_inr\n"
                "from gold.fct_daily_demand d join gold.dim_sku k using (sku_id)\n"
                f"where d.date_day > date '{d}' - interval 7 day and d.date_day <= date '{d}'"
                f"{filt('d.', with_sku=False)}{(' and k.sku_name ilike ' + repr('%' + sku + '%')) if sku else ''}\n"
                "group by 1, 2 order by revenue_inr desc limit 10"
            )
        return (
            "select alert_type, severity, store_name, city, sku_name, round(probability, 2) as probability,\n"
            "       round(value_at_risk_inr, 0) as value_at_risk_inr\n"
            "from gold.v_risk_alerts order by value_at_risk_inr desc limit 10"
        )

    # ------------------------------------------------------------------ answers
    def answer(
        self, question: str, df: pd.DataFrame, sql: str, extra: dict[str, Any] | None = None
    ) -> str:
        if df.empty:
            return "No rows matched. Try a broader question (for example without a city or product filter)."
        cols = set(df.columns)
        lines = []
        if {"probability", "days_to_event", "store_name"} <= cols:
            lines.append(f"{len(df)} store-SKU combinations are at risk of stocking out. Top ones:")
            for r in df.head(5).itertuples():
                lines.append(
                    f"- {r.store_name}: {r.sku_name} - {r.probability:.0%} chance within {int(r.days_to_event)} day(s); "
                    f"forecast {units(r.forecast_units)} vs {units(r.available_units)} available ({inr(r.value_at_risk_inr)} at risk)."
                )
        elif "otif_rate" in cols:
            w = df.iloc[0]
            lines.append(
                f"Worst supplier: {w['supplier_name']} with OTIF {w['otif_rate']:.0%} and {w['avg_delay_days']:.1f} days average delay."
            )
            for r in df.iloc[1:4].itertuples():
                lines.append(f"- {r.supplier_name}: OTIF {r.otif_rate:.0%}")
        elif "fill_rate" in cols:
            for r in df.itertuples():
                lines.append(
                    f"- {r.city}: fill rate {r.fill_rate:.1%}, stockout rate {r.stockout_rate:.1%}, wastage {inr(r.wastage_value_inr)}"
                )
        elif "wastage_value_inr" in cols:
            total = df["wastage_value_inr"].sum()
            lines.append(f"Wastage in the last 30 days for the top segments: {inr(total)}.")
            for r in df.head(5).itertuples():
                lines.append(
                    f"- {r.city} / {r.category}: {units(r.wasted_units)} units, {inr(r.wastage_value_inr)}"
                )
        elif "forecast_units" in cols and "date_day" in cols:
            tot, tot_a = df["forecast_units"].sum(), df["forecast_without_india_signals"].sum()
            lines.append(
                f"Forecast for the next {len(df)} days: {units(tot)} units "
                f"({(tot / tot_a - 1) * 100:+.0f}% vs a model without festival/weather signals)."
            )
            fest = df["festival_name"].dropna().unique().tolist()
            if fest:
                lines.append(f"Festival windows in range: {', '.join(fest)}.")
        else:
            lines.append(
                f"{len(df)} rows. First rows: "
                + "; ".join(
                    ", ".join(f"{k}={v}" for k, v in r.items())
                    for r in df.head(3).to_dict("records")
                )
            )
        if extra and extra.get("drivers"):
            top = [d for d in extra["drivers"] if abs(d["impact_pct"]) >= 3][:3]
            if top:
                lines.append(
                    f"Why ({extra['store_id']} / {extra['sku_id']}): "
                    + "; ".join(f"{d['description']} ({d['impact_pct']:+.0f}%)" for d in top)
                    + "."
                )
        return "\n".join(lines)


class LLMBrain(MockBrain):
    """Real chat model (Anthropic or OpenAI via LangChain) with mock fallback on any failure."""

    def __init__(self, provider: str) -> None:
        self.provider = provider
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
            self.chat = ChatAnthropic(model=model, temperature=0, max_tokens=800)
        else:
            from langchain_openai import ChatOpenAI

            model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
            self.chat = ChatOpenAI(model=model, temperature=0)
        self.name = f"{provider}:{model}"

    def _ask(self, system: str, user: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        return str(self.chat.invoke([SystemMessage(system), HumanMessage(user)]).content).strip()

    def explain_alert(
        self, alert: dict[str, Any], diagnosis: dict[str, Any], options: dict[str, Any]
    ) -> str:
        draft = super().explain_alert(alert, diagnosis, options)
        try:
            return self._ask(
                "You write 3-5 sentence alert summaries for an Indian quick-commerce ops manager. Use only the facts "
                "given; keep every number; use ₹ and lakh. End by saying nothing happens until a human approves.",
                f"Facts:\n{draft}",
            )
        except Exception as e:  # noqa: BLE001
            log.warning("LLM explain failed (%s); using deterministic text", e)
            return draft

    def nl_to_sql(self, question: str) -> str:
        try:
            sql = self._ask(
                "Translate the question into ONE DuckDB SELECT over these read-only tables (always schema-qualify "
                f"with gold.). Today is {_as_of().date()}. Return only SQL, no prose.\n{SCHEMA_DOC}",
                question,
            )
            return re.sub(r"^```(sql)?|```$", "", sql.strip(), flags=re.M).strip()
        except Exception as e:  # noqa: BLE001
            log.warning("LLM nl_to_sql failed (%s); using rules", e)
            return super().nl_to_sql(question)

    def answer(
        self, question: str, df: pd.DataFrame, sql: str, extra: dict[str, Any] | None = None
    ) -> str:
        draft = super().answer(question, df, sql, extra)
        try:
            return self._ask(
                "Answer the ops manager's question in <=6 lines using only the data shown. Keep numbers exact; ₹ and lakh.",
                f"Question: {question}\nSQL: {sql}\nRows:\n{df.head(15).to_string(index=False)}\nDraft: {draft}",
            )
        except Exception as e:  # noqa: BLE001
            log.warning("LLM answer failed (%s); using deterministic text", e)
            return draft


def get_brain() -> MockBrain:
    """Brain for the configured provider (mock when no key is set)."""
    provider = os.environ.get("SUTRA_LLM_PROVIDER", "mock").lower()
    if provider == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
        return LLMBrain("anthropic")
    if provider == "openai" and os.environ.get("OPENAI_API_KEY"):
        return LLMBrain("openai")
    if provider != "mock":
        log.warning("SUTRA_LLM_PROVIDER=%s but no API key found; using mock LLM.", provider)
    return MockBrain()
