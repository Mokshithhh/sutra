"""What-if simulator.

Applies shocks (demand surges, supplier delays, warehouse stock loss, store closures) to the as-of
network snapshot, then simulates the next days day by day (``sutra.simulate.engine``) under:

* **BAU** - the business-as-usual reorder-point replenishment (trailing 7-day sales), nobody intervenes;
* **Sutra** - forecast-driven replenishment plus the optimiser's best option for the top alerts (as a
  human would approve them).

Real demand comes from the generator's ground truth, scaled by the shock; the planner sees the shocked
forecast (the scenario is a planning assumption).

Both run for the unshocked baseline and for the scenario with the same random demand and supplier
lateness draws, so the output answers "how much worse does this make things, and how much of it can
we claw back?".

Usage::

    python -m sutra.simulate.whatif --scenario festival_perfect_storm
    python -m sutra.simulate.whatif --all
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import time
from dataclasses import replace
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from sutra import paths
from sutra.config import load_config
from sutra.fmt import inr
from sutra.optimise.model import options_for_alert
from sutra.risk.engine import detect
from sutra.risk.snapshot import Snapshot, load_snapshot
from sutra.simulate.engine import build_inputs
from sutra.simulate.engine import simulate as sim

log = logging.getLogger("sutra.whatif")


# ---------------------------------------------------------------------------- shocks
def _sku_mask(snap: Snapshot, df: pd.DataFrame, shock: dict[str, Any]) -> pd.Series:
    m = pd.Series(True, index=df.index)
    if shock.get("categories"):
        skus = snap.skus.loc[snap.skus["category"].isin(shock["categories"]), "sku_id"]
        m &= df["sku_id"].isin(skus)
    if shock.get("sku_ids"):
        m &= df["sku_id"].isin(shock["sku_ids"])
    return m


def _resolve_supplier(snap: Snapshot, s: str) -> list[str]:
    ids = set(snap.skus["supplier_id"].dropna())
    if s in ids:
        return [s]
    names = snap.skus[["supplier_id", "supplier_name"]].drop_duplicates()
    hit = names[names["supplier_name"].str.contains(s, case=False, na=False)][
        "supplier_id"
    ].tolist()
    if not hit:
        raise ValueError(f"Unknown supplier {s!r}")
    return hit


def apply_shocks(snap: Snapshot, shocks: list[dict[str, Any]]) -> Snapshot:
    """Return a perturbed copy of the snapshot (the input is not modified)."""
    s = replace(
        snap,
        stores=snap.stores.copy(),
        skus=snap.skus.copy(),
        store_inv=snap.store_inv.copy(),
        wh_inv=snap.wh_inv.copy(),
        forecast=snap.forecast.copy(),
        open_pos=snap.open_pos.copy(),
        supplier_perf=snap.supplier_perf.copy(),
    )
    city_of = s.stores.set_index("store_id")["city"]
    for sh in shocks:
        t = sh["type"]
        if t == "demand":
            f = s.forecast
            m = _sku_mask(s, f, sh)
            if sh.get("cities"):
                m &= f["store_id"].map(city_of).isin(sh["cities"])
            if sh.get("store_ids"):
                m &= f["store_id"].isin(sh["store_ids"])
            if sh.get("days"):
                m &= f["horizon_day"] <= int(sh["days"])
            f.loc[m, "yhat"] = f.loc[m, "yhat"] * (1 + float(sh["pct"]) / 100)
        elif t == "supplier_delay":
            sup = _resolve_supplier(s, str(sh["supplier"]))
            # Delay is certain in the scenario: the risk engine sees a 100% late probability of `days`.
            sp = s.supplier_perf
            for sid in sup:
                if sid in set(sp["supplier_id"]):
                    sp.loc[sp["supplier_id"] == sid, ["on_time_rate", "avg_delay_when_late"]] = [
                        0.0,
                        float(sh["days"]),
                    ]
                else:
                    sp.loc[len(sp)] = {
                        "supplier_id": sid,
                        "on_time_rate": 0.0,
                        "avg_delay_when_late": float(sh["days"]),
                        "n_shipments": 0,
                    }
        elif t == "warehouse_loss":
            w = s.wh_inv
            m = (w["warehouse_id"] == sh["warehouse_id"]) & _sku_mask(s, w, sh)
            w.loc[m, "on_hand"] = w.loc[m, "on_hand"] * (1 - float(sh["pct"]) / 100)
        elif t == "store_closure":
            sid, days, keep = (
                sh["store_id"],
                int(sh.get("days", 1)),
                float(sh.get("retained_pct", 70)) / 100,
            )
            f = s.forecast
            peers = [p for p in city_of.index if city_of[p] == city_of[sid] and p != sid]
            closed = (f["store_id"] == sid) & (f["horizon_day"] <= days)
            moved = (
                f[closed].groupby(["sku_id", "horizon_day"])["yhat"].sum()
                * keep
                / max(len(peers), 1)
            )
            for p in peers:
                pm = (f["store_id"] == p) & (f["horizon_day"] <= days)
                key = pd.MultiIndex.from_frame(f.loc[pm, ["sku_id", "horizon_day"]])
                f.loc[pm, "yhat"] = (
                    f.loc[pm, "yhat"].to_numpy() + moved.reindex(key).fillna(0).to_numpy()
                )
            f.loc[closed, "yhat"] = 0.0
            s.stores.loc[s.stores["store_id"] == sid, ["ambient_free", "chilled_free"]] = 0.0
        else:
            raise ValueError(f"Unknown shock type {t!r}")
    return s


# ---------------------------------------------------------------------------- policies
def plan_actions(
    snap: Snapshot, cfg: dict[str, Any], top_n: int
) -> tuple[list[dict[str, Any]], pd.DataFrame, list[dict[str, Any]]]:
    """Best optimiser option for each of the top alerts (overlapping store x SKU clusters skipped)."""
    alerts = detect(snap, cfg["risk"], cfg["costs"])
    handled: set[tuple[str, str]] = set()
    wh_of = snap.stores.groupby("warehouse_id")["store_id"].apply(list).to_dict()
    price = snap.skus.set_index("sku_id")["unit_price_inr"]
    acts: list[dict[str, Any]] = []
    chosen: list[dict[str, Any]] = []
    for _, a in alerts.head(top_n).iterrows():
        stores = (
            wh_of.get(a["location_id"], [])
            if a["alert_type"] == "supplier_delay"
            else [a["store_id"]]
        )
        keys = {(st, a["sku_id"]) for st in stores}
        if keys & handled:
            continue
        res = options_for_alert(snap, a, cfg)
        if not res["options"]:
            continue
        best = res["options"][0]
        handled |= keys
        md = sum(x["units"] for x in best["actions"] if x["type"] == "markdown")
        fixed = (
            best["action_cost_inr"]
            - cfg["costs"]["markdown_discount_pct"] * float(price[a["sku_id"]]) * md
        )
        for n, x in enumerate(best["actions"]):
            acts.append(
                {**x, "sku_id": a["sku_id"], "cost_inr": max(fixed, 0.0) if n == 0 else 0.0}
            )
        chosen.append(
            {
                "alert_id": a["alert_id"],
                "alert_type": a["alert_type"],
                "location_id": a["location_id"],
                "sku_name": a["sku_name"],
                "option": best["title"],
                "action_cost_inr": best["action_cost_inr"],
                "planned_net_benefit_inr": best["net_benefit_inr"],
            }
        )
    return acts, alerts, chosen


def truth_multiplier(base: Snapshot, shocked: Snapshot, horizon: int) -> np.ndarray:
    """Per store x SKU x day ratio shocked / base forecast, applied to true demand."""
    st = sorted(base.stores["store_id"])
    sk = sorted(base.skus["sku_id"])
    si, ki = {s: i for i, s in enumerate(st)}, {k: i for i, k in enumerate(sk)}

    def arr(sn: Snapshot) -> np.ndarray:
        f = sn.forecast[
            (sn.forecast["horizon_day"] <= horizon)
            & sn.forecast["store_id"].isin(si)
            & sn.forecast["sku_id"].isin(ki)
        ]
        a = np.zeros((len(st), len(sk), horizon))
        np.add.at(
            a,
            (
                f["store_id"].map(si).to_numpy(),
                f["sku_id"].map(ki).to_numpy(),
                f["horizon_day"].to_numpy(int) - 1,
            ),
            f["yhat"].to_numpy(float),
        )
        return a

    b, s = arr(base), arr(shocked)
    return np.where(b > 1e-9, s / np.maximum(b, 1e-9), 1.0)


def _outcome(
    snap: Snapshot,
    cfg: dict[str, Any],
    top_n: int,
    horizon: int,
    n_samples: int,
    mult: np.ndarray | None = None,
) -> dict[str, Any]:
    """BAU (reorder point) vs Sutra (forecast-driven replenishment + approved exception actions)."""
    inp = build_inputs(snap, horizon, mult)
    bau = sim(inp, None, n_samples, policy="reorder_point")
    acts, alerts, chosen = plan_actions(snap, cfg, top_n)
    plan_only = sim(inp, None, n_samples, policy="forecast")
    sutra = sim(inp, acts, n_samples, policy="forecast")
    plan_only.pop("_total_by_sample")
    saving = bau.pop("_total_by_sample") - sutra.pop("_total_by_sample")
    return {
        "bau": bau,
        "sutra_replenishment_only": {
            k: plan_only[k]
            for k in ("fill_rate_pct", "total_cost_inr", "waste_cost_inr", "stockout_cost_inr")
        },
        "with_sutra": sutra,
        "sutra_saving_inr": float(saving.mean()),
        "sutra_saving_p10_p90_inr": [
            float(np.percentile(saving, 10)),
            float(np.percentile(saving, 90)),
        ],
        "alerts": {k: int(v) for k, v in alerts.groupby("alert_type").size().items()},
        "high_alerts": int((alerts["severity"] == "high").sum()),
        "alerts_actioned": len(chosen),
        "actions": chosen[:15],
    }


def _round(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v) for v in o]
    if isinstance(o, float):
        return round(o, 1)
    return o


def simulate(
    shocks: list[dict[str, Any]],
    as_of: str | None = None,
    name: str = "custom",
    title: str | None = None,
    top_n: int | None = None,
    base: Snapshot | None = None,
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run baseline and scenario; return KPIs, deltas and the actions Sutra would propose."""
    t0 = time.time()
    wcfg = load_config("whatif")
    cfg = copy.deepcopy(load_config("optimiser"))
    top_n = int(top_n or wcfg["mitigate_top_n"])
    H, N = int(wcfg["horizon_days"]), int(wcfg["n_samples"])
    as_of = as_of or str(load_config("forecast")["as_of_date"])
    base = base or load_snapshot(as_of)
    baseline = baseline or _outcome(base, cfg, top_n, H, N)
    shocked = apply_shocks(base, shocks)
    scen = _outcome(shocked, cfg, top_n, H, N, truth_multiplier(base, shocked, H))
    b, s = baseline, scen
    shock_cost = s["bau"]["total_cost_inr"] - b["bau"]["total_cost_inr"]
    shock_cost_sutra = s["with_sutra"]["total_cost_inr"] - b["with_sutra"]["total_cost_inr"]
    delta = {
        "fill_rate_pp_bau": s["bau"]["fill_rate_pct"] - b["bau"]["fill_rate_pct"],
        "fill_rate_pp_with_sutra": s["with_sutra"]["fill_rate_pct"]
        - b["with_sutra"]["fill_rate_pct"],
        "shock_cost_inr": shock_cost,
        "shock_cost_with_sutra_inr": shock_cost_sutra,
        "sutra_saving_inr": s["sutra_saving_inr"],
        "share_of_shock_absorbed_pct": 100 * (1 - shock_cost_sutra / shock_cost)
        if shock_cost > 1
        else None,
    }
    out = {
        "scenario": name,
        "title": title or name,
        "as_of": as_of,
        "horizon_days": H,
        "n_samples": N,
        "shocks": shocks,
        "baseline": baseline,
        "scenario_result": scen,
        "delta": delta,
        "seconds": round(time.time() - t0, 1),
    }
    return _round(json.loads(json.dumps(out, default=str)))


def headline(r: dict[str, Any]) -> str:
    """One-paragraph plain-English result."""
    b, s, d = r["baseline"], r["scenario_result"], r["delta"]
    ab = d["share_of_shock_absorbed_pct"]
    return (
        f"{r['title']}: over {r['horizon_days']} days the shock adds {inr(d['shock_cost_inr'])} of cost under the reorder-point "
        f"policy (fill rate {b['bau']['fill_rate_pct']:.1f}% -> {s['bau']['fill_rate_pct']:.1f}%), but only "
        f"{inr(max(d['shock_cost_with_sutra_inr'], 0))} with Sutra (fill rate {s['with_sutra']['fill_rate_pct']:.1f}%, "
        f"{s['alerts_actioned']} approved actions)"
        + (f", absorbing {ab:.0f}% of it." if ab is not None else ".")
        + f" Total saving vs the reorder-point policy: {inr(s['sutra_saving_inr'])}."
    )


def persist(results: list[dict[str, Any]]) -> None:
    """Store results in ops.whatif_runs and reports/whatif_scenarios.{json,md}."""
    rows = pd.DataFrame(
        [
            {
                "scenario": r["scenario"],
                "title": r["title"],
                "as_of": r["as_of"],
                "horizon_days": r["horizon_days"],
                "result_json": json.dumps(r),
                "run_at": pd.Timestamp.now(tz="UTC").isoformat(),
            }
            for r in results
        ]
    )
    con = duckdb.connect(str(paths.warehouse_path()))
    try:
        con.execute("create schema if not exists ops")
        con.register("whatif_rows", rows)
        con.execute("create or replace table ops.whatif_runs as select * from whatif_rows")
    finally:
        con.close()
    paths.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (paths.REPORTS_DIR / "whatif_scenarios.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    r0 = results[0]
    b = r0["baseline"]
    lines = [
        "# What-if scenarios",
        "",
        f"As of {r0['as_of']}; {r0['horizon_days']}-day day-by-day simulation, {r0['n_samples']} demand/lateness samples "
        "(common random numbers across policies). BAU = reorder-point replenishment on trailing sales. Sutra = forecast-driven replenishment + approved exception actions. Demand is drawn around the generator's true expected demand. Cost = lost margin + goodwill on "
        "stockouts + written-off perishables + action costs (trips, handling, markdown discount, expedite premium).",
        "",
        f"**Baseline (no shock):** reorder-point fill rate {b['bau']['fill_rate_pct']:.1f}%, cost {inr(b['bau']['total_cost_inr'])}; "
        f"Sutra {b['with_sutra']['fill_rate_pct']:.1f}% (forecast-driven replenishment alone: "
        f"{b['sutra_replenishment_only']['fill_rate_pct']:.1f}%), cost {inr(b['with_sutra']['total_cost_inr'])}, "
        f"saving {inr(b['sutra_saving_inr'])} (P10-P90 {inr(b['sutra_saving_p10_p90_inr'][0])} to {inr(b['sutra_saving_p10_p90_inr'][1])}).",
        "",
        "| Scenario | Fill BAU | Fill Sutra | Shock cost (BAU) | Shock cost (Sutra) | Absorbed | Saving vs BAU |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        s, d = r["scenario_result"], r["delta"]
        ab = d["share_of_shock_absorbed_pct"]
        lines.append(
            f"| {r['title']} | {s['bau']['fill_rate_pct']:.1f}% | {s['with_sutra']['fill_rate_pct']:.1f}% | "
            f"{inr(d['shock_cost_inr'])} | {inr(d['shock_cost_with_sutra_inr'])} | {'-' if ab is None else f'{ab:.0f}%'} | "
            f"{inr(s['sutra_saving_inr'])} |"
        )
    lines += [
        "",
        "Shock cost = scenario cost - baseline cost under the same policy. Absorbed = share of the reorder-point "
        "shock cost that Sutra avoids. Saving = BAU cost - Sutra cost on the same samples, net of Sutra's action costs.",
        "",
        "A negative 'Absorbed' means the shock costs Sutra more than it costs the reorder-point policy, even though "
        "Sutra still ends cheaper overall. This happens with supplier delays: Sutra's baseline sells more of the "
        "affected SKUs, so it has more sales to lose when stock does not arrive, and replenishment cannot create "
        "stock the warehouse does not have - only expediting can.",
        "",
    ]
    lines += [f"- {headline(r)}" for r in results]
    (paths.REPORTS_DIR / "whatif_scenarios.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run_presets(names: list[str] | None = None, as_of: str | None = None) -> list[dict[str, Any]]:
    """Run named presets from configs/whatif.yaml, sharing one baseline."""
    wcfg = load_config("whatif")
    names = names or list(wcfg["scenarios"])
    as_of = as_of or str(load_config("forecast")["as_of_date"])
    base = load_snapshot(as_of)
    cfg = copy.deepcopy(load_config("optimiser"))
    baseline = _outcome(base, cfg, wcfg["mitigate_top_n"], wcfg["horizon_days"], wcfg["n_samples"])
    out = []
    for n in names:
        sc = wcfg["scenarios"][n]
        out.append(simulate(sc["shocks"], as_of, n, sc["title"], base=base, baseline=baseline))
        log.info(headline(out[-1]))
    return out


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", action="append")
    p.add_argument("--all", action="store_true")
    p.add_argument("--as-of")
    a = p.parse_args()
    res = run_presets(None if a.all or not a.scenario else a.scenario, a.as_of)
    persist(res)
    print(f"Wrote {paths.REPORTS_DIR / 'whatif_scenarios.md'}")


if __name__ == "__main__":
    main()
