"""Rolling-origin backtest of baseline vs LightGBM A (no India signals) vs B (with), then final fit.

Usage::

    python -m sutra.forecasting.backtest
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from sutra import paths
from sutra.config import load_config
from sutra.forecasting import features as F
from sutra.forecasting.model import (
    TrainedModel,
    build_features,
    load_panel,
    metrics,
    seasonal_naive,
    train,
)

log = logging.getLogger("sutra.forecasting")


def _predict_block(
    df: pd.DataFrame, model: TrainedModel, cfg: dict[str, Any], seed: int
) -> np.ndarray:
    if model.variant == "B":
        n = cfg["weather_forecast_noise"]
        df = F.perturb_weather(df, n["temp_sd_c"], n["rain_log_sd"], seed=seed)
    return model.predict(df)


def run_backtest(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Refit at each origin and forecast until the next origin. Returns row-level predictions."""
    origins = [pd.Timestamp(o) for o in cfg["backtest_origins"]]
    ends = origins[1:] + [pd.Timestamp(cfg["backtest_end"]) + pd.Timedelta(days=1)]
    params = cfg["lightgbm"]
    out = []
    for i, (o, e) in enumerate(zip(origins, ends, strict=True)):
        t0 = time.time()
        block = df[(df["date_day"] >= o) & (df["date_day"] < e)].copy()
        for v in ("A", "B"):
            model = train(df, v, params, o)
            block[f"yhat_{v}"] = _predict_block(block, model, cfg, seed=i)
        out.append(block)
        log.info("origin %s: %d rows forecast in %.0fs", o.date(), len(block), time.time() - t0)
    return pd.concat(out, ignore_index=True)


PLANNING_KEYS = ["date_day", "store_id", "category"]
VALUE_COLS = ["units_sold", "baseline", "yhat_A", "yhat_B"]


def attach_oracle(pred: pd.DataFrame) -> pd.DataFrame:
    """Add the simulator's true expected demand (noise floor). Only possible on synthetic data."""
    f = paths.artifacts_dir() / "sim_truth.npz"
    if not f.exists():
        return pred
    t = np.load(f, allow_pickle=True)
    dates = pd.to_datetime(t["dates"])
    si = {s: i for i, s in enumerate(t["store_ids"])}
    ki = {k: i for i, k in enumerate(t["sku_ids"])}
    di = (pd.to_datetime(pred["date_day"]) - dates[0]).dt.days.to_numpy()
    s_idx = pred["store_id"].astype(str).map(si).to_numpy()
    k_idx = pred["sku_id"].astype(str).map(ki).to_numpy()
    out = pred.copy()
    out["oracle"] = t["expected"][di, s_idx, k_idx]
    return out


def evaluate(pred: pd.DataFrame) -> dict[str, Any]:
    """Metrics at two levels, overall / festival windows / per festival / per category.

    * ``sku``: SKU x store x day (the model's grain; dominated by irreducible Poisson-like noise).
    * ``planning``: store x category x day (the grain replenishment and staffing decisions use).
    The ``oracle`` column (true expected demand) gives the noise floor on synthetic data.
    """
    ev = attach_oracle(pred[~pred["is_stockout"] & pred["baseline"].notna()])
    ev["major_festival"] = (ev["is_festival_window"] == 1) & (ev["festival_intensity"] >= 0.5)
    models = [("baseline", "baseline"), ("A", "yhat_A"), ("B", "yhat_B")] + (
        [("oracle", "oracle")] if "oracle" in ev else []
    )
    cols = VALUE_COLS + (["oracle"] if "oracle" in ev else [])

    def block(d: pd.DataFrame, level: str) -> dict[str, Any]:
        if level == "planning":
            d = d.groupby(PLANNING_KEYS, observed=True)[cols].sum().reset_index()
        return {name: metrics(d["units_sold"], d[col]) for name, col in models}

    res: dict[str, Any] = {}
    for level in ("sku", "planning"):
        fest = ev[ev["major_festival"]]
        res[level] = {
            "overall": block(ev, level),
            "festival_windows": block(fest, level),
            "non_festival": block(ev[~ev["major_festival"]], level),
            "by_category": {c: block(d, level) for c, d in ev.groupby("category", observed=True)},
            "festival_windows_by_category": {
                c: block(d, level)
                for c, d in fest.groupby("category", observed=True)
                if len(d) > 500
            },
            "by_festival": {
                f: block(d, level) for f, d in fest.groupby("festival_name") if len(d) > 2000
            },
        }

    def red(a: float, b: float) -> float:
        return round(100 * (a - b) / a, 1)

    pf, sf = res["planning"]["festival_windows"], res["sku"]["festival_windows"]
    po, so = res["planning"]["overall"], res["sku"]["overall"]
    head = {
        "planning_festival_wape_A": round(pf["A"]["wape"], 2),
        "planning_festival_wape_B": round(pf["B"]["wape"], 2),
        "planning_festival_wape_reduction_pct": red(pf["A"]["wape"], pf["B"]["wape"]),
        "planning_overall_wape_A": round(po["A"]["wape"], 2),
        "planning_overall_wape_B": round(po["B"]["wape"], 2),
        "planning_overall_wape_reduction_pct": red(po["A"]["wape"], po["B"]["wape"]),
        "planning_baseline_overall_wape": round(po["baseline"]["wape"], 2),
        "festival_bias_A": round(pf["A"]["bias"], 2),
        "festival_bias_B": round(pf["B"]["bias"], 2),
        "sku_festival_wape_A": round(sf["A"]["wape"], 2),
        "sku_festival_wape_B": round(sf["B"]["wape"], 2),
        "sku_overall_wape_B": round(so["B"]["wape"], 2),
        "sku_baseline_overall_wape": round(so["baseline"]["wape"], 2),
    }
    if "oracle" in sf:
        floor = sf["oracle"]["wape"]
        head["sku_festival_noise_floor_wape"] = round(floor, 2)
        gap_a = sf["A"]["wape"] - floor
        head["sku_festival_reducible_error_closed_pct"] = (
            round(100 * (gap_a - (sf["B"]["wape"] - floor)) / gap_a, 1) if gap_a > 0 else None
        )
        head["planning_festival_noise_floor_wape"] = round(pf["oracle"]["wape"], 2)
    res["headline"] = head
    return res


def write_metrics_md(res: dict[str, Any], path) -> None:
    """Markdown summary of the backtest."""
    h = res["headline"]
    lines = [
        "# Forecast backtest (synthetic data)",
        "",
        "Rolling-origin backtest over 2025: 6 origins, each refit on all prior data, forecasting at a",
        "14-day lead (all demand-history features are >= 14 days old). Weather inputs carry simulated",
        "forecast error. Stockout days (censored sales) are excluded from scoring. All numbers in %.",
        "",
        "## Headline",
        "",
        f"- **Festival windows, planning level (store x category x day):** WAPE {h['planning_festival_wape_A']}% "
        f"(A, no India signals) -> **{h['planning_festival_wape_B']}%** (B) = "
        f"**{h['planning_festival_wape_reduction_pct']}% lower error**.",
        f"- **Festival bias:** A under-forecasts by {h['festival_bias_A']}% (drives stockouts); B by {h['festival_bias_B']}%.",
        f"- **All days, planning level:** baseline {h['planning_baseline_overall_wape']}%, A {h['planning_overall_wape_A']}%, "
        f"B {h['planning_overall_wape_B']}% ({h['planning_overall_wape_reduction_pct']}% lower than A).",
    ]
    if "sku_festival_noise_floor_wape" in h:
        lines.append(
            f"- **SKU x store x day:** festival WAPE A {h['sku_festival_wape_A']}% vs B {h['sku_festival_wape_B']}%. "
            f"The noise floor (a perfect model that knows true expected demand) is {h['sku_festival_noise_floor_wape']}%, "
            f"so B closes **{h['sku_festival_reducible_error_closed_pct']}% of the reducible error** A leaves. "
            "Daily SKU-store sales are mostly irreducible noise; the signal shows up at planning level."
        )
    lines.append("")

    def table(title: str, blocks: dict[str, Any]) -> None:
        has_o = "oracle" in next(iter(blocks.values()))
        hdr = (
            "| Segment | Baseline | A | B |" + (" Floor |" if has_o else "") + " A bias | B bias |"
        )
        lines.extend([f"### {title}", "", hdr, "|---|" + "---:|" * (hdr.count("|") - 2)])
        for seg, b in blocks.items():
            o = f" {b['oracle']['wape']:.1f} |" if has_o else ""
            lines.append(
                f"| {seg} | {b['baseline']['wape']:.1f} | {b['A']['wape']:.1f} | {b['B']['wape']:.1f} |{o} "
                f"{b['A']['bias']:+.1f} | {b['B']['bias']:+.1f} |"
            )
        lines.append("")

    for level, name in (
        ("planning", "Planning level: store x category x day (WAPE)"),
        ("sku", "SKU x store x day (WAPE)"),
    ):
        r = res[level]
        lines += [f"## {name}", ""]
        table(
            "Overall",
            {
                "All days": r["overall"],
                "Major festival windows": r["festival_windows"],
                "Outside festivals": r["non_festival"],
            },
        )
        table("By festival", r["by_festival"])
        table("Festival windows by category", r["festival_windows_by_category"])
        table("By category (all days)", r["by_category"])
    path.write_text("\n".join(lines), encoding="utf-8")


def persist(pred: pd.DataFrame, fc: pd.DataFrame) -> None:
    """Write backtest predictions and the as-of forecast to the warehouse (schema ``ml``)."""
    cols = [
        "date_day",
        "store_id",
        "city",
        "sku_id",
        "category",
        "units_sold",
        "is_stockout",
        "baseline",
        "yhat_A",
        "yhat_B",
        "is_festival_window",
        "festival_name",
        "festival_intensity",
    ]
    con = duckdb.connect(str(paths.warehouse_path()))
    try:
        con.execute("create schema if not exists ml")
        for name, d in {"backtest_predictions": pred[cols], "forecasts": fc}.items():
            d = d.copy()
            for c in d.columns:
                if isinstance(d[c].dtype, pd.CategoricalDtype):
                    d[c] = d[c].astype(str)
            con.register("tmp_df", d)
            con.execute(f"create or replace table ml.{name} as select * from tmp_df")
            con.unregister("tmp_df")
    finally:
        con.close()


def final_forecast(
    df: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, TrainedModel]]:
    """Fit A and B on data before the as-of date and forecast the next ``horizon`` days."""
    as_of = pd.Timestamp(cfg["as_of_date"])
    h = cfg["horizon_days"]
    models = {v: train(df, v, cfg["lightgbm"], as_of + pd.Timedelta(days=1)) for v in ("A", "B")}
    fut = df[(df["date_day"] > as_of) & (df["date_day"] <= as_of + pd.Timedelta(days=h))].copy()
    for v, m in models.items():
        fut[f"yhat_{v}"] = _predict_block(fut, m, cfg, seed=99)
    fut["horizon_day"] = (fut["date_day"] - as_of).dt.days
    fut["as_of_date"] = as_of
    keep = [
        "as_of_date",
        "date_day",
        "horizon_day",
        "store_id",
        "city",
        "sku_id",
        "category",
        "baseline",
        "yhat_A",
        "yhat_B",
        "units_sold",
        "is_stockout",
        "festival_name",
        "is_festival_window",
    ]
    return fut[keep].rename(columns={"units_sold": "actual_units"}), models


def main() -> None:
    """Backtest, evaluate, chart, fit final models, explain, persist."""
    import sys

    from sutra.forecasting.explain import global_importance

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    cfg = load_config("forecast")
    t0 = time.time()
    if "--eval-only" in sys.argv:  # re-score saved backtest predictions without retraining
        con = duckdb.connect(str(paths.warehouse_path()), read_only=True)
        pred = con.execute("select * from ml.backtest_predictions").df()
        con.close()
        _report(pred)
        return
    panel = load_panel()
    df = build_features(panel, cfg["horizon_days"])
    df["baseline"] = seasonal_naive(df, cfg["horizon_days"])
    log.info("features built: %d rows in %.0fs", len(df), time.time() - t0)

    pred = run_backtest(df, cfg)
    res = _report(pred)

    fc, models = final_forecast(df, cfg)
    for m in models.values():
        m.save(paths.artifacts_dir() / "models")
    persist(pred, fc)
    imp = global_importance(models["B"], df, cfg)
    imp.to_csv(paths.REPORTS_DIR / "shap_global_importance.csv", index=False)
    print(json.dumps(res["headline"], indent=2))
    log.info("done in %.0fs", time.time() - t0)


def _report(pred: pd.DataFrame) -> dict[str, Any]:
    """Evaluate predictions and write metrics JSON/Markdown and the headline chart."""
    from sutra.forecasting.explain import plot_festival_errors

    res = evaluate(pred)
    paths.REPORTS_DIR.mkdir(exist_ok=True)
    paths.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (paths.REPORTS_DIR / "forecast_metrics.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8"
    )
    write_metrics_md(res, paths.REPORTS_DIR / "forecast_metrics.md")
    plot_festival_errors(res, paths.FIGURES_DIR / "festival_error_a_vs_b.png")
    print(json.dumps(res["headline"], indent=2))
    return res


if __name__ == "__main__":
    main()
