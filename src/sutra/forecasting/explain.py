"""Explainability: SHAP global importance, per-prediction driver breakdown, and the headline chart."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from sutra import paths  # noqa: E402
from sutra.forecasting import features as F  # noqa: E402
from sutra.forecasting.model import TrainedModel  # noqa: E402

# Reference palette (validated): slot 1 blue, slot 2 orange; neutral gray for the reference baseline.
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

FEATURE_LABELS: dict[str, str] = {
    "lag_h": "sales 14 days ago",
    "lag_h7": "sales 21 days ago",
    "lag_h14": "sales 28 days ago",
    "lag_364": "sales same day last year",
    "roll_mean_7": "recent 7-day average (lagged)",
    "roll_mean_28": "recent 28-day average (lagged)",
    "roll_std_28": "recent volatility",
    "roll_mean_same_dow_4": "same-weekday average",
    "stockout_share_28": "recent stockout share",
    "festival_intensity": "festival intensity in this city",
    "is_festival_window": "inside a festival window",
    "days_to_festival": "days to festival",
    "days_to_next_festival": "days to next major festival",
    "festival_name": "festival",
    "sku_festival_match": "SKU is a festival item for this festival",
    "is_regional_holiday": "regional holiday",
    "temp_max_c": "max temperature",
    "rainfall_mm": "rainfall",
    "humidity_pct": "humidity",
    "is_heatwave": "heatwave",
    "is_heavy_rain": "heavy rain",
    "day_of_month": "day of month",
    "is_salary_window": "salary-day window",
    "dow": "day of week",
    "month": "month",
    "week_of_year": "week of year",
    "unit_price_inr": "price",
    "shelf_life_days": "shelf life",
    "is_perishable": "perishable",
    "store_id": "store",
    "sku_id": "SKU",
    "category": "category",
    "city": "city",
}
INDIA = set(F.INDIA_FEATURES)


def _style(ax: plt.Axes) -> None:
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_festival_errors(res: dict[str, Any], out: Path) -> None:
    """Headline chart: planning-level WAPE per festival window for baseline, model A and model B."""
    r = res["planning"]
    fests = sorted(
        r["by_festival"],
        key=lambda f: -(r["by_festival"][f]["A"]["wape"] - r["by_festival"][f]["B"]["wape"]),
    )
    labels = ["All festival windows", *fests]
    blocks = [r["festival_windows"], *[r["by_festival"][f] for f in fests]]
    series = [
        ("Seasonal naive", "baseline", GRAY),
        ("A: no India signals", "A", ORANGE),
        ("B: + festivals, weather, salary day", "B", BLUE),
    ]
    y = np.arange(len(labels))
    h = 0.26
    fig, ax = plt.subplots(figsize=(8, 0.62 * len(labels) + 1.6), dpi=150)
    for i, (name, key, color) in enumerate(series):
        vals = [b[key]["wape"] for b in blocks]
        ax.barh(
            y + (i - 1) * h,
            vals,
            height=h - 0.04,
            color=color,
            label=name,
            edgecolor="white",
            linewidth=1,
        )
        if key == "B":
            for yy, v in zip(y, vals, strict=True):
                ax.text(v + 0.3, yy + h, f"{v:.1f}%", va="center", fontsize=8, color=INK)
        if key == "A":
            for yy, v in zip(y, vals, strict=True):
                ax.text(v + 0.3, yy, f"{v:.1f}%", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, labels, fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("WAPE, % (lower is better)", color=INK2, fontsize=9)
    _style(ax)
    hl = res["headline"]
    ax.set_title(
        f"Forecast error in festival windows, store x category x day (14-day lead)\n"
        f"B vs A: {hl['planning_festival_wape_A']:.1f}% -> {hl['planning_festival_wape_B']:.1f}% WAPE "
        f"({hl['planning_festival_wape_reduction_pct']:.0f}% lower)",
        loc="left",
        fontsize=11,
        color=INK,
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0, -0.045 * 14 / len(labels)),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.01,
        0.01,
        "Synthetic data. Rolling-origin backtest over 2025; stockout days excluded.",
        fontsize=7,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def _explainer(model: TrainedModel) -> shap.TreeExplainer:
    return shap.TreeExplainer(model.booster)


def shap_values(model: TrainedModel, rows: pd.DataFrame) -> tuple[np.ndarray, float, pd.DataFrame]:
    """SHAP values (log-demand scale) for rows; returns (values, expected_value, X)."""
    X = rows[model.features].copy()
    F.to_categorical(X, model.categories)
    ex = _explainer(model)
    vals = ex.shap_values(X)
    base = float(np.atleast_1d(ex.expected_value)[0])
    return np.asarray(vals), base, X


def global_importance(
    model: TrainedModel, df: pd.DataFrame, cfg: dict[str, Any], out_png: Path | None = None
) -> pd.DataFrame:
    """Mean |SHAP| per feature on a random sample; saves a bar chart. India signals highlighted."""
    rows = df[df["lag_h14"].notna()].sample(
        n=min(cfg.get("shap_sample_rows", 20000), len(df)), random_state=0
    )
    vals, _, _ = shap_values(model, rows)
    imp = pd.DataFrame({"feature": model.features, "mean_abs_shap": np.abs(vals).mean(axis=0)})
    imp["label"] = imp["feature"].map(FEATURE_LABELS).fillna(imp["feature"])
    imp["india_signal"] = imp["feature"].isin(INDIA)
    imp = imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.barh(
        top["label"],
        top["mean_abs_shap"],
        color=[BLUE if s else GRAY for s in top["india_signal"]],
        height=0.7,
    )
    ax.set_xlabel("mean |SHAP| (log-demand scale)", color=INK2, fontsize=9)
    ax.tick_params(axis="y", labelsize=8, colors=INK)
    _style(ax)
    ax.set_title(
        "Top demand drivers, model B (blue = India signal)", loc="left", fontsize=11, color=INK
    )
    fig.tight_layout()
    fig.savefig(out_png or (paths.FIGURES_DIR / "shap_global_importance.png"))
    plt.close(fig)
    return imp


def _describe(feature: str, value: Any) -> str:
    label = FEATURE_LABELS.get(feature, feature)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return f"{label}: n/a"
    if feature == "temp_max_c":
        return f"max temperature {float(value):.0f}°C"
    if feature == "rainfall_mm":
        return f"rainfall {float(value):.0f} mm"
    if feature in ("days_to_festival", "days_to_next_festival"):
        return f"{label}: {int(value)}"
    if feature == "festival_name":
        return f"festival: {value}"
    if feature in (
        "is_festival_window",
        "is_heatwave",
        "is_heavy_rain",
        "is_salary_window",
        "is_regional_holiday",
        "sku_festival_match",
    ):
        return label if int(value) else f"not {label}"
    if isinstance(value, (int, float, np.floating, np.integer)):
        return f"{label} = {float(value):.1f}"
    return f"{label} = {value}"


def explain_rows(model: TrainedModel, rows: pd.DataFrame, top_k: int = 6) -> list[dict[str, Any]]:
    """Per-prediction driver breakdown.

    Returns, per row, the prediction and the top drivers with their multiplicative effect on demand
    (SHAP values are additive in log space, so exp(phi) is a multiplier: 1.8 = +80%).
    """
    vals, base, X = shap_values(model, rows)
    preds = model.predict(rows)
    out = []
    for i in range(len(rows)):
        order = np.argsort(-np.abs(vals[i]))[:top_k]
        drivers = []
        for j in order:
            f = model.features[j]
            v = X.iloc[i, j]
            drivers.append(
                {
                    "feature": f,
                    "label": FEATURE_LABELS.get(f, f),
                    "value": None if pd.isna(v) else (v if isinstance(v, str) else float(v)),
                    "description": _describe(f, v),
                    "shap": round(float(vals[i, j]), 4),
                    "multiplier": round(float(np.exp(vals[i, j])), 3),
                    "impact_pct": round(100 * (float(np.exp(vals[i, j])) - 1), 1),
                    "india_signal": f in INDIA,
                }
            )
        out.append(
            {
                "prediction": round(float(preds[i]), 2),
                "baseline_demand": round(float(np.exp(base)), 2),
                "drivers": drivers,
            }
        )
    return out


def explain_forecast(
    store_id: str, sku_id: str, date: str, variant: str = "B", top_k: int = 6
) -> dict[str, Any]:
    """Explain the saved model's forecast for one store x SKU x day (used by the agent and API)."""
    from sutra.forecasting.model import build_features, load_panel

    model = TrainedModel.load(paths.artifacts_dir() / "models", variant)
    panel = load_panel(store_id=store_id, sku_id=sku_id)
    if panel.empty:
        raise ValueError(f"No data for {store_id} / {sku_id}")
    feats = build_features(panel)
    row = feats[feats["date_day"] == pd.Timestamp(date)]
    if row.empty:
        raise ValueError(f"No feature row for {date}")
    res = explain_rows(model, row, top_k)[0]
    res.update(
        {
            "store_id": store_id,
            "sku_id": sku_id,
            "date": str(pd.Timestamp(date).date()),
            "model": f"lgbm_{variant}",
        }
    )
    return res
