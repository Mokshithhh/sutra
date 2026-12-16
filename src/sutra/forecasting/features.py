"""Feature engineering for the global SKU x store x day demand model.

All demand-history features are anchored at least ``horizon`` days before the target date, so a
single model forecasts every day of the next 14 without recursion and without leakage.
Variant A = history + generic calendar. Variant B = A + India signals (festivals, weather,
salary days, regional holidays).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["store_id", "sku_id", "category", "city"]
BASE_FEATURES = [
    *CATEGORICAL,
    "unit_price_inr",
    "is_perishable",
    "shelf_life_days",
    "dow",
    "month",
    "week_of_year",
    "lag_h",
    "lag_h7",
    "lag_h14",
    "lag_364",
    "roll_mean_7",
    "roll_mean_28",
    "roll_std_28",
    "roll_mean_same_dow_4",
    "stockout_share_28",
]
INDIA_FEATURES = [
    "festival_intensity",
    "is_festival_window",
    "days_to_festival",
    "days_to_next_festival",
    "festival_name",
    "sku_festival_match",
    "is_regional_holiday",
    "temp_max_c",
    "rainfall_mm",
    "humidity_pct",
    "is_heatwave",
    "is_heavy_rain",
    "day_of_month",
    "is_salary_window",
]
CATEGORICAL_B = [*CATEGORICAL, "festival_name"]


def feature_list(variant: str) -> list[str]:
    """Features used by model variant 'A' (no India signals) or 'B' (with)."""
    return BASE_FEATURES if variant == "A" else BASE_FEATURES + INDIA_FEATURES


def categorical_list(variant: str) -> list[str]:
    """Categorical features for the variant."""
    return CATEGORICAL if variant == "A" else CATEGORICAL_B


def add_history_features(df: pd.DataFrame, horizon: int = 14) -> pd.DataFrame:
    """Add lag / rolling features anchored ``horizon`` days back. ``df`` must be zero-filled daily.

    Stockout days are masked (NaN) before computing rolling statistics, because sales on those
    days understate demand.
    """
    df = df.sort_values(["store_id", "sku_id", "date_day"]).reset_index(drop=True)
    g = df.groupby(["store_id", "sku_id"], sort=False, observed=True)
    y = df["units_sold"].where(~df["is_stockout"])  # censored days -> NaN
    yg = y.groupby([df["store_id"], df["sku_id"]], sort=False, observed=True)

    df["lag_h"] = g["units_sold"].shift(horizon)
    df["lag_h7"] = g["units_sold"].shift(horizon + 7)
    df["lag_h14"] = g["units_sold"].shift(horizon + 14)
    df["lag_364"] = g["units_sold"].shift(364)
    shifted = yg.shift(horizon)
    sg = shifted.groupby([df["store_id"], df["sku_id"]], sort=False, observed=True)
    df["roll_mean_7"] = _grolling(sg, 7, 3, "mean")
    df["roll_mean_28"] = _grolling(sg, 28, 7, "mean")
    df["roll_std_28"] = _grolling(sg, 28, 7, "std")
    # Same weekday, 4 most recent available weeks (anchored at >= horizon days back).
    same_dow = [
        g["units_sold"].shift(horizon + k)
        for k in range(7 - horizon % 7 if horizon % 7 else 0, 35, 7)
    ]
    df["roll_mean_same_dow_4"] = pd.concat(same_dow[:4], axis=1).mean(axis=1)
    so = (
        df["is_stockout"]
        .astype(float)
        .groupby([df["store_id"], df["sku_id"]], sort=False, observed=True)
        .shift(horizon)
    )
    df["stockout_share_28"] = _grolling(
        so.groupby([df["store_id"], df["sku_id"]], sort=False, observed=True), 28, 7, "mean"
    )
    return df


def _grolling(
    grouped: pd.core.groupby.SeriesGroupBy, window: int, min_periods: int, how: str
) -> pd.Series:
    """Vectorised per-group rolling statistic aligned back to the original index."""
    r = getattr(grouped.rolling(window, min_periods=min_periods), how)()
    return r.reset_index(level=list(range(r.index.nlevels - 1)), drop=True).sort_index()


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generic calendar features (both variants) and India calendar features (variant B)."""
    d = pd.to_datetime(df["date_day"])
    df["dow"] = d.dt.dayofweek.astype("int8")
    df["month"] = d.dt.month.astype("int8")
    df["week_of_year"] = d.dt.isocalendar().week.astype("int16").to_numpy()
    df["day_of_month"] = d.dt.day.astype("int8")
    df["is_salary_window"] = (df["day_of_month"] <= 5).astype("int8")
    df["sku_festival_match"] = (
        df["festival_tag"].notna() & (df["festival_tag"] == df["festival_name"])
    ).astype("int8")
    df["days_to_festival"] = df["days_to_festival"].astype(float)
    for c in [
        "is_festival_window",
        "is_regional_holiday",
        "is_heatwave",
        "is_heavy_rain",
        "is_perishable",
    ]:
        df[c] = df[c].fillna(False).astype("int8")
    return df


def to_categorical(
    df: pd.DataFrame, categories: dict[str, list[str]] | None = None
) -> dict[str, list[str]]:
    """Cast categorical columns in place with stable category lists; returns the lists used."""
    cats = categories or {}
    for c in CATEGORICAL_B:
        if c not in df:
            continue
        if c not in cats:
            cats[c] = sorted(df[c].dropna().astype(str).unique().tolist())
        df[c] = pd.Categorical(
            df[c].astype("object").where(df[c].notna(), None), categories=cats[c]
        )
    return cats


def perturb_weather(
    df: pd.DataFrame, temp_sd: float, rain_log_sd: float, seed: int = 0
) -> pd.DataFrame:
    """Simulate weather-forecast error on future days (we never know tomorrow's weather exactly)."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    # One forecast error per city-day (all stores in a city see the same forecast).
    keys = out["city"].astype(str) + "|" + out["date_day"].astype(str)
    codes, uniq = pd.factorize(keys)
    t_err = rng.normal(0, temp_sd, len(uniq))[codes]
    r_err = np.exp(rng.normal(0, rain_log_sd, len(uniq)))[codes]
    out["temp_max_c"] = out["temp_max_c"] + t_err
    out["rainfall_mm"] = out["rainfall_mm"] * r_err
    out["is_heatwave"] = (out["temp_max_c"] >= 40).astype("int8")
    out["is_heavy_rain"] = (out["rainfall_mm"] >= 30).astype("int8")
    return out
