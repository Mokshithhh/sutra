"""India-aware calendar: festivals (with regional intensity), regional holidays, salary days, weekdays."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

WEEKDAY_BASE = np.array(
    [0.95, 0.93, 0.95, 0.97, 1.02, 1.0, 1.03]
)  # Mon..Sun (Sat/Sun scaled by category)


def festival_calendar(cfg: dict[str, Any], cities: list[str]) -> pd.DataFrame:
    """Build the festival_calendar table: one row per (event, date, city) with regional intensity.

    Columns: event_date, event_name, event_type, city, intensity, window_start, window_end.
    """
    rows: list[dict[str, Any]] = []
    for name, dates in cfg["festival_dates"].items():
        fcfg = cfg["festivals"][name]
        for d in dates:
            day = pd.Timestamp(d)
            for city in cities:
                intensity = fcfg["regions"].get(city, fcfg["regions"].get("*", 0.0))
                if intensity <= 0:
                    continue
                rows.append(
                    {
                        "event_date": day.date(),
                        "event_name": name,
                        "event_type": "festival",
                        "city": city,
                        "intensity": float(intensity),
                        "window_start": (day - pd.Timedelta(days=fcfg["ramp_days"])).date(),
                        "window_end": (day + pd.Timedelta(days=fcfg["post_days"])).date(),
                    }
                )
    for h in cfg["regional_holidays"]:
        targets = cities if h["cities"] == ["*"] else [c for c in h["cities"] if c in cities]
        for city in targets:
            day = pd.Timestamp(h["date"]).date()
            rows.append(
                {
                    "event_date": day,
                    "event_name": h["name"],
                    "event_type": "regional_holiday",
                    "city": city,
                    "intensity": 1.0,
                    "window_start": day,
                    "window_end": day,
                }
            )
    return (
        pd.DataFrame(rows).sort_values(["event_date", "city", "event_name"]).reset_index(drop=True)
    )


def festival_weight(offset: np.ndarray, ramp_days: int, post_days: int) -> np.ndarray:
    """Shape of a festival effect by day offset from the festival day (0 = festival day).

    Returns weights in roughly [-0.2, 1]: convex ramp-up peaking the day before, a partial
    effect on the day itself and a mild post-festival dip.
    """
    w = np.zeros_like(offset, dtype=float)
    ramp = (offset < 0) & (offset >= -ramp_days)
    w[ramp] = ((ramp_days + offset[ramp] + 1) / ramp_days) ** 1.6
    w[offset == 0] = 0.6
    post = (offset > 0) & (offset <= post_days)
    w[post] = -0.18
    return w


def festival_multipliers(
    cfg: dict[str, Any],
    dates: pd.DatetimeIndex,
    cities: list[str],
    categories: list[str],
    sku_categories: list[str],
    sku_tags: list[str | None],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute festival demand multipliers.

    Returns
    -------
    cat_mult : array (n_days, n_cities, n_categories)
    sku_extra : array (n_days, n_cities, n_skus) extra multiplier for festival-tagged SKUs.
    """
    n_d, n_c, n_k = len(dates), len(cities), len(categories)
    cat_mult = np.ones((n_d, n_c, n_k))
    sku_extra = np.ones((n_d, n_c, len(sku_tags)))
    day_num = dates.values.astype("datetime64[D]").astype(np.int64)
    cat_idx = {c: i for i, c in enumerate(categories)}

    for name, fdates in cfg["festival_dates"].items():
        fcfg = cfg["festivals"][name]
        for fd in fdates:
            fnum = np.datetime64(fd, "D").astype(np.int64)
            offset = day_num - fnum
            w = festival_weight(offset, fcfg["ramp_days"], fcfg["post_days"])
            if not np.any(w != 0):
                continue
            for ci, city in enumerate(cities):
                intensity = fcfg["regions"].get(city, fcfg["regions"].get("*", 0.0))
                if intensity <= 0:
                    continue
                for cat, up in fcfg["uplift"].items():
                    if cat not in cat_idx:
                        continue
                    eff = np.where(w >= 0, 1 + intensity * (up - 1) * w, 1 + intensity * w)
                    cat_mult[:, ci, cat_idx[cat]] *= eff
                for si, tag in enumerate(sku_tags):
                    if tag == name:
                        boost = 4.0 if sku_categories[si] == "sweets_dry_fruits" else 2.5
                        eff = np.where(w >= 0, 1 + intensity * (boost - 1) * w, 1.0)
                        sku_extra[:, ci, si] *= eff
    return cat_mult, sku_extra


def holiday_multiplier(
    cfg: dict[str, Any], dates: pd.DatetimeIndex, cities: list[str]
) -> np.ndarray:
    """Small demand lift on regional public holidays. Shape (n_days, n_cities)."""
    mult = np.ones((len(dates), len(cities)))
    idx = {d: i for i, d in enumerate(dates.date)}
    for h in cfg["regional_holidays"]:
        d = pd.Timestamp(h["date"]).date()
        if d not in idx:
            continue
        for ci, city in enumerate(cities):
            if h["cities"] == ["*"] or city in h["cities"]:
                mult[idx[d], ci] *= 1.08
    return mult


def salary_multiplier(
    cfg: dict[str, Any], dates: pd.DatetimeIndex, categories: list[str]
) -> np.ndarray:
    """Salary-day effect: lift in the first days of the month, dip at month end. Shape (n_days, n_cat)."""
    sd = cfg["salary_day"]
    mult = np.ones((len(dates), len(categories)))
    dom = dates.day.values
    days_in_month = dates.days_in_month.values
    early = dom <= sd["days"]
    late = dom > days_in_month - 4
    for k, cat in enumerate(categories):
        up = sd["uplift"].get(cat)
        if up is None:
            continue
        # Linear decay across the salary window: strongest on the 1st.
        decay = np.where(early, 1 - (dom - 1) / sd["days"], 0)
        mult[:, k] = np.where(early, 1 + (up - 1) * (0.5 + decay), 1.0)
        mult[late, k] = sd["month_end_dip"]
    return mult


def weekday_multiplier(dates: pd.DatetimeIndex, weekend_factors: np.ndarray) -> np.ndarray:
    """Weekly seasonality per category. Shape (n_days, n_cat)."""
    dow = dates.dayofweek.values
    base = WEEKDAY_BASE[dow][:, None] * np.ones((1, len(weekend_factors)))
    weekend = dow >= 5
    base[weekend] *= weekend_factors[None, :]
    return base
