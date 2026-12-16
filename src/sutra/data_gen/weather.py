"""Synthetic daily weather by city: temperature seasonality, monsoon rainfall and heatwave episodes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def generate_weather(
    cfg: dict[str, Any], dates: pd.DatetimeIndex, cities: list[str], rng: np.random.Generator
) -> pd.DataFrame:
    """Generate the weather_daily table (date, city, temp_max_c, temp_min_c, rainfall_mm, humidity_pct).

    * Temperature follows an annual cycle peaking in late May, cooled during the monsoon.
    * Rainfall is concentrated in each city's monsoon months (Chennai: Oct-Dec north-east monsoon).
    * Heatwave-prone cities get 2-3 multi-day heatwave episodes each April-June.
    """
    doy = dates.dayofyear.values
    months = dates.month.values
    n = len(dates)
    frames = []
    for city in cities:
        c = cfg["cities"][city]
        seasonal = c["base_temp"] + c["temp_amp"] * np.cos(2 * np.pi * (doy - 140) / 365.25)
        monsoon = np.isin(months, c["monsoon_months"])
        seasonal = seasonal - 3.0 * monsoon

        # AR(1) noise for realistic persistence.
        noise = np.zeros(n)
        eps = rng.normal(0, 1.2, n)
        for t in range(1, n):
            noise[t] = 0.7 * noise[t - 1] + eps[t]
        tmax = seasonal + noise

        if c["heatwave_prone"]:
            for year in np.unique(dates.year):
                n_waves = int(rng.integers(2, 4))
                season = np.where((dates.year == year) & np.isin(months, [4, 5, 6]))[0]
                if len(season) == 0:
                    continue
                for _ in range(n_waves):
                    start = int(rng.choice(season))
                    length = int(rng.integers(3, 8))
                    bump = rng.uniform(3.0, 5.5)
                    end = min(start + length, n)
                    ramp = np.sin(np.linspace(0.3, np.pi - 0.3, end - start))
                    tmax[start:end] += bump * ramp

        tmin = tmax - rng.uniform(7, 11) + rng.normal(0, 0.8, n) - 2.0 * (~monsoon)

        # Rainfall: monsoon days rainy with prob 0.65, gamma amounts; occasional cloudbursts.
        rain_prob = np.where(monsoon, 0.65, 0.05)
        rainy = rng.random(n) < rain_prob
        mean_amt = np.where(monsoon, c["monsoon_mm"] / 0.65, 4.0)
        amt = rng.gamma(shape=0.9, scale=mean_amt / 0.9)
        cloudburst = monsoon & (rng.random(n) < 0.03)
        amt = np.where(cloudburst, amt + rng.uniform(80, 200, n), amt)
        rain = np.where(rainy, amt, 0.0)

        humidity = np.clip(45 + 35 * monsoon + rain * 0.3 + rng.normal(0, 6, n), 15, 100)

        frames.append(
            pd.DataFrame(
                {
                    "date": dates.date,
                    "city": city,
                    "temp_max_c": np.round(tmax, 1),
                    "temp_min_c": np.round(tmin, 1),
                    "rainfall_mm": np.round(rain, 1),
                    "humidity_pct": np.round(humidity, 0),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def weather_multipliers(
    weather: pd.DataFrame,
    cfg: dict[str, Any],
    dates: pd.DatetimeIndex,
    cities: list[str],
    rain_qc: np.ndarray,
    heat: np.ndarray,
) -> np.ndarray:
    """Demand multiplier from weather. Shape (n_days, n_cities, n_categories).

    Rain shifts shoppers from kirana visits to quick-commerce orders (category-specific ``rain_qc``),
    heat lifts beverages, ice cream and dairy (``heat``) once temp_max exceeds ~36C.
    """
    heavy = cfg["weather"]["heavy_rain_mm"]
    w = weather.pivot(index="date", columns="city")
    rain = w["rainfall_mm"][cities].reindex(dates.date).values  # (D, C)
    tmax = w["temp_max_c"][cities].reindex(dates.date).values
    r = np.clip(rain / heavy, 0, 1.5)[:, :, None]
    h = np.clip((tmax - 36) / 6, 0, 1.5)[:, :, None]
    return (1 + (rain_qc[None, None, :] - 1) * r) * (1 + (heat[None, None, :] - 1) * h)
