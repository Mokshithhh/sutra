"""True (latent) customer demand at SKU x store x day.

demand = base x store size x SKU-store affinity x trend x weekday x festival x weather x salary-day
         x holiday x gamma-Poisson noise
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sutra.data_gen import calendar as cal
from sutra.data_gen.entities import Entities
from sutra.data_gen.weather import weather_multipliers


@dataclass
class DemandResult:
    """Latent demand plus its expected value (lambda) and the drivers, for diagnostics."""

    demand: np.ndarray  # (D, S, K) realised demand
    expected: np.ndarray  # (D, S, K) mean demand (lambda)
    active: np.ndarray  # (S, K) assortment mask


def generate_demand(
    cfg: dict[str, Any],
    ent: Entities,
    dates: pd.DatetimeIndex,
    weather: pd.DataFrame,
    rng: np.random.Generator,
    dispersion: float = 8.0,
    annual_growth: float = 0.15,
) -> DemandResult:
    """Simulate demand for every (day, store, SKU)."""
    stores, skus = ent.stores, ent.skus
    cities = list(ent.cities["city"])
    categories = list(cfg["categories"].keys())
    cat_of_sku = skus["category"].map({c: i for i, c in enumerate(categories)}).values
    city_of_store = stores["city"].map({c: i for i, c in enumerate(cities)}).values

    weekend = np.array([cfg["categories"][c]["weekend"] for c in categories])
    rain_qc = np.array([cfg["categories"][c]["rain_qc"] for c in categories])
    heat = np.array([cfg["categories"][c]["heat"] for c in categories])

    fest_cat, fest_sku = cal.festival_multipliers(
        cfg, dates, cities, categories, list(skus["category"]), list(skus["festival_tag"])
    )
    wx = weather_multipliers(weather, cfg, dates, cities, rain_qc, heat)  # (D, C, Kc)
    sal = cal.salary_multiplier(cfg, dates, categories)  # (D, Kc)
    wkd = cal.weekday_multiplier(dates, weekend)  # (D, Kc)
    hol = cal.holiday_multiplier(cfg, dates, cities)  # (D, C)

    t_years = (dates - dates[0]).days.values / 365.25
    trend = 1 + annual_growth * t_years  # quick commerce is growing fast

    n_s, n_k = len(stores), len(skus)
    affinity = np.clip(rng.lognormal(0, 0.35, (n_s, n_k)), 0.3, 3.0)
    active = rng.random((n_s, n_k)) < 0.96

    base = (
        skus["_base_daily"].values[None, :]
        * stores["_size_factor"].values[:, None]
        * affinity
        * active
    )

    # Combine category-level drivers, then map categories -> SKUs and cities -> stores.
    cat_drivers = fest_cat * wx * (sal * wkd)[:, None, :] * hol[:, :, None]  # (D, C, Kc)
    drivers = cat_drivers[:, city_of_store][:, :, cat_of_sku]  # (D, S, K)
    drivers *= fest_sku[:, city_of_store, :]
    expected = (base[None] * drivers * trend[:, None, None]).astype(np.float32)

    gamma = rng.gamma(shape=dispersion, scale=expected / dispersion)
    is_kg = (skus["uom"] == "kg").values[None, None, :]
    # kg SKUs are sold in 0.5 kg steps; unit SKUs in whole units.
    demand = np.where(is_kg, rng.poisson(gamma * 2) / 2.0, rng.poisson(gamma)).astype(np.float32)
    return DemandResult(demand=demand, expected=expected, active=active)
