"""Data loading, LightGBM training/prediction, seasonal-naive baseline and error metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from sutra import paths
from sutra.forecasting import features as F

QUERY = """
select
    d.date_day, d.store_id, d.city, d.sku_id, d.category, d.is_perishable,
    d.units_sold, d.is_stockout,
    k.unit_price_inr, k.shelf_life_days, k.festival_tag,
    c.festival_intensity, c.festival_name, c.is_festival_window, c.days_to_festival,
    c.days_to_next_festival, c.is_regional_holiday, c.temp_max_c, c.rainfall_mm, c.humidity_pct,
    c.is_heatwave, c.is_heavy_rain
from gold.fct_daily_demand d
join gold.dim_sku k using (sku_id)
left join gold.dim_city_calendar c on c.date_day = d.date_day and c.city = d.city
"""


def load_panel(
    db_path: Path | None = None, store_id: str | None = None, sku_id: str | None = None
) -> pd.DataFrame:
    """Load the zero-filled demand panel joined with SKU attributes and India signals.

    Optionally restrict to one store and/or SKU (used for on-demand explanations).
    """
    where, params = [], []
    if store_id:
        where.append("d.store_id = ?")
        params.append(store_id)
    if sku_id:
        where.append("d.sku_id = ?")
        params.append(sku_id)
    sql = QUERY + (" where " + " and ".join(where) if where else "")
    con = duckdb.connect(str(db_path or paths.warehouse_path()), read_only=True)
    try:
        df = con.execute(sql, params).df()
    finally:
        con.close()
    df["date_day"] = pd.to_datetime(df["date_day"])
    df["is_stockout"] = df["is_stockout"].fillna(False).astype(bool)
    df["shelf_life_days"] = df["shelf_life_days"].fillna(365).astype(float)
    for c in ["store_id", "sku_id", "category", "city"]:
        df[c] = df[c].astype("category")
    return df


def build_features(panel: pd.DataFrame, horizon: int = 14) -> pd.DataFrame:
    """History + calendar features on the full panel."""
    df = F.add_history_features(panel, horizon)
    return F.add_calendar_features(df)


@dataclass
class TrainedModel:
    """A fitted LightGBM booster with the metadata needed to predict consistently."""

    variant: str
    booster: lgb.Booster
    features: list[str]
    categories: dict[str, list[str]]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict units for rows of ``df`` (features must be present)."""
        X = df[self.features].copy()
        F.to_categorical(X, self.categories)
        return np.clip(self.booster.predict(X), 0, None)

    def save(self, folder: Path) -> None:
        """Persist the booster and metadata."""
        import json

        folder.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(folder / f"lgbm_{self.variant}.txt"))
        meta = {"variant": self.variant, "features": self.features, "categories": self.categories}
        (folder / f"lgbm_{self.variant}.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, folder: Path, variant: str) -> TrainedModel:
        """Load a persisted model."""
        import json

        meta = json.loads((folder / f"lgbm_{variant}.json").read_text())
        booster = lgb.Booster(model_file=str(folder / f"lgbm_{variant}.txt"))
        return cls(variant, booster, meta["features"], meta["categories"])


def training_rows(df: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Rows usable for training: before ``end``, with history, and not censored by a stockout."""
    m = (df["date_day"] < end) & df["lag_h14"].notna() & ~df["is_stockout"]
    return df.loc[m]


def train(
    df: pd.DataFrame, variant: str, params: dict[str, Any], end: pd.Timestamp
) -> TrainedModel:
    """Fit variant A or B on all usable rows before ``end``."""
    feats = F.feature_list(variant)
    tr = training_rows(df, end)
    X = tr[feats].copy()
    cats = F.to_categorical(X)
    p = {k: v for k, v in params.items() if k != "num_boost_round"}
    ds = lgb.Dataset(
        X,
        label=tr["units_sold"].to_numpy(float),
        categorical_feature=F.categorical_list(variant),
        free_raw_data=True,
    )
    booster = lgb.train(p, ds, num_boost_round=params.get("num_boost_round", 400))
    return TrainedModel(variant, booster, feats, cats)


def seasonal_naive(df: pd.DataFrame, horizon: int = 14) -> pd.Series:
    """Seasonal-naive baseline: same weekday, the most recent week available at a ``horizon`` lead."""
    lag = horizon if horizon % 7 == 0 else horizon + (7 - horizon % 7)
    return df.groupby(["store_id", "sku_id"], sort=False, observed=True)["units_sold"].shift(lag)


def metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    """WAPE, MAPE (rows with y > 0) and bias, as percentages."""
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    denom = y.sum()
    pos = y > 0
    return {
        "wape": float(100 * np.abs(y - yhat).sum() / denom) if denom else float("nan"),
        "mape": float(100 * np.mean(np.abs(y[pos] - yhat[pos]) / y[pos]))
        if pos.any()
        else float("nan"),
        "bias": float(100 * (yhat.sum() - denom) / denom) if denom else float("nan"),
        "n": int(len(y)),
        "units": float(denom),
    }
