"""Phase 4: feature engineering (leakage, censoring), baseline, metrics, model and SHAP drivers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sutra.forecasting import features as F
from sutra.forecasting.explain import explain_rows
from sutra.forecasting.model import metrics, seasonal_naive, train


def _panel(n_days: int = 120, stores: int = 2, skus: int = 2, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days)
    rows = []
    for s in range(stores):
        for k in range(skus):
            fest = np.zeros(n_days)
            fest[60:70] = 1.0
            y = rng.poisson(10 * (1 + 2 * fest) * (1 + 0.2 * (dates.dayofweek >= 5)))
            for i, d in enumerate(dates):
                rows.append(
                    {
                        "date_day": d,
                        "store_id": f"S{s}",
                        "sku_id": f"K{k}",
                        "city": "Delhi",
                        "category": "sweets_dry_fruits",
                        "is_perishable": False,
                        "units_sold": float(y[i]),
                        "is_stockout": False,
                        "unit_price_inr": 100.0,
                        "shelf_life_days": 365.0,
                        "festival_tag": "Diwali" if k == 0 else None,
                        "festival_intensity": fest[i],
                        "festival_name": "Diwali" if fest[i] else None,
                        "is_festival_window": bool(fest[i]),
                        "days_to_festival": (70 - i) if fest[i] else np.nan,
                        "days_to_next_festival": max(70 - i, 0) if i <= 70 else 61,
                        "is_regional_holiday": False,
                        "temp_max_c": 30.0,
                        "rainfall_mm": 0.0,
                        "humidity_pct": 50.0,
                        "is_heatwave": False,
                        "is_heavy_rain": False,
                    }
                )
    df = pd.DataFrame(rows)
    for c in ["store_id", "sku_id", "category", "city"]:
        df[c] = df[c].astype("category")
    return df


def _features(df: pd.DataFrame) -> pd.DataFrame:
    return F.add_calendar_features(F.add_history_features(df, 14))


def test_lags_are_anchored_at_horizon() -> None:
    f = _features(_panel())
    one = f[(f["store_id"] == "S0") & (f["sku_id"] == "K0")].reset_index(drop=True)
    assert one.loc[40, "lag_h"] == one.loc[26, "units_sold"]
    assert one.loc[40, "lag_h14"] == one.loc[12, "units_sold"]


def test_no_leakage_from_last_horizon_days() -> None:
    df = _panel()
    base = _features(df)
    tampered = df.copy()
    t = pd.Timestamp("2024-03-15")
    window = (tampered["date_day"] > t - pd.Timedelta(days=14)) & (tampered["date_day"] < t)
    tampered.loc[window, "units_sold"] = 9999.0
    tampered.loc[window, "is_stockout"] = True
    tf = _features(tampered)
    cols = [
        "lag_h",
        "lag_h7",
        "roll_mean_7",
        "roll_mean_28",
        "roll_std_28",
        "roll_mean_same_dow_4",
        "stockout_share_28",
    ]
    a = base[base["date_day"] == t].sort_values(["store_id", "sku_id"])[cols].to_numpy()
    b = tf[tf["date_day"] == t].sort_values(["store_id", "sku_id"])[cols].to_numpy()
    np.testing.assert_allclose(a, b)


def test_stockout_days_masked_in_rolling() -> None:
    df = _panel()
    df.loc[(df["date_day"] == "2024-02-01"), ["units_sold", "is_stockout"]] = [0.0, True]
    f = _features(df)
    one = f[(f["store_id"] == "S0") & (f["sku_id"] == "K0")].set_index("date_day")
    t = pd.Timestamp("2024-02-01") + pd.Timedelta(days=14)
    raw = df[(df["store_id"] == "S0") & (df["sku_id"] == "K0")].set_index("date_day")["units_sold"]
    window = raw[t - pd.Timedelta(days=20) : t - pd.Timedelta(days=14)].drop(
        pd.Timestamp("2024-02-01")
    )
    assert one.loc[t, "roll_mean_7"] == pytest.approx(window.mean())


def test_variant_feature_sets() -> None:
    a, b = set(F.feature_list("A")), set(F.feature_list("B"))
    assert a < b
    assert not (a & set(F.INDIA_FEATURES))
    assert {"festival_intensity", "temp_max_c", "is_salary_window", "sku_festival_match"} <= b


def test_seasonal_naive_and_metrics() -> None:
    f = _features(_panel())
    f["baseline"] = seasonal_naive(f, 14)
    one = f[(f["store_id"] == "S1") & (f["sku_id"] == "K1")].reset_index(drop=True)
    assert one.loc[50, "baseline"] == one.loc[36, "units_sold"]
    m = metrics(np.array([10.0, 0.0, 20.0]), np.array([12.0, 1.0, 15.0]))
    assert m["wape"] == pytest.approx(100 * 8 / 30)
    assert m["bias"] == pytest.approx(100 * (28 - 30) / 30)
    assert m["mape"] == pytest.approx(100 * (0.2 + 0.25) / 2)


def test_weather_noise_is_per_city_day() -> None:
    df = _panel()
    p = F.perturb_weather(df, 2.0, 0.5, seed=1)
    per_day = p.groupby("date_day")["temp_max_c"].nunique()
    assert (per_day == 1).all()
    assert not np.allclose(p["temp_max_c"], df["temp_max_c"])


def test_model_b_learns_festival_and_explains() -> None:
    f = _features(_panel(n_days=200))
    params = {
        "objective": "tweedie",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "num_boost_round": 80,
        "verbose": -1,
        "seed": 0,
    }
    end = pd.Timestamp("2024-07-01")
    m = train(f, "B", params, end)
    rows = f[(f["date_day"] == "2024-03-08")].copy()  # inside the festival block
    preds = m.predict(rows)
    assert (preds >= 0).all()
    ex = explain_rows(m, rows.head(1), top_k=5)
    assert len(ex[0]["drivers"]) == 5
    assert any(d["india_signal"] for d in ex[0]["drivers"])
    assert all(d["multiplier"] > 0 for d in ex[0]["drivers"])
