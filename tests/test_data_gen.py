"""Tests for the Phase 1 synthetic data generator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sutra.config import load_config
from sutra.data_gen import calendar as cal
from sutra.data_gen.generate import generate
from sutra.data_gen.supply import age_stock, take_fifo


def _orders(d: Path) -> pd.DataFrame:
    return pd.concat(pd.read_parquet(f) for f in sorted((d / "raw" / "orders").glob("*.parquet")))


def _inventory(d: Path) -> pd.DataFrame:
    return pd.concat(
        pd.read_parquet(f) for f in sorted((d / "raw" / "inventory_snapshots").glob("*.parquet"))
    )


def _gt(d: Path) -> dict:
    return json.loads((d / "dq_ground_truth.json").read_text())


# --- Unit tests for simulation primitives -------------------------------------------------------


def test_take_fifo_consumes_oldest_first() -> None:
    stock = np.array([[[2.0, 3.0, 5.0]]])  # slot 0 expires first
    taken = take_fifo(stock, np.array([[4.0]]))
    np.testing.assert_allclose(taken[0, 0], [2.0, 2.0, 0.0])
    np.testing.assert_allclose(stock[0, 0], [0.0, 1.0, 5.0])


def test_take_fifo_never_exceeds_stock() -> None:
    stock = np.array([[[1.0, 1.0]]])
    taken = take_fifo(stock, np.array([[10.0]]))
    assert taken.sum() == pytest.approx(2.0)
    assert (stock >= 0).all()


def test_age_stock_expires_only_perishables() -> None:
    stock = np.array([[[4.0, 1.0], [7.0, 2.0]]])  # 1 location, 2 SKUs, 2 slots
    expired = age_stock(stock, np.array([True, False]))
    np.testing.assert_allclose(expired, [[4.0, 0.0]])
    np.testing.assert_allclose(stock[0, 0], [1.0, 0.0])
    np.testing.assert_allclose(stock[0, 1], [7.0, 2.0])  # non-perishable untouched


def test_festival_weight_shape() -> None:
    w = cal.festival_weight(np.arange(-12, 5), ramp_days=10, post_days=2)
    offsets = list(range(-12, 5))
    assert w[offsets.index(-11)] == 0  # before ramp
    assert w[offsets.index(-1)] == pytest.approx(1.0)  # peak the day before
    assert w[offsets.index(-5)] < w[offsets.index(-2)]  # monotone build-up
    assert w[offsets.index(1)] < 0  # post-festival dip
    assert w[offsets.index(4)] == 0


def test_festival_regional_intensity() -> None:
    cfg = load_config("data_gen")
    dates = pd.date_range("2025-09-20", "2025-10-05")
    cats = list(cfg["categories"])
    mult, _ = cal.festival_multipliers(cfg, dates, ["Kolkata", "Chennai"], cats, [], [])
    k = cats.index("sweets_dry_fruits")
    peak = dates.get_loc(pd.Timestamp("2025-09-29"))  # day before Durga Puja (Ashtami)
    assert mult[peak, 0, k] > 2.0  # Kolkata celebrates strongly
    assert mult[peak, 1, k] < 1.3  # Chennai barely


def test_salary_day_effect() -> None:
    cfg = load_config("data_gen")
    dates = pd.date_range("2025-03-01", "2025-03-31")
    cats = list(cfg["categories"])
    m = cal.salary_multiplier(cfg, dates, cats)
    k = cats.index("staples")
    assert m[0, k] > m[14, k] > m[-1, k]  # 1st > mid-month > month-end dip
    assert m[0, cats.index("ice_cream")] == 1.0  # unaffected category


# --- Integration tests on the generated sample ---------------------------------------------------


def test_expected_files_exist(sample_dir: Path) -> None:
    raw = sample_dir / "raw"
    for f in [
        "master/stores.csv",
        "master/skus.csv",
        "master/suppliers.csv",
        "master/warehouses.csv",
        "reference/festival_calendar.csv",
        "reference/weather_daily.csv",
        "procurement/purchase_orders.parquet",
        "procurement/shipments.parquet",
        "_manifest.json",
    ]:
        assert (raw / f).exists(), f
    assert list((raw / "orders").glob("*.parquet"))
    assert (sample_dir / "dq_ground_truth.json").exists()


def test_reproducible_with_seed(sample_dir: Path, tmp_path: Path) -> None:
    generate("sample", tmp_path)
    a = _orders(sample_dir).reset_index(drop=True)
    b = _orders(tmp_path).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_changes_data(sample_dir: Path, tmp_path: Path) -> None:
    generate("sample", tmp_path, seed=7)
    assert len(_orders(tmp_path)) != len(_orders(sample_dir)) or not _orders(tmp_path)[
        "quantity"
    ].equals(_orders(sample_dir)["quantity"])


def test_master_data_shapes(sample_dir: Path) -> None:
    cfg = load_config("data_gen")["profiles"]["sample"]
    stores = pd.read_csv(sample_dir / "raw/master/stores.csv")
    skus = pd.read_csv(sample_dir / "raw/master/skus.csv")
    assert len(stores) == sum(cfg["stores_per_city"].values())
    assert len(skus) == cfg["n_skus"]
    assert stores["store_id"].is_unique and skus["sku_id"].is_unique
    perishable = skus[skus["is_perishable"]]
    assert perishable["shelf_life_days"].notna().all()
    assert skus.loc[skus["category"] == "dairy", "shelf_life_days"].between(2, 5).all()
    assert not any(c.startswith("_") for c in skus.columns)  # latent columns not exported


def test_ground_truth_matches_bronze(sample_dir: Path) -> None:
    gt = _gt(sample_dir)["tables"]["orders"]
    issues = gt["issues"]
    o = _orders(sample_dir)
    skus = set(pd.read_csv(sample_dir / "raw/master/skus.csv")["sku_id"])

    assert len(o) == gt["rows_after_injection"]
    neg = set(o.loc[o["quantity"] < 0, "order_line_id"])
    assert neg == set(issues["negative_quantity"]["keys"])
    unknown = set(o.loc[~o["sku_id"].isin(skus), "order_line_id"])
    assert unknown == set(issues["unknown_sku"]["keys"])
    nulls = set(o.loc[o["store_id"].isna(), "order_line_id"])
    assert nulls == set(issues["null_store_id"]["keys"])
    grams = set(o.loc[o["unit"].isin(["g", "gm", "grams"]), "order_line_id"])
    um = set(issues["unit_mismatch"]["keys"])
    assert grams < um  # the rest are "silent" (grams labelled as kg)
    dup_ids = set(o.loc[o.duplicated("order_line_id", keep=False), "order_line_id"])
    dk = set(issues["duplicate_order"]["keys"])
    assert dup_ids < dk  # the rest are re-keyed copies with a new line id
    o = o.reset_index(drop=True)
    content = o["order_date"].astype(str) + "|" + o["store_id"].astype(str) + "|" + o["sku_id"]
    rekeyed = o["order_line_id"].isin(dk - dup_ids)
    assert content[rekeyed].isin(content[~rekeyed]).all()  # same business content as an original
    future = set(
        o.loc[
            pd.to_datetime(o["order_date"]) > pd.to_datetime(o["_ingested_at"]).dt.normalize(),
            "order_line_id",
        ]
    )
    assert future == set(issues["future_date"]["keys"])
    lag = (
        pd.to_datetime(o["_ingested_at"]).dt.normalize() - pd.to_datetime(o["order_date"])
    ).dt.days
    late = set(o.loc[lag > 2, "order_line_id"])
    assert late == set(issues["late_arriving"]["keys"])


def test_issue_rate_in_target_band(sample_dir: Path) -> None:
    gt = _gt(sample_dir)["tables"]["orders"]
    rate = gt["affected_rows"] / gt["rows_before_injection"]
    assert 0.03 <= rate <= 0.05


def test_issues_are_disjoint(sample_dir: Path) -> None:
    issues = _gt(sample_dir)["tables"]["orders"]["issues"]
    seen: set[str] = set()
    for v in issues.values():
        keys = set(v["keys"])
        assert not (keys & seen)
        seen |= keys


def test_clean_rows_are_valid(sample_dir: Path) -> None:
    o = _orders(sample_dir)
    bad = set().union(
        *[set(v["keys"]) for v in _gt(sample_dir)["tables"]["orders"]["issues"].values()]
    )
    clean = o[~o["order_line_id"].isin(bad)]
    assert (clean["quantity"] > 0).all()
    assert clean["store_id"].notna().all()
    assert clean["unit"].isin(["kg", "unit"]).all()


def test_inventory_non_negative_and_wastage_only_perishable(sample_dir: Path) -> None:
    inv = _inventory(sample_dir)
    gt = _gt(sample_dir)["tables"]["inventory_snapshots"]["issues"]
    assert (inv["on_hand_qty"] < 0).sum() == gt["inventory_negative_on_hand"]["count"]
    skus = pd.read_csv(sample_dir / "raw/master/skus.csv")
    non_perishable = set(skus.loc[~skus["is_perishable"], "sku_id"])
    assert inv.loc[inv["sku_id"].isin(non_perishable), "expired_qty"].sum() == 0
    assert inv.loc[~inv["sku_id"].isin(non_perishable), "expired_qty"].sum() > 0


def test_shipments_promised_vs_actual(sample_dir: Path) -> None:
    sh = pd.read_parquet(sample_dir / "raw/procurement/shipments.parquet")
    arrived = sh.dropna(subset=["actual_arrival_date"])
    delay = (
        pd.to_datetime(arrived["actual_arrival_date"]) - pd.to_datetime(arrived["promised_date"])
    ).dt.days
    assert (delay > 0).mean() > 0.05  # some late deliveries exist
    assert (delay <= 0).mean() > 0.5  # but most are on time


def test_monsoon_is_rainier(sample_dir: Path) -> None:
    w = pd.read_csv(sample_dir / "raw/reference/weather_daily.csv", parse_dates=["date"])
    m = w[w["city"] == "Mumbai"]
    assert (
        m[m["date"].dt.month.isin([7, 8])]["rainfall_mm"].mean()
        > 5 * m[m["date"].dt.month.isin([11])]["rainfall_mm"].mean()
    )


def test_diwali_lifts_sweets_sales(sample_dir: Path) -> None:
    o = _orders(sample_dir)
    skus = pd.read_csv(sample_dir / "raw/master/skus.csv")
    o = o[o["quantity"] > 0].drop_duplicates("order_line_id").merge(skus[["sku_id", "category"]])
    o["order_date"] = pd.to_datetime(o["order_date"])
    sweets = o[o["category"] == "sweets_dry_fruits"].groupby("order_date")["quantity"].sum()
    pre_diwali = sweets["2025-10-14":"2025-10-19"].mean()
    normal = sweets["2025-07-07":"2025-07-31"].mean()
    assert pre_diwali > 1.8 * normal
