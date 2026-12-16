"""Master data: cities, dark stores, regional warehouses, suppliers and SKUs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

LOCALITIES: dict[str, list[str]] = {
    "Mumbai": ["Andheri West", "Powai", "Bandra", "Thane", "Malad", "Chembur", "Vashi"],
    "Delhi": [
        "Saket",
        "Dwarka",
        "Rohini",
        "Lajpat Nagar",
        "Karol Bagh",
        "Noida Sec 18",
        "Janakpuri",
    ],
    "Bengaluru": ["Koramangala", "Indiranagar", "HSR Layout", "Whitefield", "Jayanagar", "Hebbal"],
    "Chennai": ["T Nagar", "Adyar", "Velachery", "Anna Nagar", "OMR"],
    "Kolkata": ["Salt Lake", "Ballygunge", "New Town", "Behala", "Park Street"],
    "Hyderabad": [
        "Gachibowli",
        "Banjara Hills",
        "Kondapur",
        "Kukatpally",
        "Secunderabad",
        "Madhapur",
    ],
}

# (name, pack description, storage, optional festival tag)
SKU_TEMPLATES: dict[str, list[tuple[str, str, str, str | None]]] = {
    "dairy": [
        ("Toned Milk", "500 ml", "chilled", None),
        ("Full Cream Milk", "1 L", "chilled", None),
        ("Cow Milk", "500 ml", "chilled", None),
        ("Fresh Curd", "400 g", "chilled", None),
        ("Paneer", "200 g", "chilled", None),
        ("Salted Butter", "100 g", "chilled", None),
        ("Masala Buttermilk", "200 ml", "chilled", None),
        ("Sweet Lassi", "200 ml", "chilled", None),
        ("Mishti Doi", "400 g", "chilled", "Durga Puja"),
        ("Cheese Slices", "200 g", "chilled", None),
        ("Greek Yogurt", "100 g", "chilled", None),
        ("Flavoured Milk", "180 ml", "chilled", None),
        ("Double Toned Milk", "1 L", "chilled", None),
        ("Fresh Cream", "250 ml", "chilled", None),
        ("Khoa", "250 g", "chilled", "Diwali"),
        ("Probiotic Curd", "400 g", "chilled", None),
        ("Buffalo Milk", "500 ml", "chilled", None),
    ],
    "fresh_produce": [
        ("Onion", "1 kg", "ambient", None),
        ("Tomato", "1 kg", "ambient", None),
        ("Potato", "1 kg", "ambient", None),
        ("Banana Robusta", "1 kg", "ambient", None),
        ("Green Chilli", "1 kg", "ambient", None),
        ("Ginger", "1 kg", "ambient", None),
        ("Shimla Apple", "1 kg", "ambient", None),
        ("Spinach", "1 kg", "chilled", None),
        ("Cauliflower", "1 kg", "ambient", None),
        ("Carrot", "1 kg", "ambient", None),
        ("Cucumber", "1 kg", "ambient", None),
        ("Lady Finger", "1 kg", "ambient", None),
        ("Brinjal", "1 kg", "ambient", None),
        ("Lemon", "1 kg", "ambient", None),
        ("Garlic", "1 kg", "ambient", None),
        ("Papaya", "1 kg", "ambient", None),
        ("Pomegranate", "1 kg", "ambient", None),
        ("Tender Coconut", "1 kg", "ambient", "Onam"),
        ("Coriander Leaves", "1 kg", "chilled", None),
        ("Yam (Chena)", "1 kg", "ambient", "Onam"),
        ("Bottle Gourd", "1 kg", "ambient", None),
    ],
    "bakery": [
        ("White Bread", "400 g", "ambient", None),
        ("Brown Bread", "400 g", "ambient", None),
        ("Ladi Pav", "6 pc", "ambient", None),
        ("Multigrain Bread", "450 g", "ambient", None),
        ("Burger Buns", "4 pc", "ambient", None),
        ("Plum Cake", "500 g", "ambient", "Christmas"),
        ("Butter Croissant", "2 pc", "ambient", None),
        ("Fruit Bun", "4 pc", "ambient", None),
        ("Garlic Bread", "250 g", "ambient", None),
        ("Milk Bread", "350 g", "ambient", None),
        ("Christmas Cookies", "250 g", "ambient", "Christmas"),
    ],
    "staples": [
        ("Chakki Atta", "1 kg", "ambient", None),
        ("Sona Masoori Rice", "1 kg", "ambient", None),
        ("Basmati Rice", "1 kg", "ambient", None),
        ("Toor Dal", "1 kg", "ambient", None),
        ("Moong Dal", "1 kg", "ambient", None),
        ("Chana Dal", "1 kg", "ambient", None),
        ("Urad Dal", "1 kg", "ambient", None),
        ("Masoor Dal", "1 kg", "ambient", None),
        ("Sugar", "1 kg", "ambient", None),
        ("Besan", "1 kg", "ambient", None),
        ("Poha", "1 kg", "ambient", None),
        ("Sooji Rava", "1 kg", "ambient", None),
        ("Jaggery", "1 kg", "ambient", "Makar Sankranti / Pongal"),
        ("Rajma", "1 kg", "ambient", None),
        ("Kabuli Chana", "1 kg", "ambient", None),
        ("Ponni Rice", "1 kg", "ambient", None),
        ("Maida", "1 kg", "ambient", None),
        ("Brown Rice", "1 kg", "ambient", None),
        ("Idli Rice", "1 kg", "ambient", None),
        ("Sabudana", "1 kg", "ambient", None),
        ("Vermicelli (Seviyan)", "1 kg", "ambient", "Eid al-Fitr"),
    ],
    "tea_coffee": [
        ("Assam CTC Tea", "250 g", "ambient", None),
        ("Darjeeling Leaf Tea", "100 g", "ambient", None),
        ("Green Tea Bags", "25 pc", "ambient", None),
        ("Masala Chai Blend", "250 g", "ambient", None),
        ("Filter Coffee Powder", "200 g", "ambient", None),
        ("Instant Coffee", "50 g", "ambient", None),
        ("Elaichi Tea", "250 g", "ambient", None),
        ("Premium Leaf Tea", "500 g", "ambient", None),
        ("Chicory Coffee Blend", "200 g", "ambient", None),
        ("Lemon Tea Premix", "10 pc", "ambient", None),
        ("Kashmiri Kahwa", "100 g", "ambient", None),
        ("Cold Brew Coffee", "200 ml", "ambient", None),
    ],
    "snacks": [
        ("Aloo Bhujia", "200 g", "ambient", None),
        ("Masala Potato Chips", "52 g", "ambient", None),
        ("Navratan Mixture", "200 g", "ambient", None),
        ("Methi Khakhra", "200 g", "ambient", None),
        ("Banana Chips", "200 g", "ambient", "Onam"),
        ("Mathri", "200 g", "ambient", None),
        ("Butter Cookies", "200 g", "ambient", None),
        ("Marie Biscuits", "250 g", "ambient", None),
        ("Cream Biscuits", "100 g", "ambient", None),
        ("Masala Instant Noodles", "70 g", "ambient", None),
        ("Salted Popcorn", "60 g", "ambient", None),
        ("Rice Chakli", "200 g", "ambient", "Diwali"),
        ("Masala Peanuts", "150 g", "ambient", None),
        ("Moong Dal Namkeen", "200 g", "ambient", None),
        ("Nachos", "150 g", "ambient", None),
        ("Murukku", "200 g", "ambient", "Diwali"),
        ("Sev", "200 g", "ambient", None),
        ("Rusk", "300 g", "ambient", None),
    ],
    "beverages": [
        ("Cola", "750 ml", "ambient", None),
        ("Lemon Soda", "600 ml", "ambient", None),
        ("Mango Drink", "1 L", "ambient", None),
        ("Packaged Coconut Water", "200 ml", "ambient", None),
        ("Mineral Water", "1 L", "ambient", None),
        ("Energy Drink", "250 ml", "ambient", None),
        ("Orange Juice", "1 L", "ambient", None),
        ("Jaljeera", "250 ml", "ambient", None),
        ("Nimbu Pani", "250 ml", "ambient", None),
        ("Rose Sharbat", "750 ml", "ambient", "Eid al-Fitr"),
        ("Cold Coffee Can", "180 ml", "ambient", None),
        ("Iced Tea", "500 ml", "ambient", None),
        ("Thandai Mix", "500 ml", "ambient", "Holi"),
        ("Aam Panna", "750 ml", "ambient", None),
        ("Soda Water", "750 ml", "ambient", None),
    ],
    "ice_cream": [
        ("Vanilla Tub", "700 ml", "frozen", None),
        ("Malai Kulfi Stick", "60 ml", "frozen", None),
        ("Chocolate Cone", "110 ml", "frozen", None),
        ("Mango Cup", "100 ml", "frozen", None),
        ("Butterscotch Family Pack", "1 L", "frozen", None),
        ("Choco Bar", "60 ml", "frozen", None),
        ("Kesar Pista Kulfi", "60 ml", "frozen", None),
    ],
    "personal_care": [
        ("Neem Soap", "4x100 g", "ambient", None),
        ("Anti-Dandruff Shampoo", "180 ml", "ambient", None),
        ("Herbal Toothpaste", "150 g", "ambient", None),
        ("Coconut Hair Oil", "250 ml", "ambient", None),
        ("Face Wash", "100 ml", "ambient", None),
        ("Prickly Heat Talc", "150 g", "ambient", None),
        ("Hand Wash Refill", "750 ml", "ambient", None),
        ("Sanitary Pads", "15 pc", "ambient", None),
        ("Deodorant", "150 ml", "ambient", None),
        ("Shaving Cream", "70 g", "ambient", None),
        ("Body Lotion", "400 ml", "ambient", None),
        ("Detergent Powder", "1 kg", "ambient", "Diwali"),
        ("Dishwash Bar", "3x200 g", "ambient", None),
        ("Mosquito Repellent", "45 ml", "ambient", None),
        ("Sunscreen SPF50", "50 ml", "ambient", None),
    ],
    "sweets_dry_fruits": [
        ("Kaju Katli", "250 g", "ambient", "Diwali"),
        ("Soan Papdi", "500 g", "ambient", "Diwali"),
        ("Rasgulla Tin", "1 kg", "ambient", "Durga Puja"),
        ("Gulab Jamun Tin", "1 kg", "ambient", None),
        ("Motichoor Laddoo", "500 g", "ambient", "Ganesh Chaturthi"),
        ("Cashews W320", "250 g", "ambient", None),
        ("California Almonds", "250 g", "ambient", None),
        ("Golden Raisins", "200 g", "ambient", None),
        ("Pistachios Salted", "200 g", "ambient", None),
        ("Dry Fruit Gift Box", "500 g", "ambient", "Diwali"),
        ("Medjool Dates", "500 g", "ambient", "Eid al-Fitr"),
        ("Besan Laddoo", "500 g", "ambient", None),
        ("Ukadiche Modak", "250 g", "chilled", "Ganesh Chaturthi"),
        ("Sandesh", "250 g", "chilled", "Durga Puja"),
        ("Palada Payasam Mix", "200 g", "ambient", "Onam"),
        ("Assorted Mithai", "500 g", "ambient", None),
        ("Mathura Peda", "250 g", "ambient", "Raksha Bandhan"),
        ("Walnut Kernels", "200 g", "ambient", None),
        ("Til Laddoo", "250 g", "ambient", "Makar Sankranti / Pongal"),
        ("Gujiya", "250 g", "ambient", "Holi"),
        ("Sheer Khurma Kit", "300 g", "ambient", "Eid al-Fitr"),
        ("Dried Figs", "200 g", "ambient", None),
    ],
}

SUPPLIER_NAMES: list[str] = [
    "Annapurna Staples Pvt Ltd",
    "Himalayan Tea Traders",
    "Coastal Fresh Farms",
    "Kaveri Dairy Cooperative",
    "Bharat Snacks & Foods",
    "Sahyadri Beverages",
    "Frosty Creamery",
    "Sunrise Personal Care",
    "Golden Crust Bakers",
]

# Primary supplier (index into the supplier table) per category.
CATEGORY_SUPPLIER: dict[str, int] = {
    "staples": 0,
    "tea_coffee": 1,
    "fresh_produce": 2,
    "snacks": 4,
    "beverages": 5,
    "ice_cream": 6,
    "personal_care": 7,
    "bakery": 8,
    "dairy": 3,
    "sweets_dry_fruits": 9,
}
PERISHABLE_FAST = {"dairy", "fresh_produce", "bakery"}


@dataclass
class Entities:
    """Container for all master-data tables (plus latent attributes used by the simulator)."""

    cities: pd.DataFrame
    stores: pd.DataFrame
    warehouses: pd.DataFrame
    suppliers: pd.DataFrame
    skus: pd.DataFrame  # includes latent columns prefixed with "_"


def _allocate_counts(shares: dict[str, float], n: int) -> dict[str, int]:
    """Split n SKUs over categories proportional to shares (largest-remainder rounding, min 1)."""
    total = sum(shares.values())
    raw = {k: n * v / total for k, v in shares.items()}
    counts = {k: max(1, int(np.floor(v))) for k, v in raw.items()}
    remainder = sorted(raw, key=lambda k: raw[k] - np.floor(raw[k]), reverse=True)
    i = 0
    while sum(counts.values()) < n:
        counts[remainder[i % len(remainder)]] += 1
        i += 1
    while sum(counts.values()) > n:
        k = max(counts, key=counts.get)
        counts[k] -= 1
    return counts


def build_entities(
    cfg: dict[str, Any], profile: dict[str, Any], rng: np.random.Generator
) -> Entities:
    """Create master-data tables for the given profile."""
    cities_cfg = cfg["cities"]
    city_names = list(profile["stores_per_city"].keys())

    cities = pd.DataFrame(
        [
            {
                "city": c,
                "region": cities_cfg[c]["region"],
                "warehouse_id": cities_cfg[c]["warehouse"],
                "lat": cities_cfg[c]["lat"],
                "lon": cities_cfg[c]["lon"],
            }
            for c in city_names
        ]
    )

    # Stores ---------------------------------------------------------------
    store_rows = []
    for c in city_names:
        n = profile["stores_per_city"][c]
        locs = LOCALITIES[c]
        for i in range(n):
            size = float(np.clip(rng.lognormal(0.0, 0.25), 0.6, 1.6))
            store_rows.append(
                {
                    "store_id": f"DS-{c[:3].upper()}-{i + 1:02d}",
                    "store_name": f"{c} {locs[i % len(locs)]} Dark Store",
                    "city": c,
                    "region": cities_cfg[c]["region"],
                    "warehouse_id": cities_cfg[c]["warehouse"],
                    "lat": round(cities_cfg[c]["lat"] + rng.normal(0, 0.05), 5),
                    "lon": round(cities_cfg[c]["lon"] + rng.normal(0, 0.05), 5),
                    "open_date": "2023-06-01",
                    "_size_factor": round(size * cities_cfg[c]["demand_scale"], 4),
                }
            )
    stores = pd.DataFrame(store_rows)

    used_wh = sorted(stores["warehouse_id"].unique())
    warehouses = pd.DataFrame(
        [
            {
                "warehouse_id": w,
                "warehouse_name": cfg["warehouses"][w]["name"],
                "city": cfg["warehouses"][w]["city"],
                "capacity_units": cfg["warehouses"][w]["capacity_units"],
            }
            for w in used_wh
        ]
    )

    # Suppliers --------------------------------------------------------------
    scfg = cfg["suppliers"]
    sup_rows = []
    names = SUPPLIER_NAMES + [scfg["unreliable"]["name"]]
    for i, name in enumerate(names[: scfg["n"]]):
        unreliable = name == scfg["unreliable"]["name"]
        sup_rows.append(
            {
                "supplier_id": f"SUP-{i + 1:02d}",
                "supplier_name": name,
                "base_lead_time_days": int(
                    rng.integers(scfg["lead_time_days"][0], scfg["lead_time_days"][1] + 1)
                ),
                "_on_time_prob": scfg["unreliable"]["on_time_prob"]
                if unreliable
                else round(float(rng.uniform(*scfg["on_time_prob"])), 3),
                "_mean_delay_days": scfg["unreliable"]["mean_delay_days"]
                if unreliable
                else round(float(rng.uniform(1.2, 2.2)), 2),
            }
        )
    suppliers = pd.DataFrame(sup_rows)

    # SKUs -------------------------------------------------------------------
    cats = cfg["categories"]
    counts = _allocate_counts({k: v["share"] for k, v in cats.items()}, profile["n_skus"])
    sku_rows = []
    sku_idx = 1
    for cat, n in counts.items():
        ccfg = cats[cat]
        templates = SKU_TEMPLATES[cat]
        # Prefer festival-tagged SKUs first in small profiles so the demo signal survives.
        order = sorted(range(len(templates)), key=lambda j: (templates[j][3] is None, j))
        chosen = [templates[order[j % len(order)]] for j in range(n)]
        for j, (name, pack, storage, tag) in enumerate(chosen):
            cycle = j // len(templates)
            variant = "" if cycle == 0 else f" Value Pack {cycle}"
            sl = ccfg["shelf_life"]
            shelf_life = int(rng.integers(sl[0], sl[1] + 1)) if sl else None
            price = float(np.round(rng.uniform(*ccfg["price"]) / 5) * 5)
            uom = ccfg["uom"] if ("kg" in pack and ccfg["uom"] == "kg") else "unit"
            sup_idx = CATEGORY_SUPPLIER[cat]
            if cat == "dairy" and (tag is not None or rng.random() < 0.2):
                sup_idx = (
                    9  # festival dairy (khoa, mishti doi) + some others via the unreliable supplier
                )
            base = float(rng.uniform(*ccfg["base_daily"]))
            if tag is not None:  # festival-specific SKUs sell little outside their festival
                base *= 0.45
            sku_rows.append(
                {
                    "sku_id": f"SKU-{sku_idx:04d}",
                    "sku_name": f"{name} {pack}{variant}",
                    "category": cat,
                    "uom": uom,
                    "pack_size": pack,
                    "storage_type": storage,
                    "shelf_life_days": shelf_life,
                    "is_perishable": shelf_life is not None,
                    "unit_price_inr": price,
                    "unit_cost_inr": round(price * float(rng.uniform(0.62, 0.8)), 2),
                    "case_pack": 5 if uom == "kg" else int(rng.choice([6, 12, 24])),
                    "supplier_id": f"SUP-{min(sup_idx, scfg['n'] - 1) + 1:02d}",
                    "festival_tag": tag,
                    "_base_daily": round(base, 3),
                }
            )
            sku_idx += 1
    skus = pd.DataFrame(sku_rows)

    # Rough storage capacity: ~2.2x the typical stock a store holds (used by the optimiser).
    avg_base = skus["_base_daily"].sum()
    stores["capacity_units"] = (stores["_size_factor"] * avg_base * 9).round(-1).astype(int)
    stores["chiller_capacity_units"] = (
        (
            stores["_size_factor"]
            * skus.loc[skus["storage_type"] != "ambient", "_base_daily"].sum()
            * 5
        )
        .round(-1)
        .astype(int)
    )

    return Entities(
        cities=cities, stores=stores, warehouses=warehouses, suppliers=suppliers, skus=skus
    )
