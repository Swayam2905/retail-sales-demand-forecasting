"""Synthetic retail sales generator (SYNTHETIC / DEMO DATA, seed-reproducible).

Grain: one record per store x product x day (50 stores x 55 products x 1,096 days
= 3,014,000 records). Demand is built from interpretable drivers so that the
patterns the forecasting models learn are real and testable:

  demand = base_rate(product) * store_size * region_category_affinity
           * weekly(category, dow) * monthly(category, month) * holiday
           * trend * promo_display_uplift * (price/list_price) ** -elasticity
           * gamma noise, then Poisson sampling

Stock is simulated day by day with an order-up-to replenishment policy, lead
time and occasional supplier failures, so units_sold = min(demand, available
stock). Observed sales are therefore censored by stock, like real POS data.

The data are written in 90-day chunks so the full table never sits in memory.
A small, documented fraction of raw rows is corrupted (duplicates, missing
values, entry errors) to give preprocess.py something real to fix.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (END_DATE, FUTURE_PLAN_CSV, HORIZON, N_PRODUCTS, N_STORES, PRODUCTS_CSV,
                    RAW_CSV, SEED, START_DATE, STORES_CSV)

CATEGORIES = ["Core Lager", "Premium Lager", "Craft Beer", "Non-Alcoholic", "Hard Seltzer"]
REGIONS = ["North", "South", "East", "West", "Central"]
CHUNK_DAYS = 90

# (price low, price high, cost ratio, elasticity, base units/day/store, summer amplitude, weekend lift)
CAT_PARAMS = {
    "Core Lager":    (90, 140, 0.62, 1.3, 9.0, 0.18, 0.30),
    "Premium Lager": (150, 230, 0.58, 1.6, 5.5, 0.15, 0.35),
    "Craft Beer":    (220, 380, 0.55, 1.9, 2.6, 0.10, 0.40),
    "Non-Alcoholic": (70, 120, 0.66, 1.2, 4.0, 0.22, 0.15),
    "Hard Seltzer":  (110, 180, 0.60, 1.8, 3.2, 0.28, 0.38),
}

# Demo holiday calendar (India style; labelled synthetic)
FIXED_HOLIDAYS = [(1, 1), (1, 26), (8, 15), (10, 2), (12, 24), (12, 25), (12, 31)]
MOVABLE_HOLIDAYS = ["2023-03-08", "2024-03-25", "2025-03-14",   # Holi
                    "2023-11-12", "2024-11-01", "2025-10-20",   # Diwali
                    "2026-03-04", "2026-11-08"]


def holiday_dates(start: str, end: str) -> pd.DatetimeIndex:
    days = pd.date_range(start, end)
    fixed = [d for d in days if (d.month, d.day) in FIXED_HOLIDAYS]
    mov = [pd.Timestamp(d) for d in MOVABLE_HOLIDAYS if start <= d <= end]
    return pd.DatetimeIndex(sorted(set(fixed) | set(mov)))


def build_dimensions(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    region_mult = {"North": 1.00, "South": 1.12, "East": 0.90, "West": 1.20, "Central": 0.95}
    stores = pd.DataFrame({
        "store_id": [f"S{i:03d}" for i in range(1, N_STORES + 1)],
        "region": [REGIONS[i % len(REGIONS)] for i in range(N_STORES)],
    })
    stores["store_name"] = [f"{r} Retail Outlet {i // 5 + 1}" for i, r in zip(range(N_STORES), stores.region)]
    stores["store_size"] = np.round(rng.lognormal(0, 0.35, N_STORES) * stores.region.map(region_mult), 3)

    per_cat = N_PRODUCTS // len(CATEGORIES)
    rows = []
    for ci, cat in enumerate(CATEGORIES):
        lo, hi, cost_ratio, elast, base, _, _ = CAT_PARAMS[cat]
        for k in range(per_cat):
            rows.append({
                "product_id": f"P{ci * per_cat + k + 1:03d}",
                "product_name": f"{cat} {['Classic', 'Gold', 'Reserve', 'Light', 'Zero', 'Citrus', 'Dark',
                                           'Wheat', 'Amber', 'Smooth', 'Crisp'][k % 11]} {330 + 170 * (k % 2)}ml",
                "category": cat,
                "list_price": round(float(rng.uniform(lo, hi)), 2),
                "cost_ratio": round(float(cost_ratio * rng.uniform(0.95, 1.05)), 3),
                "elasticity": round(float(elast * rng.uniform(0.9, 1.1)), 3),
                "base_rate": round(float(base * rng.lognormal(0, 0.45)), 3),
            })
    return stores, pd.DataFrame(rows)


def promo_plan(rng: np.random.Generator, dates: pd.DatetimeIndex, n_prod: int) -> tuple[np.ndarray, np.ndarray]:
    """Weekly promo flag and discount per (day, product, region): shape (D, P, R)."""
    weeks = (dates - dates[0]).days // 7
    n_weeks = weeks.max() + 1
    promo_w = rng.random((n_weeks, n_prod, len(REGIONS))) < 0.16
    disc_w = rng.choice([0.10, 0.15, 0.20, 0.25, 0.30], size=(n_weeks, n_prod, len(REGIONS)))
    return promo_w[weeks], np.where(promo_w[weeks], disc_w[weeks], 0.0)


def main() -> None:
    rng = np.random.default_rng(SEED)
    stores, products = build_dimensions(rng)
    stores.to_csv(STORES_CSV, index=False)
    products.to_csv(PRODUCTS_CSV, index=False)

    all_dates = pd.date_range(START_DATE, pd.Timestamp(END_DATE) + pd.Timedelta(days=HORIZON))
    n_hist = len(pd.date_range(START_DATE, END_DATE))
    D, S, P = len(all_dates), N_STORES, N_PRODUCTS
    promo_flag, disc = promo_plan(rng, all_dates, P)           # (D, P, R)

    region_idx = stores.region.map({r: i for i, r in enumerate(REGIONS)}).to_numpy()
    cat_idx = products.category.map({c: i for i, c in enumerate(CATEGORIES)}).to_numpy()
    affinity = rng.uniform(0.8, 1.25, (len(REGIONS), len(CATEGORIES)))
    price_idx_region = np.array([1.00, 1.02, 0.98, 1.04, 1.01])

    # series index s = store * P + product
    st_of = np.repeat(np.arange(S), P)
    pr_of = np.tile(np.arange(P), S)
    rg_of = region_idx[st_of]
    ct_of = cat_idx[pr_of]
    base = (products.base_rate.to_numpy()[pr_of] * stores.store_size.to_numpy()[st_of]
            * affinity[rg_of, ct_of])
    elast = products.elasticity.to_numpy()[pr_of]
    list_price = products.list_price.to_numpy()[pr_of] * price_idx_region[rg_of]
    unit_cost = products.list_price.to_numpy()[pr_of] * products.cost_ratio.to_numpy()[pr_of]
    amp = np.array([CAT_PARAMS[c][5] for c in CATEGORIES])[ct_of]
    wk = np.array([CAT_PARAMS[c][6] for c in CATEGORIES])
    dow_shape = np.array([-0.12, -0.10, -0.06, 0.0, 0.35, 0.55, 0.25])   # Mon..Sun base shape

    hol = holiday_dates(all_dates[0].strftime("%Y-%m-%d"), all_dates[-1].strftime("%Y-%m-%d"))
    is_hol = all_dates.isin(hol)
    pre_hol = all_dates.isin(hol - pd.Timedelta(days=1))
    hol_mult = np.where(is_hol, 1.35, np.where(pre_hol, 1.18, 1.0))
    t_years = np.arange(D) / 365.25
    trend = 1 + 0.07 * t_years

    # Future plan file (known-in-advance inputs for the 16-day forecast)
    fut = slice(n_hist, D)
    fp = []
    for d in range(n_hist, D):
        for p in range(P):
            for r in range(len(REGIONS)):
                lp = products.list_price.iloc[p] * price_idx_region[r]
                fp.append((all_dates[d].date(), products.product_id.iloc[p], REGIONS[r],
                           int(promo_flag[d, p, r]), round(100 * disc[d, p, r], 1), round(lp * (1 - disc[d, p, r]), 2)))
    pd.DataFrame(fp, columns=["date", "product_id", "region", "promotion_flag", "discount_percentage",
                              "unit_price"]).to_csv(FUTURE_PLAN_CSV, index=False)

    # Inventory simulation state
    ema = base.copy()
    stock = np.ceil(base * 14)
    pipeline = np.zeros((D + 10, S * P))
    tid = 0
    first = True
    noise_rng = np.random.default_rng(SEED + 1)
    dirt_rng = np.random.default_rng(SEED + 2)
    store_name = stores.store_name.to_numpy()[st_of]
    store_id = stores.store_id.to_numpy()[st_of]
    region_name = np.array(REGIONS)[rg_of]
    prod_id = products.product_id.to_numpy()[pr_of]
    prod_name = products.product_name.to_numpy()[pr_of]
    cat_name = np.array(CATEGORIES)[ct_of]

    for c0 in range(0, n_hist, CHUNK_DAYS):
        c1 = min(c0 + CHUNK_DAYS, n_hist)
        nd = c1 - c0
        dts = all_dates[c0:c1]
        dow = dts.dayofweek.to_numpy()
        month = dts.month.to_numpy()
        # (nd, S*P) static x dynamic factors
        weekly = 1 + (dow_shape[dow][:, None] * (np.array([CAT_PARAMS[c][6] for c in CATEGORIES])[ct_of] / 0.35)[None, :])
        monthly = 1 + amp[None, :] * np.sin(2 * np.pi * (month[:, None] - 3) / 12)
        pf = promo_flag[c0:c1][:, pr_of, rg_of]
        ds = disc[c0:c1][:, pr_of, rg_of]
        price = list_price[None, :] * (1 - ds)
        price_effect = (1 - ds) ** (-elast[None, :])
        lam = (base[None, :] * weekly * monthly * hol_mult[c0:c1, None] * trend[c0:c1, None]
               * np.where(pf, 1.15, 1.0) * price_effect)
        lam *= noise_rng.gamma(20, 1 / 20, lam.shape)
        demand = noise_rng.poisson(lam)

        sold = np.zeros_like(demand)
        inv_avail = np.zeros_like(demand)
        for i in range(nd):
            d = c0 + i
            stock = stock + pipeline[d]
            inv_avail[i] = stock
            sold[i] = np.minimum(demand[i], stock)
            stock = stock - sold[i]
            ema = 0.92 * ema + 0.08 * np.maximum(sold[i], 0.3 * ema)
            in_pipe = pipeline[d + 1:d + 8].sum(axis=0)
            need = (stock + in_pipe) <= ema * 7
            qty = np.where(need, np.ceil(ema * 21 - stock - in_pipe), 0)
            qty[noise_rng.random(S * P) < 0.04] = 0                      # supplier failure
            lead = 3 + (noise_rng.random(S * P) < 0.10) * 3                # occasional delay
            np.add.at(pipeline, (d + lead, np.arange(S * P)), qty)

        n = nd * S * P
        df = pd.DataFrame({
            "transaction_id": np.char.add("T", np.char.zfill(np.arange(tid + 1, tid + n + 1).astype(str), 9)),
            "date": np.repeat(dts.strftime("%Y-%m-%d").to_numpy(), S * P),
            "store_id": np.tile(store_id, nd), "store_name": np.tile(store_name, nd),
            "region": np.tile(region_name, nd), "product_id": np.tile(prod_id, nd),
            "product_name": np.tile(prod_name, nd), "category": np.tile(cat_name, nd),
            "units_sold": sold.ravel().astype(int),
            "unit_price": np.round(price.ravel(), 2),
            "discount_percentage": np.round(100 * ds.ravel(), 1),
            "promotion_flag": pf.ravel().astype(int),
            "inventory_available": inv_avail.ravel().astype(int),
        })
        df["revenue"] = np.round(df.units_sold * df.unit_price, 2)
        df["cost"] = np.round(df.units_sold * np.tile(unit_cost, nd), 2)
        df["profit"] = np.round(df.revenue - df.cost, 2)
        tid += n

        # ---- controlled corruption of the RAW file only (documented) ----
        m = len(df)
        miss = dirt_rng.random(m) < 0.0005
        df["inventory_available"] = df["inventory_available"].astype("float").where(~miss)
        miss2 = dirt_rng.random(m) < 0.0003
        df["discount_percentage"] = df["discount_percentage"].where(~miss2)
        bad = dirt_rng.random(m) < 0.00005                       # data-entry errors, x50 units
        df.loc[bad, "units_sold"] = df.loc[bad, "units_sold"] * 50 + 50
        dup = df.sample(frac=0.0002, random_state=int(dirt_rng.integers(1e9)))
        df = pd.concat([df, dup], ignore_index=True).sample(frac=1, random_state=SEED + c0)
        df = df.sort_values(["date", "transaction_id"], kind="stable")

        df.to_csv(RAW_CSV, mode="w" if first else "a", header=first, index=False)
        first = False
        print(f"chunk {c0}-{c1}: wrote {len(df):,} rows")
    print("total clean rows generated:", tid)


if __name__ == "__main__":
    main()
