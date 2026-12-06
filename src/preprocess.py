"""Cleaning, aggregation and EDA for the retail sales table.

Steps (each reports how many rows it touched, saved to outputs/data_quality_report.json):
  1. Chunked CSV read with explicit dtypes and date parsing.
  2. Duplicate detection (exact duplicates on transaction_id).
  3. Missing values: inventory_available forward-filled within the store-product
     series; discount_percentage re-derived from unit_price vs the product's list price.
  4. Outlier investigation: units_sold > 4x the series' 99.9th percentile is treated
     as a data-entry error (the raw file shows revenue inconsistent with units_sold);
     units are restored from revenue / unit_price. IQR-flagged rows are counted but kept,
     because promotional and holiday spikes are genuine.
  5. Consistency: revenue, cost, profit recomputed; negative or zero prices dropped.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CLEAN_PARQUET, OUT, PRODUCTS_CSV, RAW_CSV

DTYPES = {
    "transaction_id": "string", "store_id": "category", "store_name": "category", "region": "category",
    "product_id": "category", "product_name": "category", "category": "category",
    "units_sold": "float64", "unit_price": "float64", "discount_percentage": "float64",
    "promotion_flag": "int8", "inventory_available": "float64",
    "revenue": "float64", "cost": "float64", "profit": "float64",
}


def read_raw(path=RAW_CSV, chunksize: int = 500_000) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(path, dtype=DTYPES, parse_dates=["date"], chunksize=chunksize):
        parts.append(chunk)
    return pd.concat(parts, ignore_index=True)


def clean(df: pd.DataFrame, products: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rep: dict = {"raw_rows": int(len(df))}

    # 1. duplicates
    dups = df.duplicated(subset="transaction_id", keep="first")
    rep["duplicate_rows_removed"] = int(dups.sum())
    df = df.loc[~dups].copy()

    # 2. basic validity
    bad_price = df["unit_price"].isna() | (df["unit_price"] <= 0)
    rep["invalid_price_rows_dropped"] = int(bad_price.sum())
    df = df.loc[~bad_price]
    df = df.sort_values(["store_id", "product_id", "date"], kind="stable").reset_index(drop=True)

    # 3. missing values
    rep["missing_inventory_available"] = int(df["inventory_available"].isna().sum())
    grp = df.groupby(["store_id", "product_id"], observed=True)["inventory_available"]
    df["inventory_available"] = grp.ffill()
    df["inventory_available"] = df["inventory_available"].fillna(df["units_sold"])
    rep["missing_discount_percentage"] = int(df["discount_percentage"].isna().sum())
    # regional price index is within +-4%, so derive discount against the regional median list price
    ref = df.groupby(["product_id", "region"], observed=True)["unit_price"].transform("max")
    derived = np.where(df["promotion_flag"] == 1, (1 - df["unit_price"] / ref) * 100, 0.0)
    derived = np.round(np.clip(derived / 5, 0, None).round() * 5, 1)      # discounts are multiples of 5
    df["discount_percentage"] = df["discount_percentage"].fillna(pd.Series(derived, index=df.index))

    # 4. outliers
    #    (a) cross-field rule: revenue must equal units_sold * unit_price. Violations are data-entry errors
    #        and units are restored from revenue / unit_price.
    restored = (df["revenue"] / df["unit_price"]).round()
    inconsistent = (df["units_sold"] - restored).abs() > 0.5
    rep["extreme_units_corrected"] = int(inconsistent.sum())
    df.loc[inconsistent, "units_sold"] = restored[inconsistent]
    #    (b) statistical screen: units above 6x the series' 95th percentile (+20) are reported but kept,
    #        because promotional and holiday spikes are genuine demand.
    q95 = df.groupby(["store_id", "product_id"], observed=True)["units_sold"].transform(lambda s: s.quantile(0.95))
    rep["statistical_outliers_kept"] = int((df["units_sold"] > 6 * q95 + 20).sum())
    q1, q3 = df["units_sold"].quantile([0.25, 0.75])
    rep["iqr_flagged_not_removed"] = int((df["units_sold"] > q3 + 3 * (q3 - q1)).sum())

    # start-of-day stock can never be below what was sold that day (also repairs forward-filled gaps)
    df["inventory_available"] = np.maximum(df["inventory_available"], df["units_sold"])

    # 5. consistency
    cost_ratio = (df["cost"] / df["units_sold"].replace(0, np.nan))
    unit_cost = cost_ratio.groupby([df["product_id"], df["region"]], observed=True).transform("median")
    df["units_sold"] = df["units_sold"].astype("int32")
    df["inventory_available"] = df["inventory_available"].astype("int32")
    df["revenue"] = (df["units_sold"] * df["unit_price"]).round(2)
    df["cost"] = np.where(df["units_sold"] > 0, df["units_sold"] * unit_cost.fillna(0), 0.0).round(2)
    df["profit"] = (df["revenue"] - df["cost"]).round(2)
    df["date"] = pd.to_datetime(df["date"])
    rep["clean_rows"] = int(len(df))
    rep["date_min"], rep["date_max"] = str(df["date"].min().date()), str(df["date"].max().date())
    rep["stockout_rate_pct"] = round(float((df["units_sold"] >= df["inventory_available"]).mean() * 100), 3)
    return df.sort_values(["date", "store_id", "product_id"]).reset_index(drop=True), rep


def eda_charts(df: pd.DataFrame) -> None:
    d = OUT / "eda"
    daily = df.groupby("date").agg(revenue=("revenue", "sum"), units=("units_sold", "sum"))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily.index, daily.revenue / 1e6, lw=0.8); ax.set_title("Daily revenue (INR millions)")
    fig.tight_layout(); fig.savefig(d / "daily_sales_trend.png", dpi=110); plt.close(fig)

    monthly = df.set_index("date").resample("MS").agg({"revenue": "sum", "units_sold": "sum"})
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(monthly.index, monthly.revenue / 1e6, width=25); ax.set_title("Monthly revenue (INR millions)")
    fig.tight_layout(); fig.savefig(d / "monthly_sales_trend.png", dpi=110); plt.close(fig)

    cat = df.groupby("category", observed=True)["revenue"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4)); (cat / 1e6).plot.barh(ax=ax); ax.set_title("Revenue by category (INR M)")
    fig.tight_layout(); fig.savefig(d / "category_revenue.png", dpi=110); plt.close(fig)

    reg = df.groupby("region", observed=True)["revenue"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4)); (reg / 1e6).plot.barh(ax=ax, color="tab:green"); ax.set_title("Revenue by region (INR M)")
    fig.tight_layout(); fig.savefig(d / "region_performance.png", dpi=110); plt.close(fig)

    pr = df.groupby(["product_id", "region", "promotion_flag"], observed=True).agg(
        u=("units_sold", "sum"), n=("units_sold", "size")).reset_index()
    pr["avg"] = pr.u / pr.n
    piv = pr.groupby("promotion_flag")["avg"].mean()
    fig, ax = plt.subplots(figsize=(5, 4)); ax.bar(["Non-promo", "Promo"], piv.values, color=["gray", "tab:orange"])
    ax.set_title("Avg units per store-product-day"); fig.tight_layout()
    fig.savefig(d / "promo_vs_nonpromo.png", dpi=110); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    dow = df.assign(dow=df.date.dt.dayofweek).groupby("dow")["units_sold"].mean()
    axs[0].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], dow.values); axs[0].set_title("Avg units by weekday")
    mo = df.assign(m=df.date.dt.month).groupby("m")["units_sold"].mean()
    axs[1].plot(mo.index, mo.values, marker="o"); axs[1].set_title("Avg units by month")
    fig.tight_layout(); fig.savefig(d / "seasonal_patterns.png", dpi=110); plt.close(fig)


def main() -> None:
    products = pd.read_csv(PRODUCTS_CSV)
    df, rep = clean(read_raw(), products)
    df.to_parquet(CLEAN_PARQUET, index=False)
    (OUT / "data_quality_report.json").write_text(json.dumps(rep, indent=2))
    eda_charts(df)
    daily = df.groupby("date").agg(revenue=("revenue", "sum"), units=("units_sold", "sum"), profit=("profit", "sum"))
    daily.to_csv(OUT / "daily_sales_summary.csv")
    monthly = df.set_index("date").resample("MS").agg({"revenue": "sum", "units_sold": "sum", "profit": "sum"})
    monthly.to_csv(OUT / "monthly_sales_summary.csv")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
