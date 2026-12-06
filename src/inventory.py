"""Inventory planning from the 16-day forecast.

ASSUMPTIONS (all configurable below, documented in the README):
  * Current inventory = on-hand stock at end of the last observed day
    (inventory_available - units_sold on 2025-12-31).
  * No open purchase orders are known, so in-transit stock is assumed to be 0.
  * Replenishment lead time L = 3 days (the simulator's standard lead time).
  * Service level 95% -> z = 1.645.
  * Daily forecast error sigma comes from the test-window residuals of the selected model
    (per store-product). Safety stock = z * sigma * sqrt(L).
  * Reorder point = forecast demand during lead time + safety stock.
  * Target stock (order-up-to) = 16-day forecast demand + safety stock.
  * Suggested reorder quantity = max(0, target - current inventory), rounded up.
  * Status (checked in this order):
        STOCKOUT_RISK  : projected stock hits zero within the lead time
        AT_RISK        : projected stock hits zero within the 16-day horizon
        EXCESS         : days of cover > EXCESS_DAYS (45)
        HEALTHY        : otherwise
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg

LEAD_TIME_DAYS = 3
Z_SERVICE = 1.645
EXCESS_DAYS = 45


def plan_inventory(forecast: pd.DataFrame, current: pd.DataFrame, sigma: pd.DataFrame) -> pd.DataFrame:
    f = forecast.sort_values(["store_id", "product_id", "date"]).copy()
    f["cum"] = f.groupby(["store_id", "product_id"]).forecast_units.cumsum()
    g = f.groupby(["store_id", "product_id"])
    demand16 = g.forecast_units.sum().rename("forecast_demand_16d")
    lead = f[f.groupby(["store_id", "product_id"]).cumcount() < LEAD_TIME_DAYS] \
        .groupby(["store_id", "product_id"]).forecast_units.sum().rename("forecast_demand_lead_time")
    out = pd.concat([demand16, lead], axis=1).reset_index()
    out = out.merge(current, on=["store_id", "product_id"], how="left").merge(sigma, on=["store_id", "product_id"], how="left")
    out["sigma_daily"] = out["sigma_daily"].fillna(out["sigma_daily"].median())
    out["avg_daily_forecast"] = out.forecast_demand_16d / cfg.HORIZON
    out["safety_stock"] = np.ceil(Z_SERVICE * out.sigma_daily * np.sqrt(LEAD_TIME_DAYS))
    out["reorder_point"] = np.ceil(out.forecast_demand_lead_time + out.safety_stock)
    out["target_stock"] = np.ceil(out.forecast_demand_16d + out.safety_stock)
    out["suggested_reorder_qty"] = np.maximum(0, out.target_stock - out.current_inventory).astype(int)
    out["days_of_cover"] = np.where(out.avg_daily_forecast > 0, out.current_inventory / out.avg_daily_forecast, 999.0).round(1)
    out["excess_units"] = np.maximum(0, out.current_inventory - np.ceil(out.avg_daily_forecast * EXCESS_DAYS)).astype(int)

    # Day on which cumulative forecast first exceeds current stock (None if it never does)
    first = f.merge(out[["store_id", "product_id", "current_inventory"]], on=["store_id", "product_id"])
    first = first[first.cum >= first.current_inventory].groupby(["store_id", "product_id"]).date.min().rename("projected_stockout_date")
    out = out.merge(first.reset_index(), on=["store_id", "product_id"], how="left")

    status = np.select(
        [out.days_of_cover <= LEAD_TIME_DAYS, out.current_inventory < out.forecast_demand_16d, out.days_of_cover > EXCESS_DAYS],
        ["STOCKOUT_RISK", "AT_RISK", "EXCESS"], default="HEALTHY")
    out["status"] = status
    return out


def main() -> None:
    forecast = pd.read_csv(cfg.OUT / "forecast_16d_store_product.csv", parse_dates=["date"])
    sales = pd.read_parquet(cfg.CLEAN_PARQUET, columns=["date", "store_id", "product_id", "units_sold", "inventory_available"])
    last = sales[sales.date == sales.date.max()].copy()
    last["current_inventory"] = last.inventory_available - last.units_sold
    current = last[["store_id", "product_id", "current_inventory"]].astype({"store_id": str, "product_id": str})
    sigma = pd.read_csv(cfg.OUT / "residual_sigma.csv")
    plan = plan_inventory(forecast, current, sigma)
    meta = forecast[["store_id", "product_id", "region", "category"]].drop_duplicates()
    plan = meta.merge(plan, on=["store_id", "product_id"])
    plan.to_csv(cfg.OUT / "inventory_plan.csv", index=False)
    print(plan.status.value_counts().to_string())
    print("total suggested reorder units:", int(plan.suggested_reorder_qty.sum()))


if __name__ == "__main__":
    main()
