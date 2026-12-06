"""Export the star-schema tables that the Power BI model imports (CSV, UTF-8)."""
import numpy as np
import pandas as pd

import config as cfg


def main() -> None:
    d = cfg.PBI_DATA
    s = pd.read_parquet(cfg.CLEAN_PARQUET)
    s["gross_revenue"] = s.revenue / (1 - s.discount_percentage.clip(upper=90) / 100)
    s["discount_value"] = s.gross_revenue - s.revenue
    fact = (s.groupby(["date", "region", "product_id", "promotion_flag"], observed=True)
            .agg(units_sold=("units_sold", "sum"), revenue=("revenue", "sum"), cost=("cost", "sum"),
                 profit=("profit", "sum"), gross_revenue=("gross_revenue", "sum"),
                 discount_value=("discount_value", "sum"), store_days=("units_sold", "size"),
                 stockout_store_days=("units_sold", lambda x: 0))
            .reset_index())
    so = (s.assign(so=(s.units_sold >= s.inventory_available).astype(int))
          .groupby(["date", "region", "product_id", "promotion_flag"], observed=True).so.sum().reset_index())
    fact = fact.drop(columns="stockout_store_days").merge(so.rename(columns={"so": "stockout_store_days"}),
                                                           on=["date", "region", "product_id", "promotion_flag"])
    fact.to_csv(d / "fact_sales.csv", index=False)

    prod = pd.read_csv(cfg.PRODUCTS_CSV)[["product_id", "product_name", "category", "list_price"]]
    prod.to_csv(d / "dim_product.csv", index=False)
    pd.DataFrame({"region": sorted(s.region.astype(str).unique())}).to_csv(d / "dim_region.csv", index=False)

    avp = pd.read_csv(cfg.OUT / "actual_vs_predicted_test.csv")
    avp.to_csv(d / "fact_forecast_test.csv", index=False)

    f = pd.read_csv(cfg.OUT / "forecast_16d_store_product.csv")
    f.groupby(["date", "product_id", "region"], as_index=False).agg(
        forecast_units=("forecast_units", "sum"), promotion_flag=("promotion_flag", "max")
    ).round(2).to_csv(d / "fact_forecast_future.csv", index=False)

    inv = pd.read_csv(cfg.OUT / "inventory_plan.csv")
    inv.to_csv(d / "fact_inventory.csv", index=False)
    pd.read_csv(cfg.OUT / "model_comparison.csv").to_csv(d / "fact_model_metrics.csv", index=False)
    pd.read_csv(cfg.OUT / "feature_importance.csv").to_csv(d / "fact_feature_importance.csv", index=False)
    for p in sorted(d.glob("*.csv")):
        print(p.name, sum(1 for _ in open(p)) - 1, "rows")


if __name__ == "__main__":
    main()
