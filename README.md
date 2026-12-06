# Project 1: Retail Sales and Demand Forecasting

All data are **synthetic demo data** (seed 42). Real AB InBev data is not used.

## Run
```
cd project_1_retail_forecasting
run_all.bat            (Windows)      or      ./run_all.sh
```
Steps (about 10 minutes, mostly model training): generate data, clean + EDA, train and compare models, inventory plan, export Power BI tables, build fallback dashboard, run tests. Open `outputs/dashboard_fallback.html` in a browser.

## Dataset (verified)
3,014,000 clean records (3,014,609 raw rows) = 50 stores x 55 products x 1,096 days (2023-01-01 to 2025-12-31), 5 categories, 5 regions. Grain: one record per store, product and day. Built-in relationships: weekday and monthly seasonality per category, holiday uplift, regional affinity, product popularity, promotions (16% of product-region-weeks, 10-30% off), price elasticity, and a stock simulation (order-up-to policy, lead time, supplier failures) so `units_sold = min(demand, available stock)`.
`transaction_id` identifies a daily store-product record, not a single till receipt.

## Cleaning (`outputs/data_quality_report.json`)
609 exact duplicates removed; 1,516 missing `inventory_available` forward-filled within series; 890 missing discounts re-derived from price; 148 data-entry errors (units x50) found by the rule `revenue != units x price` and restored; 54,312 IQR-flagged rows kept (genuine promo/holiday peaks); revenue, cost and profit recomputed. Stock-out rate in the data is 0.31%. The raw errors were injected by the generator on purpose so the cleaning is demonstrable.

## Forecasting
* One global model per approach, 16-day horizon. All history features look back **at least 16 days** (`lag_16/21/28/35/42`, rolling means over days t-16 and earlier), so a forecast issued at any origin never uses data it would not have. Calendar, holiday, planned promotion and price inputs are known in advance. Tested in `tests/test_project1.py::test_lag_features_never_use_last_15_days`.
* Chronological split: train to 2025-09-30, validation 2025-10-01..11-15, test 2025-11-16..12-31. No shuffling. Baselines are evaluated from rolling 16-day origins.
* Metrics are at store-product-day level. MAE = mean|a-p|; RMSLE = sqrt(mean((log1p a - log1p p)^2)).

| Model | Val MAE | Val RMSLE | Test MAE | Test RMSLE |
|---|---|---|---|---|
| Seasonal Naive (same weekday, latest week) | 3.997 | 0.678 | 3.796 | 0.688 |
| Moving Average (28 days) | 3.198 | 0.543 | 3.009 | 0.539 |
| Random Forest (80 trees, 600k-row sample, log1p target) | 2.603 | 0.460 | 2.519 | 0.467 |
| **LightGBM** (log1p target) | **2.578** | **0.453** | **2.473** | **0.459** |

Selected: LightGBM (best on validation RMSLE then MAE, and on test). Its edge over Random Forest is small (about 2% in MAE). Reasons to prefer it beyond the number: native categorical handling, faster training, early stopping, gain-based feature importance. Weaknesses seen in the data: all models under-predict the 24-31 December holiday ramp because the 16-day look-back cannot see it coming (visible in the dashboard). Feature importance: `roll_mean_28` carries 59% of gain, then `roll_mean_14` 16%, `dow` 6%.
The production 16-day forecast (2026-01-01..16, `outputs/forecast_16d_store_product.csv`) uses LightGBM refit on all history with 10% more rounds than the validated iteration count.

## Inventory planning (`src/inventory.py`, `outputs/inventory_plan.csv`)
Assumptions are in the module docstring: current stock = end-of-day stock on 2025-12-31, no open orders, 3-day lead time, 95% service level (z = 1.645), safety stock = z x sigma x sqrt(L) with sigma from test residuals, target stock = 16-day demand + safety stock, reorder = max(0, target - stock). Result: 2,750 store-products, 76 STOCKOUT_RISK (cover <= lead time), 1,643 AT_RISK (stock below 16-day demand; normal when replenishment is continuous), 1,030 HEALTHY, 1 EXCESS; 91,161 units suggested.

## Power BI
**No .pbix or .pbip was produced**: Power BI Desktop is Windows-only and was unavailable. `powerbi/` holds the star-schema CSVs, one Power Query script per table, `dax_measures.dax` (58 measures), a theme and exact build steps in `powerbi/README.md`. These were not opened in Power BI, so expect small fixes when you build. `outputs/dashboard_fallback.html` is a Plotly view of the same four pages with region, category and date filters, built from the same files. Screenshots: `outputs/screenshots/`.

## Tests
`python -m pytest -q tests` runs 11 tests (metrics, leakage, cleaning, inventory logic, data integrity, Power BI reconciliation, dashboard numbers). Result: 11 passed.
