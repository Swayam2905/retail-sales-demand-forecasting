"""Train, compare and select forecasting models, then produce the 16-day forecast.

Outputs (outputs/ and models/):
  model_comparison.csv/json, feature_importance.csv, actual_vs_predicted_test.csv,
  forecast_16d_store_product.csv, residual_sigma.csv, models/lightgbm_demand.txt
"""
from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import config as cfg
from features import FEATURES, build_panel, split_masks
from models import (baseline_predictions, mae, predict_log_model, rmsle, train_lightgbm,
                    train_random_forest)


def evaluate(name: str, split: str, actual, pred) -> dict:
    return {"model": name, "split": split, "MAE": round(mae(actual, pred), 4), "RMSLE": round(rmsle(actual, pred), 4)}


def main() -> None:
    t0 = time.time()
    sales = pd.read_parquet(cfg.CLEAN_PARQUET, columns=[
        "date", "store_id", "product_id", "units_sold", "promotion_flag", "discount_percentage", "unit_price",
        "inventory_available"])
    panel = build_panel(sales)
    masks = split_masks(panel, cfg)
    print(f"panel {panel.shape} built in {time.time() - t0:.0f}s; "
          + ", ".join(f"{k}={int(v.sum()):,}" for k, v in masks.items()))

    tr, va, te = (panel[masks[k]] for k in ("train", "val", "test"))
    # Models are fit ONLY on rows dated <= TRAIN_END; validation is used for early stopping/selection.
    lgbm = train_lightgbm(tr, tr["units_sold"].to_numpy(), va, va["units_sold"].to_numpy())
    best_iter = lgbm.best_iteration
    print("LightGBM best iteration:", best_iter, f"({time.time() - t0:.0f}s)")
    rf = train_random_forest(tr, tr["units_sold"].to_numpy())
    print(f"Random forest trained ({time.time() - t0:.0f}s)")

    rows, preds_by_split = [], {}
    for split, frame, (s, e) in (("validation", va, (cfg.VAL_START, cfg.VAL_END)),
                                 ("test", te, (cfg.TEST_START, cfg.TEST_END))):
        base = baseline_predictions(panel[panel["date"] <= e], s, e)
        in_range = panel[(panel["date"] >= s) & (panel["date"] <= e)]
        assert len(base) == len(in_range) == len(frame)
        p = {"Seasonal Naive": base["seasonal_naive"].to_numpy(),
             "Moving Average (28d)": base["moving_average"].to_numpy(),
             "Random Forest": predict_log_model(rf, frame),
             "LightGBM": predict_log_model(lgbm, frame)}
        preds_by_split[split] = (frame, p)
        for name, pred in p.items():
            rows.append(evaluate(name, split, frame["units_sold"].to_numpy(), pred))

    comp = pd.DataFrame(rows)
    comp.to_csv(cfg.OUT / "model_comparison.csv", index=False)
    val = comp[comp.split == "validation"].sort_values(["RMSLE", "MAE"])
    best = val.iloc[0]["model"]
    print(comp.to_string(index=False))
    print("Best on validation (RMSLE then MAE):", best)

    # Feature importance (LightGBM gain)
    imp = pd.DataFrame({"feature": FEATURES, "gain": lgbm.feature_importance("gain")})
    imp["gain_pct"] = (100 * imp.gain / imp.gain.sum()).round(3)
    imp.sort_values("gain", ascending=False).to_csv(cfg.OUT / "feature_importance.csv", index=False)

    # Actual vs predicted on the test window (best ML model; baselines kept for the comparison page)
    frame, p = preds_by_split["test"]
    avp = frame[["date", "store_id", "product_id", "region", "category", "units_sold"]].copy()
    avp = avp.rename(columns={"units_sold": "actual"})
    for k, v in p.items():
        avp[k.split(" (")[0].lower().replace(" ", "_")] = np.round(v, 3)
    avp.to_parquet(cfg.OUT / "actual_vs_predicted_test_full.parquet", index=False)
    agg = avp.groupby(["date", "product_id", "region", "category"], observed=True).sum(numeric_only=True).reset_index()
    agg.to_csv(cfg.OUT / "actual_vs_predicted_test.csv", index=False)

    # Residual spread per series for inventory safety stock (from test, LightGBM)
    resid = (frame["units_sold"].to_numpy() - p["LightGBM"])
    sig = pd.DataFrame({"store_id": frame["store_id"].to_numpy(), "product_id": frame["product_id"].to_numpy(),
                        "resid": resid}).groupby(["store_id", "product_id"]).resid.std().rename("sigma_daily")
    sig.reset_index().to_csv(cfg.OUT / "residual_sigma.csv", index=False)

    # Per-category metrics for the chosen ML model on test
    cat_rows = []
    for c, g in avp.assign(pred=avp["lightgbm"]).groupby("category"):
        cat_rows.append({"category": c, "MAE": round(mae(g.actual, g.pred), 4), "RMSLE": round(rmsle(g.actual, g.pred), 4)})
    pd.DataFrame(cat_rows).to_csv(cfg.OUT / "lightgbm_metrics_by_category.csv", index=False)

    # Save the validated model, then refit on ALL history for the production forecast.
    lgbm.save_model(str(cfg.MODELS / "lightgbm_demand_validated.txt"), num_iteration=best_iter)
    full = panel[masks["train"] | masks["val"] | masks["test"]]
    final = train_lightgbm(full, full["units_sold"].to_numpy(), num_rounds=int(best_iter * 1.1))
    final.save_model(str(cfg.MODELS / "lightgbm_demand.txt"))
    fut = panel[masks["future"]].copy()
    fut["forecast_units"] = np.round(predict_log_model(final, fut), 2)
    fut[["date", "store_id", "product_id", "region", "category", "promotion_flag", "discount_percentage",
         "unit_price", "forecast_units"]].to_csv(cfg.OUT / "forecast_16d_store_product.csv", index=False)

    summary = {
        "selected_model_validation": best,
        "selection_rule": "lowest validation RMSLE, then MAE; business check: must beat baselines on both metrics",
        "lightgbm_best_iteration": int(best_iter),
        "rows": {k: int(v.sum()) for k, v in masks.items()},
        "forecast_window": [str(fut.date.min().date()), str(fut.date.max().date())],
        "train_seconds": round(time.time() - t0),
        "metrics": comp.to_dict(orient="records"),
    }
    (cfg.OUT / "model_comparison.json").write_text(json.dumps(summary, indent=2))
    print("done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
