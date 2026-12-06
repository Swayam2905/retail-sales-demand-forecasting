import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as cfg
from features import HORIZON, _rolling_mean_shifted, _shift
from inventory import EXCESS_DAYS, plan_inventory
from models import mae, rmsle
from preprocess import clean

needs_data = pytest.mark.skipif(not cfg.CLEAN_PARQUET.exists(), reason="run the pipeline first")


# ---- metric formulas -------------------------------------------------------
def test_mae_known_value():
    assert mae([1, 2, 3], [2, 2, 5]) == pytest.approx((1 + 0 + 2) / 3)


def test_rmsle_known_value():
    a, p = np.array([0, 9]), np.array([0, 99])
    expected = np.sqrt(np.mean([(np.log(1) - np.log(1)) ** 2, (np.log(10) - np.log(100)) ** 2]))
    assert rmsle(a, p) == pytest.approx(expected)


def test_rmsle_clips_negative_predictions():
    assert rmsle([1], [-5]) == pytest.approx(rmsle([1], [0]))


# ---- leakage -------------------------------------------------------------------
def test_lag_features_never_use_last_15_days():
    rng = np.random.default_rng(0)
    u = rng.integers(0, 50, (200, 3)).astype("float32")
    t = 120
    base = _rolling_mean_shifted(u, 28, HORIZON)[t].copy()
    base_lag = _shift(u, 16)[t].copy()
    u2 = u.copy(); u2[t - HORIZON + 1: t + 1] += 1000          # tamper with days t-15 .. t
    assert np.allclose(_rolling_mean_shifted(u2, 28, HORIZON)[t], base)
    assert np.allclose(_shift(u2, 16)[t], base_lag)
    u3 = u.copy(); u3[t - HORIZON] += 1000                      # day t-16 must change the feature
    assert not np.allclose(_shift(u3, 16)[t], base_lag)


def test_split_is_chronological_and_disjoint():
    assert cfg.TRAIN_END < cfg.VAL_START <= cfg.VAL_END < cfg.TEST_START <= cfg.TEST_END <= cfg.END_DATE


# ---- cleaning ----------------------------------------------------------------------
def _mini():
    prods = pd.DataFrame({"product_id": ["P1"], "list_price": [100.0]})
    rows = []
    for d in pd.date_range("2024-01-01", periods=30):
        rows.append(dict(transaction_id=f"T{len(rows)}", date=d, store_id="S1", store_name="x", region="North",
                         product_id="P1", product_name="p", category="c", units_sold=10.0, unit_price=100.0,
                         discount_percentage=0.0, promotion_flag=0, inventory_available=50.0,
                         revenue=1000.0, cost=600.0, profit=400.0))
    return pd.DataFrame(rows), prods


def test_clean_removes_duplicates_and_fixes_outlier_and_missing():
    df, prods = _mini()
    df = pd.concat([df, df.iloc[[3]]], ignore_index=True)       # duplicate
    df.loc[5, "units_sold"] = 550.0                               # 50x entry error (revenue still 1000)
    df.loc[7, "inventory_available"] = np.nan
    for c in ["store_id", "product_id", "region"]:
        df[c] = df[c].astype("category")
    out, rep = clean(df, prods)
    assert rep["duplicate_rows_removed"] == 1 and len(out) == 30
    assert rep["extreme_units_corrected"] == 1 and out.units_sold.max() == 10
    assert out.inventory_available.isna().sum() == 0
    assert (out.revenue == out.units_sold * out.unit_price).all()


# ---- inventory logic ---------------------------------------------------------------
def test_inventory_status_and_reorder():
    dates = pd.date_range("2026-01-01", periods=16)
    fc = pd.concat([pd.DataFrame({"date": dates, "store_id": s, "product_id": "P1", "forecast_units": 10.0})
                    for s in ("A", "B", "C")])
    cur = pd.DataFrame({"store_id": ["A", "B", "C"], "product_id": "P1", "current_inventory": [20, 100, 1000]})
    sig = pd.DataFrame({"store_id": ["A", "B", "C"], "product_id": "P1", "sigma_daily": [2.0, 2.0, 2.0]})
    p = plan_inventory(fc, cur, sig).set_index("store_id")
    assert p.loc["A", "status"] == "STOCKOUT_RISK" and p.loc["A", "days_of_cover"] == 2.0
    assert p.loc["B", "status"] == "AT_RISK"
    assert p.loc["C", "status"] == "EXCESS" and p.loc["C", "excess_units"] == 1000 - 10 * EXCESS_DAYS
    assert p.loc["A", "suggested_reorder_qty"] == p.loc["A", "target_stock"] - 20
    assert p.loc["C", "suggested_reorder_qty"] == 0


# ---- pipeline output integrity ---------------------------------------------------------
@needs_data
def test_clean_data_integrity():
    df = pd.read_parquet(cfg.CLEAN_PARQUET)
    assert len(df) >= 3_000_000
    assert df.transaction_id.is_unique
    assert df.isna().sum().sum() == 0
    assert np.allclose(df.revenue, df.units_sold * df.unit_price, atol=0.02)
    assert np.allclose(df.profit, df.revenue - df.cost, atol=0.02)
    assert (df.units_sold <= df.inventory_available).all()
    assert df.date.min() == pd.Timestamp(cfg.START_DATE) and df.date.max() == pd.Timestamp(cfg.END_DATE)


@needs_data
def test_forecast_outputs():
    f = pd.read_csv(cfg.OUT / "forecast_16d_store_product.csv", parse_dates=["date"])
    assert f.date.nunique() == 16 and f.date.min() > pd.Timestamp(cfg.END_DATE)
    assert (f.forecast_units >= 0).all() and f.forecast_units.notna().all()
    m = pd.read_csv(cfg.OUT / "model_comparison.csv")
    assert set(m.model) == {"Seasonal Naive", "Moving Average (28d)", "Random Forest", "LightGBM"}


@needs_data
def test_powerbi_tables_reconcile_with_clean_data():
    df = pd.read_parquet(cfg.CLEAN_PARQUET, columns=["units_sold", "revenue", "profit"])
    fs = pd.read_csv(cfg.PBI_DATA / "fact_sales.csv")
    assert fs.units_sold.sum() == df.units_sold.sum()
    assert fs.revenue.sum() == pytest.approx(df.revenue.sum(), rel=1e-6)
    assert fs.profit.sum() == pytest.approx(df.profit.sum(), rel=1e-6)


@needs_data
def test_dashboard_embeds_pipeline_numbers():
    html = (cfg.OUT / "dashboard_fallback.html").read_text(encoding="utf-8")
    m = pd.read_csv(cfg.OUT / "model_comparison.csv")
    lg = m[(m.model == "LightGBM") & (m.split == "test")].iloc[0]
    assert f'"MAE":{lg.MAE}' in html and f'"RMSLE":{lg.RMSLE}' in html
