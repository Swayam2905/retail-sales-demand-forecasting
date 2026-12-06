"""Leakage-safe feature engineering for a 16-day forecast horizon.

Design rule: every history-derived feature for target day t uses only observations
from day t-16 or earlier (MIN_LAG = HORIZON). A forecast issued at origin T for any
day T+1..T+16 therefore only touches data available at T, so ONE global model serves
the whole horizon without recursive prediction. Future-known inputs (calendar,
holidays, planned promotions and prices) are allowed because they are decided in advance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import FUTURE_PLAN_CSV, HORIZON, PRODUCTS_CSV, STORES_CSV
from generate_data import CATEGORIES, REGIONS, holiday_dates

LAGS = [16, 21, 28, 35, 42]
ROLL_WINDOWS = [7, 14, 28]
FEATURES = (
    [f"lag_{l}" for l in LAGS]
    + [f"roll_mean_{w}" for w in ROLL_WINDOWS] + ["roll_std_28", "roll_promo_share_28"]
    + ["dow", "month", "day_of_month", "week_of_year", "is_weekend", "is_holiday",
       "days_to_holiday", "days_since_holiday", "promotion_flag", "discount_percentage",
       "unit_price", "price_ratio", "store_idx", "product_idx", "category_idx", "region_idx", "list_price"]
)


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype="float32")
    out[k:] = a[:-k]
    return out


def _rolling_mean_shifted(a: np.ndarray, window: int, shift: int) -> np.ndarray:
    """Mean of a[t-shift-window+1 .. t-shift] (needs full window)."""
    c = np.vstack([np.zeros((1, a.shape[1])), np.nancumsum(a, axis=0)])
    n = a.shape[0]
    out = np.full(a.shape, np.nan, dtype="float32")
    for t in range(shift + window - 1, n):
        hi = t - shift + 1
        out[t] = (c[hi] - c[hi - window]) / window
    return out


def build_panel(sales: pd.DataFrame) -> pd.DataFrame:
    """Return long table (store, product, date) incl. the 16 future days (units NaN)."""
    stores = pd.read_csv(STORES_CSV)
    products = pd.read_csv(PRODUCTS_CSV)
    plan = pd.read_csv(FUTURE_PLAN_CSV, parse_dates=["date"])

    hist_dates = pd.date_range(sales["date"].min(), sales["date"].max())
    fut_dates = pd.date_range(hist_dates[-1] + pd.Timedelta(days=1), periods=HORIZON)
    dates = hist_dates.append(fut_dates)
    S, P, D = len(stores), len(products), len(dates)

    s_idx = {s: i for i, s in enumerate(stores.store_id)}
    p_idx = {p: i for i, p in enumerate(products.product_id)}
    si = sales["store_id"].astype(str).map(s_idx).to_numpy()
    pi = sales["product_id"].astype(str).map(p_idx).to_numpy()
    di = (sales["date"] - hist_dates[0]).dt.days.to_numpy()

    def cube(values, fill=np.nan):
        a = np.full((D, S, P), fill, dtype="float32")
        a[di, si, pi] = values
        return a

    units = cube(sales["units_sold"].to_numpy())
    promo = cube(sales["promotion_flag"].to_numpy())
    disc = cube(sales["discount_percentage"].to_numpy())
    price = cube(sales["unit_price"].to_numpy())

    # fill the future inputs from the planned calendar (region-level -> every store in region)
    region_of_store = stores.set_index("store_id")["region"]
    plan["pi"] = plan.product_id.map(p_idx)
    plan["di"] = (plan["date"] - hist_dates[0]).dt.days
    for reg, grp in plan.groupby("region"):
        sidx = [s_idx[s] for s in region_of_store.index[region_of_store == reg]]
        for col, arr in (("promotion_flag", promo), ("discount_percentage", disc), ("unit_price", price)):
            for di_, pi_, v in zip(grp.di.to_numpy(), grp.pi.to_numpy(), grp[col].to_numpy()):
                arr[di_, sidx, pi_] = v

    flat = lambda a: a.reshape(D, S * P)
    u, pr = flat(units), flat(promo)
    feats: dict[str, np.ndarray] = {}
    for l in LAGS:
        feats[f"lag_{l}"] = _shift(u, l)
    for w in ROLL_WINDOWS:
        feats[f"roll_mean_{w}"] = _rolling_mean_shifted(u, w, HORIZON)
    m1 = _rolling_mean_shifted(u, 28, HORIZON)
    m2 = _rolling_mean_shifted(u ** 2, 28, HORIZON)
    feats["roll_std_28"] = np.sqrt(np.maximum(m2 - m1 ** 2, 0)).astype("float32")
    feats["roll_promo_share_28"] = _rolling_mean_shifted(np.nan_to_num(pr), 28, HORIZON)

    hol = holiday_dates(str(dates[0].date()), str(dates[-1].date() + pd.Timedelta(days=60)))
    cal = pd.DataFrame({"date": dates})
    cal["dow"] = dates.dayofweek
    cal["month"] = dates.month
    cal["day_of_month"] = dates.day
    cal["week_of_year"] = dates.isocalendar().week.to_numpy().astype(int)
    cal["is_weekend"] = (cal.dow >= 5).astype(int)
    cal["is_holiday"] = dates.isin(hol).astype(int)
    hol_arr = hol.to_numpy()
    nxt = [(hol_arr[hol_arr >= d].min() - d.to_datetime64()).astype("timedelta64[D]").astype(int) for d in dates]
    prv = [(d.to_datetime64() - hol_arr[hol_arr <= d].max()).astype("timedelta64[D]").astype(int)
           if (hol_arr <= d).any() else 99 for d in dates]
    cal["days_to_holiday"] = np.minimum(nxt, 30)
    cal["days_since_holiday"] = np.minimum(prv, 30)

    base = pd.DataFrame({
        "date": np.repeat(dates.to_numpy(), S * P),
        "store_idx": np.tile(np.repeat(np.arange(S), P), D),
        "product_idx": np.tile(np.arange(P), S * D),
    })
    base["units_sold"] = u.ravel()
    for k, v in feats.items():
        base[k] = v.ravel()
    base["promotion_flag"] = flat(promo).ravel()
    base["discount_percentage"] = flat(disc).ravel()
    base["unit_price"] = flat(price).ravel()
    base = base.merge(cal, on="date", how="left")
    base["store_id"] = stores.store_id.to_numpy()[base.store_idx]
    base["product_id"] = products.product_id.to_numpy()[base.product_idx]
    base["region"] = stores.region.to_numpy()[base.store_idx]
    base["region_idx"] = base["region"].map({r: i for i, r in enumerate(REGIONS)}).astype(int)
    cat = products.category.to_numpy()[base.product_idx]
    base["category"] = cat
    base["category_idx"] = pd.Series(cat).map({c: i for i, c in enumerate(CATEGORIES)}).to_numpy()
    base["list_price"] = products.list_price.to_numpy()[base.product_idx].astype("float32")
    base["price_ratio"] = (base["unit_price"] / base["list_price"]).astype("float32")
    for c in ("dow", "month", "day_of_month", "week_of_year", "is_weekend", "is_holiday",
              "days_to_holiday", "days_since_holiday"):
        base[c] = base[c].astype("int16")
    return base


def split_masks(panel: pd.DataFrame, cfg) -> dict[str, pd.Series]:
    d = panel["date"]
    has = panel["units_sold"].notna() & panel["lag_42"].notna() & panel["roll_mean_28"].notna()
    return {
        "train": has & (d <= cfg.TRAIN_END),
        "val": has & (d >= cfg.VAL_START) & (d <= cfg.VAL_END),
        "test": has & (d >= cfg.TEST_START) & (d <= cfg.TEST_END),
        "future": panel["units_sold"].isna() & (d > cfg.END_DATE),
    }
