"""Metrics and the four forecasting approaches.

1. Seasonal Naive   - same weekday of the most recent observed week at forecast origin.
2. Moving Average   - flat mean of the 28 days up to the forecast origin.
3. Random Forest    - bagged trees on the engineered features (log1p target).
4. LightGBM         - gradient-boosted trees on the engineered features (log1p target).

Baselines are evaluated per rolling 16-day origin. The ML models use features that only
look back >= 16 days, which is valid for any origin (see features.py).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from config import HORIZON, SEED
from features import FEATURES


def mae(actual, pred) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(pred))))


def rmsle(actual, pred) -> float:
    a, p = np.asarray(actual, dtype=float), np.clip(np.asarray(pred, dtype=float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(a) - np.log1p(p)) ** 2)))


def baseline_predictions(panel: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Seasonal-naive and moving-average predictions for [start, end] using rolling 16-day origins.

    Panel must be sorted date-major with a fixed number of series per day.
    """
    n_series = panel.groupby("date").size().iloc[0]
    dates = panel["date"].drop_duplicates().to_numpy()
    units = panel["units_sold"].to_numpy().reshape(len(dates), n_series)
    date_idx = {d: i for i, d in enumerate(dates)}
    t0, t1 = date_idx[np.datetime64(start)], date_idx[np.datetime64(end)]
    sn = np.full((t1 - t0 + 1, n_series), np.nan)
    ma = np.full_like(sn, np.nan)
    for b in range(t0, t1 + 1, HORIZON):
        origin = b - 1
        ma_val = units[origin - 27:origin + 1].mean(axis=0)
        for t in range(b, min(b + HORIZON, t1 + 1)):
            k = int(np.ceil((t - origin) / 7))
            sn[t - t0] = units[t - 7 * k]
            ma[t - t0] = ma_val
    return pd.DataFrame({"seasonal_naive": sn.ravel(), "moving_average": ma.ravel()})


def train_random_forest(X: pd.DataFrame, y: np.ndarray, n_rows: int = 600_000) -> RandomForestRegressor:
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), size=min(n_rows, len(X)), replace=False)
    rf = RandomForestRegressor(n_estimators=80, max_depth=16, min_samples_leaf=20, max_features=0.5,
                               n_jobs=-1, random_state=SEED)
    rf.fit(X.iloc[idx][FEATURES].fillna(-1), np.log1p(y[idx]))
    return rf


def train_lightgbm(Xtr, ytr, Xva=None, yva=None, num_rounds: int = 2000) -> lgb.Booster:
    params = dict(objective="regression", metric="rmse", learning_rate=0.05, num_leaves=127,
                  min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=1.0, seed=SEED, verbose=-1, num_threads=16)
    dtr = lgb.Dataset(Xtr[FEATURES], np.log1p(ytr),
                      categorical_feature=["store_idx", "product_idx", "category_idx", "region_idx"])
    if Xva is None:
        return lgb.train(params, dtr, num_boost_round=num_rounds)
    dva = lgb.Dataset(Xva[FEATURES], np.log1p(yva), reference=dtr)
    return lgb.train(params, dtr, num_boost_round=num_rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)])


def predict_log_model(model, X: pd.DataFrame) -> np.ndarray:
    if isinstance(model, lgb.Booster):
        p = model.predict(X[FEATURES], num_iteration=model.best_iteration or None)
    else:
        p = model.predict(X[FEATURES].fillna(-1))
    return np.clip(np.expm1(p), 0, None)
