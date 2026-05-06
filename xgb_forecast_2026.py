from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


@dataclass(frozen=True)
class Config:
    input_csv: str = "price_monthly_2016_2025_combined.csv"
    output_csv: str = "forecast_2026_monthly_xgboost.csv"
    start_forecast: str = "2026-01"
    end_forecast: str = "2026-12"

    # Feature settings
    lags: tuple[int, ...] = (1, 2, 3, 6, 12)
    rolling_windows: tuple[int, ...] = (3, 6, 12)

    # Model settings (reasonable defaults for small monthly series)
    n_estimators: int = 600
    learning_rate: float = 0.03
    max_depth: int = 4
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    reg_lambda: float = 1.0
    reg_alpha: float = 0.0
    min_child_weight: float = 1.0
    gamma: float = 0.0
    random_state: int = 42


def load_series(path: str) -> pd.Series:
    df = pd.read_csv(path)
    # First column is the YYYY-MM index (unnamed)
    month_col = df.columns[0]
    df[month_col] = pd.PeriodIndex(df[month_col], freq="M").to_timestamp(how="start")
    s = pd.Series(df["price"].astype(float).to_numpy(), index=df[month_col], name="price").sort_index()
    return s


def build_features(series: pd.Series, cfg: Config) -> pd.DataFrame:
    """
    Builds supervised learning features from a monthly price series.
    Index is monthly timestamp (month start).
    """
    df = pd.DataFrame({"y": series})
    idx = df.index
    df["month"] = idx.month
    df["year"] = idx.year
    df["t"] = np.arange(len(df), dtype=float)

    # Cyclical encoding for month-of-year
    df["month_sin"] = np.sin(2 * math.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * math.pi * df["month"] / 12.0)

    # Lags
    for k in cfg.lags:
        df[f"lag_{k}"] = df["y"].shift(k)

    # Rolling means (shifted so they don't leak the current value)
    for w in cfg.rolling_windows:
        df[f"roll_mean_{w}"] = df["y"].shift(1).rolling(w).mean()

    return df


def train_model(train_df: pd.DataFrame, cfg: Config) -> XGBRegressor:
    feature_cols = [c for c in train_df.columns if c != "y"]
    X = train_df[feature_cols].to_numpy()
    y = train_df["y"].to_numpy()

    model = XGBRegressor(
        n_estimators=cfg.n_estimators,
        learning_rate=cfg.learning_rate,
        max_depth=cfg.max_depth,
        subsample=cfg.subsample,
        colsample_bytree=cfg.colsample_bytree,
        reg_lambda=cfg.reg_lambda,
        reg_alpha=cfg.reg_alpha,
        min_child_weight=cfg.min_child_weight,
        gamma=cfg.gamma,
        random_state=cfg.random_state,
        objective="reg:squarederror",
        n_jobs=0,
    )
    model.fit(X, y)
    return model


def iterative_forecast(series: pd.Series, cfg: Config) -> pd.DataFrame:
    # Build training frame and drop rows with NaNs from lags/rolling.
    feats = build_features(series, cfg)
    train_df = feats.dropna().copy()
    model = train_model(train_df, cfg)
    feature_cols = [c for c in train_df.columns if c != "y"]

    # Forecast months
    forecast_index = pd.period_range(cfg.start_forecast, cfg.end_forecast, freq="M").to_timestamp(how="start")
    history = series.copy()

    preds = []
    for ts in forecast_index:
        # Create a one-row feature frame using updated history
        row_feats = build_features(history, cfg).iloc[[-1]].copy()
        # row_feats currently corresponds to last timestamp in history; we need features for ts
        # Extend history index by one step (month) with NaN placeholder to compute calendar features.
        extended = pd.concat([history, pd.Series([np.nan], index=[ts], name=history.name)])
        row_feats = build_features(extended, cfg).loc[[ts]].copy()

        # If rolling windows/lags can’t be computed yet, raise (shouldn't happen with long history).
        if row_feats[feature_cols].isna().any(axis=None):
            raise RuntimeError(f"Not enough history to build features for {ts.date()}")

        yhat = float(model.predict(row_feats[feature_cols].to_numpy())[0])
        preds.append((ts, yhat))
        history.loc[ts] = yhat

    out = pd.DataFrame(preds, columns=["month_ts", "price_forecast"])
    out["month"] = out["month_ts"].dt.to_period("M").astype(str)
    out = out[["month", "price_forecast"]]
    return out


def main() -> None:
    cfg = Config()
    s = load_series(cfg.input_csv)
    forecast = iterative_forecast(s, cfg)
    forecast.to_csv(cfg.output_csv, index=False)
    print(f"Saved: {cfg.output_csv}")
    print(forecast.head(12).to_string(index=False))


if __name__ == "__main__":
    main()

