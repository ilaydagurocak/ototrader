"""Feature engineering and labels.

Rule: a feature at bar t may only use data up to and including the close of
bar t. tests/test_core.py checks this automatically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build_features(df: pd.DataFrame, timeframe_minutes: int) -> pd.DataFrame:
    c = df["close"]
    log_ret = np.log(c).diff()
    f = pd.DataFrame(index=df.index)

    # Momentum: returns over several look-backs (in bars)
    for k in (1, 2, 4, 8, 24, 72):
        f[f"ret_{k}"] = np.log(c / c.shift(k))

    # Volatility regime
    for w in (24, 72, 168):
        f[f"vol_{w}"] = log_ret.rolling(w).std()
    f["vol_ratio"] = f["vol_24"] / f["vol_168"]

    # Trend: distance from moving averages
    for w in (20, 50, 200):
        f[f"dist_sma_{w}"] = c / c.rolling(w).mean() - 1

    f["rsi_14"] = rsi(c, 14) / 100

    # Candle shape
    f["range"] = (df["high"] - df["low"]) / c
    f["body"] = (df["close"] - df["open"]) / c

    # Volume surprise
    lv = np.log1p(df["volume"])
    f["volume_z"] = (lv - lv.rolling(72).mean()) / lv.rolling(72).std()

    # Time of day / week (intraday timeframes only)
    if timeframe_minutes < 1440:
        hour = df.index.hour + df.index.minute / 60
        f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    f["dow_sin"] = np.sin(2 * np.pi * df.index.day_of_week / 7)
    f["dow_cos"] = np.cos(2 * np.pi * df.index.day_of_week / 7)

    return f.replace([np.inf, -np.inf], np.nan)


def make_labels(close: pd.Series, horizon: int, threshold: float) -> tuple[pd.Series, pd.Series]:
    """Direction label over the next `horizon` bars:
        1   = rose more than `threshold`  (threshold = round-trip trading cost)
        0   = fell more than `threshold`
        NaN = moved less than that either way (too small to trade, left out of training)

    Symmetric on purpose: a one-sided label like "rose > 0.3%" is easier to hit
    when volatility is high, so a model could look skilful just by spotting
    volatile periods — which says nothing about direction."""
    fwd = np.log(close.shift(-horizon) / close)
    y = pd.Series(np.nan, index=close.index)
    y[fwd > threshold] = 1.0
    y[fwd < -threshold] = 0.0
    return y, fwd
