"""Phase 2: slow trend-following strategies.

Lengths are given in days and converted to bars, so the same rule runs on
daily or 4-hour candles. All parameters are fixed in advance (see run_trend.py);
changing them after seeing results would turn the test into curve-fitting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import rsi


def bars(days: float, bpd: float) -> int:
    return max(1, int(round(days * bpd)))


def tsmom_ensemble(close: pd.Series, bpd: float, lookbacks=(20, 60, 120)) -> pd.Series:
    """Time-series momentum: for each look-back, 1 if price is above where it
    was then. Position = share of look-backs that are up (0, 1/3, 2/3, 1).
    Averaging several look-backs avoids betting on one lucky parameter."""
    sigs = []
    for d in lookbacks:
        past = close.shift(bars(d, bpd))
        sigs.append((close > past).astype(float).where(past.notna()))
    return pd.concat(sigs, axis=1).mean(axis=1, skipna=False).fillna(0.0)


def donchian(close: pd.Series, high: pd.Series, low: pd.Series, bpd: float,
             entry: int = 20, exit_: int = 10) -> pd.Series:
    """Breakout: buy when the close beats the highest high of the previous
    `entry` days, sell when it falls below the lowest low of the previous `exit_` days."""
    upper = high.rolling(bars(entry, bpd)).max().shift(1).to_numpy()
    lower = low.rolling(bars(exit_, bpd)).min().shift(1).to_numpy()
    c = close.to_numpy()
    pos = np.zeros(len(c))
    state = 0.0
    for i in range(len(c)):
        if state == 0.0 and not np.isnan(upper[i]) and c[i] > upper[i]:
            state = 1.0
        elif state == 1.0 and not np.isnan(lower[i]) and c[i] < lower[i]:
            state = 0.0
        pos[i] = state
    return pd.Series(pos, index=close.index)


def vol_target(position: pd.Series, close: pd.Series, bpd: float,
               target: float = 0.40, window: int = 30) -> pd.Series:
    """Shrink the position when recent volatility is above `target` (annualised).
    Never scales above 1: spot only, no leverage."""
    rv = np.log(close).diff().rolling(bars(window, bpd)).std() * np.sqrt(365 * bpd)
    return position * (target / rv).clip(upper=1.0).fillna(0.0)


def apply_band(target: pd.Series, band: float = 0.10) -> pd.Series:
    """Only rebalance when the target moves at least `band` away from the
    current position (a full exit to 0 always goes through). Saves fees on
    the small daily wiggles of volatility-scaled positions."""
    t = target.fillna(0.0).to_numpy()
    out = np.zeros(len(t))
    cur = 0.0
    for i, v in enumerate(t):
        if (v == 0.0 and cur != 0.0) or abs(v - cur) >= band:
            cur = v
        out[i] = cur
    return pd.Series(out, index=target.index)


def build_slow_features(df: pd.DataFrame, bpd: float) -> pd.DataFrame:
    """Features for the regime model, measured over days to months."""
    c = df["close"]
    log_ret = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    for d in (7, 14, 30, 60, 120):
        f[f"ret_{d}d"] = np.log(c / c.shift(bars(d, bpd)))
    for d in (30, 90):
        f[f"vol_{d}d"] = log_ret.rolling(bars(d, bpd)).std() * np.sqrt(365 * bpd)
    f["vol_ratio"] = f["vol_30d"] / f["vol_90d"]
    for d in (20, 50, 100, 200):
        f[f"dist_sma_{d}d"] = c / c.rolling(bars(d, bpd)).mean() - 1
    f["drawdown_90d"] = c / c.rolling(bars(90, bpd)).max() - 1
    f["rsi_14d"] = rsi(c, bars(14, bpd)) / 100
    return f.replace([np.inf, -np.inf], np.nan)
