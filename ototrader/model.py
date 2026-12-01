"""The Ototrader model — single source of truth.

Backtests, validation and the paper-trading bot all call these functions, so
what is tested is exactly what trades.

How it works (daily candles):
  1. Trend signal: the average of 7 simple trend votes, each 0 or 1
       - momentum: is the price above where it was 10, 20, 40, 80, 160 days ago?
       - breakout: classic channel rules, buy above the 20-day high / sell below
         the 10-day low, and the same with 55/20 days
     Averaging many look-backs means we never bet on one lucky parameter.
  2. Volatility targeting: when the coin's recent volatility (30 days) is above
     40% a year, the position shrinks proportionally. Never above 1: spot only.
  3. A rebalance happens only if the target differs from the current exposure
     by 10+ percentage points (or the target is a full exit).

Why this design: phase 1 showed short-term direction prediction cannot pay for
trading costs; phase 2 and the robustness research showed slow trend rules
keep working across parameters and coins, mostly by avoiding the worst of bear
markets. See README.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

LOCK_DATE = "2025-01-01"  # everything from this date on is the locked test period


@dataclass(frozen=True)
class ModelConfig:
    mom_lookbacks: tuple[int, ...] = (10, 20, 40, 80, 160)
    channels: tuple[tuple[int, int], ...] = ((20, 10), (55, 20))
    target_vol: float = 0.40
    vol_window: int = 30
    band: float = 0.10

    def scaled(self, k: float) -> "ModelConfig":
        """Same model with every look-back multiplied by k (sensitivity tests)."""
        s = lambda d: max(2, int(round(d * k)))  # noqa: E731
        return replace(self, mom_lookbacks=tuple(s(d) for d in self.mom_lookbacks),
                       channels=tuple((s(e), s(x)) for e, x in self.channels))

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT = ModelConfig()


def config_from_dict(d: dict) -> ModelConfig:
    """Rebuild a config saved as JSON (lists back to tuples)."""
    d = dict(d)
    d["mom_lookbacks"] = tuple(d.get("mom_lookbacks", DEFAULT.mom_lookbacks))
    d["channels"] = tuple(tuple(x) for x in d.get("channels", DEFAULT.channels))
    return ModelConfig(**d)


def _votes(close: pd.Series, cfg: ModelConfig) -> pd.DataFrame:
    """Each column is one trend vote (1 = up-trend), NaN until it has enough history."""
    v = {}
    for d in cfg.mom_lookbacks:
        past = close.shift(d)
        v[f"momentum_{d}d"] = (close > past).astype(float).where(past.notna())
    for entry, exit_ in cfg.channels:
        upper = close.rolling(entry).max().shift(1).to_numpy()
        lower = close.rolling(exit_).min().shift(1).to_numpy()
        c = close.to_numpy()
        state, out = 0.0, np.full(len(c), np.nan)
        for i in range(len(c)):
            if np.isnan(upper[i]):
                continue
            if state == 0.0 and c[i] > upper[i]:
                state = 1.0
            elif state == 1.0 and not np.isnan(lower[i]) and c[i] < lower[i]:
                state = 0.0
            out[i] = state
        v[f"breakout_{entry}_{exit_}d"] = out
    return pd.DataFrame(v, index=close.index)


def realized_vol(close: pd.Series, cfg: ModelConfig) -> pd.Series:
    return np.log(close).diff().rolling(cfg.vol_window).std() * np.sqrt(365)


def trend_signal(close: pd.Series, cfg: ModelConfig = DEFAULT) -> pd.Series:
    """0..1 — share of trend votes that say 'up'. 0 until every vote has history."""
    return _votes(close, cfg).mean(axis=1, skipna=False).fillna(0.0)


def target_exposure(close: pd.Series, cfg: ModelConfig = DEFAULT) -> pd.Series:
    """Fraction of the coin's capital that should be in the coin (0..1), decided at each close."""
    scale = (cfg.target_vol / realized_vol(close, cfg)).clip(upper=1.0)
    return (trend_signal(close, cfg) * scale).fillna(0.0).clip(0.0, 1.0)


def explain(close: pd.Series, cfg: ModelConfig = DEFAULT) -> dict:
    """Why the model wants what it wants on the latest bar (for humans)."""
    votes = _votes(close, cfg).iloc[-1]
    rv = realized_vol(close, cfg).iloc[-1]
    return {
        "date": close.index[-1],
        "close": float(close.iloc[-1]),
        "votes": {k: (None if np.isnan(x) else int(x)) for k, x in votes.items()},
        "trend_signal": float(trend_signal(close, cfg).iloc[-1]),
        "volatility": float(rv),
        "vol_scale": float(min(1.0, cfg.target_vol / rv)) if rv > 0 else 0.0,
        "target_exposure": float(target_exposure(close, cfg).iloc[-1]),
    }
