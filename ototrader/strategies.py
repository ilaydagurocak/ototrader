"""Strategies turn data (or model probabilities) into a position: 1 = long, 0 = flat.

Baselines matter: a model is only interesting if it beats simply holding
the coin (buy & hold) and a classic rule (moving-average crossover).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def buy_and_hold(close: pd.Series) -> pd.Series:
    return pd.Series(1.0, index=close.index)


def sma_cross(close: pd.Series, fast: int = 50, slow: int = 200) -> pd.Series:
    f, s = close.rolling(fast).mean(), close.rolling(slow).mean()
    return (f > s).astype(float).where(s.notna(), 0.0)


def proba_to_position(proba: pd.Series, enter: float, exit_: float) -> pd.Series:
    """Go long when P(up) >= enter, go flat when it drops below exit_.
    The gap between the two (hysteresis) avoids paying fees on every wiggle."""
    p = proba.to_numpy()
    pos = np.zeros(len(p))
    state = 0.0
    for i, v in enumerate(p):
        if np.isnan(v):
            state = 0.0
        elif state == 0.0 and v >= enter:
            state = 1.0
        elif state == 1.0 and v < exit_:
            state = 0.0
        pos[i] = state
    return pd.Series(pos, index=proba.index)
