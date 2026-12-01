"""Long-only spot backtester with trading costs, plus performance metrics.

Timing convention: a position decided at the close of bar t is held during
bar t+1 (we can't trade on a candle we haven't seen close yet).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def run_backtest(close: pd.Series, position: pd.Series, cost_per_side: float) -> pd.DataFrame:
    """position: desired exposure (0..1) decided at each bar's close."""
    position = position.reindex(close.index).fillna(0.0).clip(0, 1)
    held = position.shift(1).fillna(0.0)
    ret = close.pct_change().fillna(0.0)
    turnover = held.diff().abs()
    turnover.iloc[0] = held.iloc[0]
    cost = turnover * cost_per_side
    net = held * ret - cost
    return pd.DataFrame({
        "position": held,
        "ret": net,
        "cost": cost,
        "equity": (1 + net).cumprod(),
    })


def extract_trades(bt: pd.DataFrame) -> np.ndarray:
    """Net return of each round trip (entry and exit costs included)."""
    held = bt["position"].to_numpy() > 0
    eq = bt["equity"].to_numpy()
    n = len(held)
    trades = []
    i = 0
    while i < n:
        if held[i] and (i == 0 or not held[i - 1]):
            j = i
            while j < n and held[j]:
                j += 1
            end = j if j < n else n - 1  # first flat bar carries the exit cost
            base = eq[i - 1] if i > 0 else 1.0
            trades.append(eq[end] / base - 1)
            i = j
        else:
            i += 1
    return np.array(trades)


def compute_metrics(bt: pd.DataFrame, bars_per_year: float) -> dict:
    r, eq = bt["ret"], bt["equity"]
    years = len(r) / bars_per_year
    final = eq.iloc[-1]
    sd = r.std()
    trades = extract_trades(bt)
    return {
        "total_return": final - 1,
        "cagr": final ** (1 / years) - 1 if years > 0 and final > 0 else np.nan,
        "sharpe": r.mean() / sd * np.sqrt(bars_per_year) if sd > 0 else 0.0,
        "max_drawdown": (eq / eq.cummax() - 1).min(),
        "n_trades": len(trades),
        "n_changes": int((bt["cost"] > 0).sum()),
        "win_rate": (trades > 0).mean() if len(trades) else np.nan,
        "avg_trade": trades.mean() if len(trades) else np.nan,
        "exposure": (bt["position"] > 0).mean(),
        "costs_paid": bt["cost"].sum(),
    }
