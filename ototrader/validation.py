"""Statistics that answer: is this result real, or could it be luck?"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

PPY = 365  # daily crypto bars per year
EULER = 0.5772156649
N = NormalDist()


def sharpe(r: pd.Series | np.ndarray, ppy: int = PPY) -> float:
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(ppy)) if sd > 0 else 0.0


def summary(equity: pd.Series, trades: pd.DataFrame | None = None, ppy: int = PPY) -> dict:
    r = equity.pct_change().fillna(0.0)
    years = len(r) / ppy
    final = equity.iloc[-1] / equity.iloc[0]
    dd = (equity / equity.cummax() - 1).min()
    cagr = final ** (1 / years) - 1 if years > 0 and final > 0 else float("nan")
    out = {
        "total_return": final - 1,
        "cagr": cagr,
        "sharpe": sharpe(r, ppy),
        "max_drawdown": dd,
        "volatility": r.std() * math.sqrt(ppy),
        "calmar": cagr / abs(dd) if dd < 0 else float("nan"),
    }
    if trades is not None:
        out["n_trades"] = len(trades)
        if len(trades):
            # yearly drag: each fee measured against the capital at that moment
            fee_by_day = trades.groupby("date")["fee"].sum()
            out["fee_drag"] = float((fee_by_day / equity.reindex(fee_by_day.index)).sum() / years)
        else:
            out["fee_drag"] = 0.0
    return out


def stationary_bootstrap_indices(n_boot: int, n: int, mean_block: int,
                                 rng: np.random.Generator) -> np.ndarray:
    """Politis–Romano stationary bootstrap: random-length blocks (average
    `mean_block` days) keep the day-to-day dependence of the original series,
    such as volatility clusters. Returns an (n_boot, n) array of day indices."""
    t = np.arange(n)
    resets = rng.random((n_boot, n)) < 1.0 / mean_block
    resets[:, 0] = True
    block_start_t = np.maximum.accumulate(np.where(resets, t, 0), axis=1)
    random_starts = rng.integers(n, size=(n_boot, n))
    start_val = np.take_along_axis(random_starts, block_start_t, axis=1)
    return (start_val + (t - block_start_t)) % n


def _row_sharpe(m: np.ndarray, ppy: int) -> np.ndarray:
    sd = m.std(axis=1, ddof=1)
    return np.where(sd > 0, m.mean(axis=1) / np.where(sd > 0, sd, 1) * math.sqrt(ppy), 0.0)


def sharpe_diff_test(r_model: pd.Series, r_bench: pd.Series, n_boot: int = 2000,
                     mean_block: int = 20, seed: int = 0, ppy: int = PPY) -> dict:
    """Resample the two return series together (same days) many times and look
    at how the Sharpe difference varies. p = share of resamples where the
    model is NOT better — a small p means the edge is unlikely to be luck."""
    a, b = np.asarray(r_model, float), np.asarray(r_bench, float)
    rng = np.random.default_rng(seed)
    diffs = []
    for chunk in range(0, n_boot, 250):
        ix = stationary_bootstrap_indices(min(250, n_boot - chunk), len(a), mean_block, rng)
        diffs.append(_row_sharpe(a[ix], ppy) - _row_sharpe(b[ix], ppy))
    diffs = np.concatenate(diffs)
    return {"diff": sharpe(a, ppy) - sharpe(b, ppy),
            "ci_low": float(np.quantile(diffs, 0.025)), "ci_high": float(np.quantile(diffs, 0.975)),
            "p_value": float((diffs <= 0).mean())}


def deflated_sharpe(r: pd.Series, n_trials: int, trial_sharpe_std: float, ppy: int = PPY) -> dict:
    """Deflated Sharpe Ratio (Bailey & López de Prado, 2014).

    If you try `n_trials` strategies with no real skill whose Sharpe ratios
    scatter with std `trial_sharpe_std` (annualised), the best of them will
    look good by luck alone. SR0 is that 'best lucky Sharpe'. The DSR is the
    probability that our Sharpe genuinely beats it, given the length of the
    test and the skew / fat tails of the returns."""
    r = np.asarray(r, float)
    t = len(r)
    sr = r.mean() / r.std(ddof=1)
    skew = float(pd.Series(r).skew())
    kurt = float(pd.Series(r).kurt()) + 3.0
    v = (trial_sharpe_std / math.sqrt(ppy)) ** 2
    sr0 = math.sqrt(v) * ((1 - EULER) * N.inv_cdf(1 - 1 / n_trials)
                          + EULER * N.inv_cdf(1 - 1 / (n_trials * math.e)))
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    prob = N.cdf((sr - sr0) * math.sqrt(t - 1) / denom)
    return {"sharpe": sr * math.sqrt(ppy), "sr0": sr0 * math.sqrt(ppy), "probability": prob}


def yearly_returns(equities: dict[str, pd.Series]) -> pd.DataFrame:
    df = pd.DataFrame(equities)
    r = df.pct_change().fillna(0.0)
    out = (1 + r).groupby(df.index.year).prod() - 1
    out.index.name = "Yıl"
    return out
