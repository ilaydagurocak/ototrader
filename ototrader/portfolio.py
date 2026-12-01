"""Holdings-based portfolio simulator.

Unlike the quick vectorised backtester, this tracks real cash and coin
quantities, exactly like the paper-trading bot does. Each coin gets its own
sleeve (a share of the starting capital) and is managed independently.
The same `rebalance` function is used in backtests and in paper trading.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass
class Sleeve:
    symbol: str
    cash: float
    qty: float = 0.0

    def value(self, price: float) -> float:
        return self.cash + self.qty * price

    def exposure(self, price: float) -> float:
        v = self.value(price)
        return self.qty * price / v if v > 0 else 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def rebalance(sleeve: Sleeve, price: float, target: float, cost: float, band: float) -> dict | None:
    """Move the sleeve towards `target` exposure if the gap is at least `band`
    (a full exit always goes through). `cost` is fee + slippage per side, as a
    fraction of the traded amount. Returns the trade, or None."""
    target = min(max(float(target), 0.0), 1.0)
    current = sleeve.exposure(price)
    full_exit = target == 0.0 and sleeve.qty > 0
    if not full_exit and abs(target - current) < band:
        return None
    holding = sleeve.qty * price
    delta = target * sleeve.value(price) - holding
    if full_exit:
        notional, side = holding, "SAT"
    elif delta > 0:
        notional, side = min(delta, sleeve.cash / (1 + cost)), "AL"
    else:
        notional, side = min(-delta, holding), "SAT"
    if notional <= 0:
        return None
    qty = notional / price
    fee = notional * cost
    if side == "AL":
        sleeve.qty += qty
        sleeve.cash -= notional + fee
    else:
        sleeve.qty = 0.0 if full_exit else sleeve.qty - qty
        sleeve.cash += notional - fee
    return {"symbol": sleeve.symbol, "side": side, "price": price, "qty": qty,
            "notional": notional, "fee": fee, "target": target, "exposure_before": current,
            "exposure_after": sleeve.exposure(price)}


@dataclass
class SimResult:
    equity: pd.DataFrame      # one column per coin + "total"
    exposure: pd.DataFrame    # actual exposure per coin after each day's trade
    trades: pd.DataFrame

    @property
    def returns(self) -> pd.Series:
        return self.equity["total"].pct_change().fillna(0.0)


def simulate(closes: dict[str, pd.Series], targets: dict[str, pd.Series], cost: float, band: float,
             capital: float = 10_000.0, weights: dict[str, float] | None = None,
             start=None, end=None, lag: int = 0) -> SimResult:
    """Replay history day by day. At each close: compute nothing new, just
    trade each sleeve towards its target exposure at that close price.
    `lag` delays execution by N days (stress test for slow execution)."""
    symbols = list(closes)
    weights = weights or {s: 1 / len(symbols) for s in symbols}
    idx = None
    for s in symbols:
        i = closes[s].dropna().index
        idx = i if idx is None else idx.intersection(i)
    if start is not None:
        idx = idx[idx >= pd.Timestamp(start)]
    if end is not None:
        idx = idx[idx < pd.Timestamp(end)]
    sleeves = {s: Sleeve(s, capital * weights[s]) for s in symbols}
    tgt = {s: targets[s].shift(lag).reindex(idx).fillna(0.0).to_numpy() for s in symbols}
    px = {s: closes[s].reindex(idx).to_numpy() for s in symbols}
    eq = {s: [] for s in symbols}
    ex = {s: [] for s in symbols}
    trades = []
    for t, day in enumerate(idx):
        for s in symbols:
            tr = rebalance(sleeves[s], px[s][t], tgt[s][t], cost, band)
            if tr:
                trades.append({"date": day, **tr})
            eq[s].append(sleeves[s].value(px[s][t]))
            ex[s].append(sleeves[s].exposure(px[s][t]))
    equity = pd.DataFrame(eq, index=idx)
    equity["total"] = equity.sum(axis=1)
    return SimResult(equity=equity, exposure=pd.DataFrame(ex, index=idx),
                     trades=pd.DataFrame(trades))


def buy_and_hold(closes: dict[str, pd.Series], cost: float, **kw) -> SimResult:
    ones = {s: pd.Series(1.0, index=c.index) for s, c in closes.items()}
    return simulate(closes, ones, cost, band=0.0, **kw)
