"""Paper-trading engine: virtual money, real prices, the exact model and
rebalance logic used in backtests. State lives in a folder (default: paper/):

    state.json    sleeves (cash + coin quantity), start prices, last processed candle
    trades.csv    every simulated trade
    equity.csv    one row per processed day: model value and buy & hold value
    STOP          if this file exists the bot does nothing (kill switch)
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import pandas as pd

from .model import DEFAULT, ModelConfig, config_from_dict, explain, target_exposure
from .portfolio import Sleeve, rebalance, simulate

MIN_HISTORY = 200        # days of candles needed before the model can speak
MAX_STALENESS_DAYS = 2   # refuse to trade on old data
MAX_DAILY_JUMP = 0.5     # a >50% one-day move is treated as a data error


class PaperError(RuntimeError):
    pass


def _p(folder: str, name: str) -> str:
    return os.path.join(folder, name)


def load_state(folder: str) -> dict:
    path = _p(folder, "state.json")
    if not os.path.exists(path):
        raise PaperError("Sanal hesap yok. Önce: python paper_trader.py init --capital 10000")
    with open(path) as fh:
        return json.load(fh)


def save_state(folder: str, state: dict) -> None:
    tmp = _p(folder, "state.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(state, fh, indent=2, default=str)
    os.replace(tmp, _p(folder, "state.json"))  # atomic: never leaves a half-written file


def init_state(folder: str, symbols: list[str], capital: float, exchange: str, cost: float,
               cfg: ModelConfig = DEFAULT) -> dict:
    if os.path.exists(_p(folder, "state.json")):
        raise PaperError(f"{folder}/state.json zaten var. Sıfırdan başlamak için klasörü sil ya da --dir ile "
                         f"başka bir klasör ver.")
    os.makedirs(folder, exist_ok=True)
    w = 1 / len(symbols)
    state = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "exchange": exchange,
             "capital": capital, "cost": cost, "config": cfg.as_dict(),
             "sleeves": {s: Sleeve(s, capital * w).to_dict() for s in symbols},
             "start_prices": {}, "last_candle": None, "runs": 0}
    save_state(folder, state)
    return state


def _append_csv(path: str, rows: list[dict]) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(path, mode="a", index=False, header=not os.path.exists(path))


def _check_data(symbol: str, closes: pd.Series, now: pd.Timestamp) -> None:
    if len(closes) < MIN_HISTORY:
        raise PaperError(f"{symbol}: yeterli geçmiş yok ({len(closes)} gün)")
    if closes.isna().any() or (closes <= 0).any():
        raise PaperError(f"{symbol}: veride boş ya da sıfır fiyat var")
    age = (now - (closes.index[-1] + pd.Timedelta(days=1))).days
    if age > MAX_STALENESS_DAYS:
        raise PaperError(f"{symbol}: son mum {age} gün eski — veri güncel değil, işlem yapılmadı")
    jump = abs(closes.iloc[-1] / closes.iloc[-2] - 1)
    if jump > MAX_DAILY_JUMP:
        raise PaperError(f"{symbol}: son günde %{jump * 100:.0f} hareket — veri hatası olabilir, işlem yapılmadı")


def run_step(folder: str, feed, force: bool = False) -> dict:
    """Process the latest closed daily candle once. Safe to call repeatedly."""
    if os.path.exists(_p(folder, "STOP")):
        return {"status": "stopped"}
    state = load_state(folder)
    cfg = config_from_dict(state["config"])
    now = feed.now()
    data = {}
    for s in state["sleeves"]:
        closes = feed.daily_closes(s, 900)
        _check_data(s, closes, now)  # any problem aborts the whole run: all or nothing
        data[s] = closes
    candle = str(min(c.index[-1] for c in data.values()).date())
    if state["last_candle"] == candle and not force:
        return {"status": "already_done", "candle": candle}

    trades, snapshot, details = [], {"date": candle}, {}
    total = bench = 0.0
    for s, closes in data.items():
        price = feed.last_price(s)
        state["start_prices"].setdefault(s, price)
        sleeve = Sleeve(**state["sleeves"][s])
        info = explain(closes, cfg)
        tr = rebalance(sleeve, price, info["target_exposure"], state["cost"], cfg.band)
        if tr:
            trades.append({"date": candle, "run_utc": now.isoformat(timespec="seconds"), **tr})
        state["sleeves"][s] = sleeve.to_dict()
        value = sleeve.value(price)
        start_capital = state["capital"] / len(data)
        bench_value = start_capital * price / state["start_prices"][s]
        snapshot[f"{s}_price"] = price
        snapshot[f"{s}_exposure"] = sleeve.exposure(price)
        snapshot[f"{s}_value"] = value
        total += value
        bench += bench_value
        details[s] = {**info, "price": price, "trade": tr, "value": value, "exposure": sleeve.exposure(price)}
    snapshot["model_total"] = total
    snapshot["buy_hold_total"] = bench
    _append_csv(_p(folder, "trades.csv"), trades)
    _append_csv(_p(folder, "equity.csv"), [snapshot])
    state["last_candle"] = candle
    state["runs"] += 1
    save_state(folder, state)
    return {"status": "ok", "candle": candle, "total": total, "buy_hold": bench, "details": details,
            "capital": state["capital"]}


def flatten_all(folder: str, feed) -> list[dict]:
    """Kill switch: sell everything at the current price and create STOP."""
    state = load_state(folder)
    trades = []
    for s, sd in state["sleeves"].items():
        sleeve = Sleeve(**sd)
        tr = rebalance(sleeve, feed.last_price(s), 0.0, state["cost"], 0.0)
        if tr:
            trades.append({"date": str(feed.now().date()), "run_utc": feed.now().isoformat(timespec="seconds"),
                           **tr, "reason": "STOP"})
        state["sleeves"][s] = sleeve.to_dict()
    _append_csv(_p(folder, "trades.csv"), trades)
    save_state(folder, state)
    open(_p(folder, "STOP"), "w").write(f"Durduruldu: {datetime.now(timezone.utc).isoformat()}\n")
    return trades


def compare_with_backtest(folder: str, closes: dict[str, pd.Series]) -> pd.DataFrame:
    """Replay the same days with the backtest simulator and line both up.
    Differences come only from fill prices and timing — the logic is shared."""
    state = load_state(folder)
    eq_path = _p(folder, "equity.csv")
    if not os.path.exists(eq_path):
        raise PaperError("Henüz sanal işlem günü yok.")
    paper = pd.read_csv(eq_path)
    paper["date"] = pd.to_datetime(paper["date"], utc=True)
    paper = paper.drop_duplicates("date", keep="last").set_index("date")
    cfg = config_from_dict(state["config"])
    targets = {s: target_exposure(c, cfg) for s, c in closes.items()}
    sim = simulate(closes, targets, state["cost"], cfg.band, capital=state["capital"],
                   start=paper.index[0], end=paper.index[-1] + pd.Timedelta(days=1))
    out = pd.DataFrame({"sanal": paper["model_total"], "backtest": sim.equity["total"]}).dropna()
    out["fark_%"] = (out["sanal"] / out["backtest"] - 1) * 100
    return out
