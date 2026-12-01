"""Price feeds for the paper-trading bot.

CcxtFeed reads live public market data from an exchange (no API key).
FrameFeed replays stored data, used by the tests to run the bot day by day.
"""
from __future__ import annotations

import pandas as pd


class CcxtFeed:
    def __init__(self, exchange_id: str = "binance"):
        import ccxt

        self.ex = getattr(ccxt, exchange_id)({"enableRateLimit": True})

    def daily_closes(self, symbol: str, days: int = 900) -> pd.Series:
        since = self.ex.milliseconds() - (days + 2) * 86_400_000
        rows = self.ex.fetch_ohlcv(symbol, "1d", since=since, limit=days + 2)
        df = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "c", "v"])
        idx = pd.to_datetime(df["ts"], unit="ms", utc=True)
        s = pd.Series(df["c"].astype(float).to_numpy(), index=idx, name=symbol)
        now = pd.Timestamp.now(tz="UTC")
        return s[s.index + pd.Timedelta(days=1) <= now]  # closed candles only

    def last_price(self, symbol: str) -> float:
        t = self.ex.fetch_ticker(symbol)
        return float(t.get("last") or t.get("close"))

    def now(self) -> pd.Timestamp:
        return pd.Timestamp.now(tz="UTC")


class FrameFeed:
    """Pretends today is `today`: only candles that closed before it are visible,
    and the 'live' price is the last close."""

    def __init__(self, closes: dict[str, pd.Series], today: pd.Timestamp):
        self.closes = closes
        self.today = today

    def daily_closes(self, symbol: str, days: int = 900) -> pd.Series:
        s = self.closes[symbol]
        return s[s.index + pd.Timedelta(days=1) <= self.today].iloc[-days:]

    def last_price(self, symbol: str) -> float:
        return float(self.daily_closes(symbol).iloc[-1])

    def now(self) -> pd.Timestamp:
        return self.today
