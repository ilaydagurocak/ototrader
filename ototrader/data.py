"""Market data: download candles from an exchange via ccxt, cache them as CSV,
or generate synthetic data for sanity checks."""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]


# ---------------------------------------------------------------- timeframes
def timeframe_minutes(tf: str) -> int:
    m = re.fullmatch(r"(\d+)([mhdw])", tf)
    if not m:
        raise ValueError(f"Bilinmeyen zaman dilimi: {tf} (örn. 15m, 1h, 4h, 1d)")
    n, unit = int(m.group(1)), m.group(2)
    return n * {"m": 1, "h": 60, "d": 1440, "w": 10080}[unit]


def bars_per_day(tf: str) -> float:
    return 1440 / timeframe_minutes(tf)


def bars_per_year(tf: str) -> float:
    return 365 * bars_per_day(tf)  # crypto trades 24/7


# ------------------------------------------------------------------- caching
def csv_path(data_dir: str, exchange: str, symbol: str, timeframe: str) -> str:
    return os.path.join(data_dir, f"{exchange}_{symbol.replace('/', '-')}_{timeframe}.csv")


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "timestamp"
    return df[COLUMNS].astype(float).sort_index()


def _to_frame(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["timestamp"] + COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    return df.astype(float)


# ------------------------------------------------------------------ download
def download(exchange_id: str, symbol: str, timeframe: str, start: str,
             since_ms: int | None = None) -> pd.DataFrame:
    """Fetch OHLCV candles page by page. Public endpoint — no API key needed."""
    import ccxt  # imported lazily so the rest works without ccxt installed

    ex = getattr(ccxt, exchange_id)({"enableRateLimit": True})
    tf_ms = timeframe_minutes(timeframe) * 60_000
    since = since_ms if since_ms is not None else ex.parse8601(f"{start}T00:00:00Z")
    rows: list = []
    while True:
        batch = ex.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
        if not batch:
            break
        rows.extend(batch)
        last = batch[-1][0]
        stamp = pd.to_datetime(last, unit="ms", utc=True)
        print(f"  {stamp:%Y-%m-%d %H:%M}  ({len(rows)} mum)", end="\r", flush=True)
        if last + tf_ms >= ex.milliseconds():
            break
        since = last + tf_ms
    print()
    if not rows:
        return pd.DataFrame(columns=COLUMNS, dtype=float)
    df = _to_frame(rows)
    # The newest candle is usually still forming — drop it.
    now = pd.Timestamp.now(tz="UTC")
    return df[df.index + pd.Timedelta(minutes=timeframe_minutes(timeframe)) <= now]


def update_csv(data_dir: str, exchange_id: str, symbol: str, timeframe: str,
               start: str) -> pd.DataFrame:
    """Download once, then only fetch new candles on later runs."""
    path = csv_path(data_dir, exchange_id, symbol, timeframe)
    if os.path.exists(path):
        old = load_csv(path)
        since = int(old.index[-1].timestamp() * 1000) + timeframe_minutes(timeframe) * 60_000
        print(f"Mevcut veri: {len(old)} mum, son: {old.index[-1]:%Y-%m-%d %H:%M}. Güncelleniyor...")
        new = download(exchange_id, symbol, timeframe, start, since_ms=since)
        df = pd.concat([old, new])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    else:
        print(f"{exchange_id} {symbol} {timeframe} verisi {start} tarihinden itibaren indiriliyor...")
        df = download(exchange_id, symbol, timeframe, start)
    os.makedirs(data_dir, exist_ok=True)
    df.to_csv(path)
    return df


def check_gaps(df: pd.DataFrame, timeframe: str) -> tuple[int, int]:
    """Return (number of gaps, number of missing candles)."""
    step = pd.Timedelta(minutes=timeframe_minutes(timeframe))
    diffs = df.index.to_series().diff().dropna()
    gaps = diffs[diffs > step]
    missing = int(sum(g / step - 1 for g in gaps))
    return len(gaps), missing


# ----------------------------------------------------------------- synthetic
def make_synthetic(n_bars: int = 50_000, timeframe: str = "1h", seed: int = 42,
                   start: str = "2019-01-01") -> pd.DataFrame:
    """Random walk with volatility clustering (GARCH(1,1)) and fat tails.

    The returns are unpredictable by construction, so a model should NOT make
    money here after costs. If it does, the backtest is leaking future data.
    """
    rng = np.random.default_rng(seed)
    minutes = timeframe_minutes(timeframe)
    long_run_var = (0.006 ** 2) * (minutes / 60)  # ~0.6% per hour, BTC-like
    alpha, beta = 0.08, 0.90
    omega = long_run_var * (1 - alpha - beta)
    dof = 4
    shocks = rng.standard_t(dof, n_bars) / np.sqrt(dof / (dof - 2))

    var = np.empty(n_bars)
    r = np.empty(n_bars)
    var[0] = long_run_var
    for t in range(n_bars):
        if t > 0:
            var[t] = omega + alpha * r[t - 1] ** 2 + beta * var[t - 1]
        r[t] = np.sqrt(var[t]) * shocks[t]

    close = 10_000 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[10_000.0], close[:-1]])
    wick = np.abs(rng.normal(0, np.sqrt(var) * 0.5))
    high = np.maximum(open_, close) * (1 + wick)
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, np.sqrt(var) * 0.5)))
    volume = np.exp(rng.normal(5, 0.3, n_bars) + 40 * np.abs(r))

    idx = pd.date_range(start, periods=n_bars, freq=f"{minutes}min", tz="UTC", name="timestamp")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": volume}, index=idx)
