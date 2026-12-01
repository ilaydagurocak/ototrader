"""Coin Metrics community data (daily, free, hosted on GitHub).

Gives much longer daily history than exchange APIs (BTC since 2010) plus
on-chain metrics such as MVRV and active addresses. Prices are daily
reference rates (one price per day), so open/high/low are set equal to close.
"""
from __future__ import annotations

import io
import os
import urllib.request

import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/coinmetrics/data/master/csv/{asset}.csv"
ONCHAIN = {"CapMVRVCur": "mvrv", "AdrActCnt": "active_addresses", "TxCnt": "tx_count",
           "CapMrktCurUSD": "market_cap"}


def cm_path(data_dir: str, asset: str) -> str:
    return os.path.join(data_dir, f"coinmetrics_{asset.lower()}_1d.csv")


def download_cm(asset: str, data_dir: str = "data") -> pd.DataFrame:
    """Fetch the full CSV for one asset (e.g. 'btc') and keep the useful columns."""
    with urllib.request.urlopen(URL.format(asset=asset.lower()), timeout=60) as resp:
        raw = pd.read_csv(io.BytesIO(resp.read()), low_memory=False)
    df = to_ohlcv(raw)
    os.makedirs(data_dir, exist_ok=True)
    df.to_csv(cm_path(data_dir, asset))
    return df


PRICE_COLUMNS = ("PriceUSD", "ReferenceRateUSD", "ReferenceRate")


def to_ohlcv(raw: pd.DataFrame) -> pd.DataFrame:
    col = next((c for c in PRICE_COLUMNS if c in raw), None)
    if col is None:
        raise ValueError("Coin Metrics dosyasında fiyat sütunu yok")
    raw = raw.dropna(subset=[col])
    idx = pd.to_datetime(raw["time"], utc=True)
    price = raw[col].astype(float).to_numpy()
    df = pd.DataFrame({"open": price, "high": price, "low": price, "close": price}, index=idx)
    vol = raw.get("volume_reported_spot_usd_1d")
    df["volume"] = vol.astype(float).to_numpy() if vol is not None else np.nan
    for src, dst in ONCHAIN.items():
        if src in raw:
            df[dst] = raw[src].astype(float).to_numpy()
    df.index.name = "timestamp"
    return df.sort_index()


def load_cm(data_dir: str, asset: str) -> pd.DataFrame:
    df = pd.read_csv(cm_path(data_dir, asset), index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df.sort_index()
