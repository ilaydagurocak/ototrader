"""Download historical candles (no API key needed).

    python download_data.py --symbol BTC/USDT ETH/USDT --timeframe 1d --start 2017-08-01   # Binance
    python download_data.py --source coinmetrics --symbol BTC/USDT ETH/USDT              # longer daily history
    python download_data.py --exchange okx                                               # if Binance is unreachable

Running it again only fetches the new candles (Binance) or refreshes the file (Coin Metrics).
"""
import argparse

from ototrader.data import check_gaps, update_csv


def main() -> None:
    ap = argparse.ArgumentParser(description="Geçmiş fiyat verisi indir")
    ap.add_argument("--source", choices=["binance", "coinmetrics"], default="binance",
                    help="binance (ccxt ile, her zaman dilimi) ya da coinmetrics (sadece günlük, BTC 2010'dan)")
    ap.add_argument("--exchange", default="binance", help="ccxt borsa adı (binance, okx, bybit, kucoin...)")
    ap.add_argument("--symbol", nargs="+", default=["BTC/USDT"])
    ap.add_argument("--timeframe", default="1h")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    for symbol in args.symbol:
        if args.source == "coinmetrics":
            from ototrader.coinmetrics import download_cm

            asset = symbol.split("/")[0].lower()
            print(f"Coin Metrics {asset.upper()} günlük verisi indiriliyor...")
            df = download_cm(asset, args.data_dir)
            print(f"✔ {asset.upper()}: {len(df)} gün  |  {df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d}\n")
            continue
        df = update_csv(args.data_dir, args.exchange, symbol, args.timeframe, args.start)
        n_gaps, missing = check_gaps(df, args.timeframe)
        print(f"✔ {symbol}: {len(df)} mum  |  {df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d %H:%M} UTC"
              f"  |  boşluk: {n_gaps} ({missing} eksik mum)\n")


if __name__ == "__main__":
    main()
