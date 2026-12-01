"""Ototrader paper-trading bot — VIRTUAL money, real live prices.

    python paper_trader.py init --capital 10000     # open a virtual account (once)
    python paper_trader.py run                      # once a day, after 03:00 Istanbul time (00:00 UTC)
    python paper_trader.py status                   # where are we?
    python paper_trader.py report                   # compare against the backtest of the same days
    python paper_trader.py stop                     # kill switch: sell everything virtually and stop
    python paper_trader.py resume                   # allow trading again

There is deliberately no real-money mode. Real money comes only after the
locked test AND 1–2 months of paper trading that matches the backtest.
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

from ototrader.paper import PaperError, compare_with_backtest, flatten_all, init_state, load_state, run_step


def feed_for(exchange: str):
    from ototrader.livefeed import CcxtFeed

    return CcxtFeed(exchange)


def money(x: float) -> str:
    return f"{x:,.2f} USDT".replace(",", "X").replace(".", ",").replace("X", ".")


def cmd_init(a) -> None:
    init_state(a.dir, a.symbols, a.capital, a.exchange, a.fee + a.slippage)
    print(f"✔ Sanal hesap açıldı: {money(a.capital)}, coinler: {', '.join(a.symbols)} (eşit pay).")
    print("  Her gün 03:00'ten (İstanbul) sonra bir kez çalıştır:  python paper_trader.py run")


def cmd_run(a) -> None:
    state = load_state(a.dir)
    res = run_step(a.dir, feed_for(state["exchange"]), force=a.force)
    if res["status"] == "stopped":
        print("⛔ Bot durdurulmuş (STOP dosyası var). Devam etmek için: python paper_trader.py resume")
        return
    if res["status"] == "already_done":
        print(f"✔ {res['candle']} günü zaten işlendi. Yeni günlük mum 03:00'te (İstanbul) kapanır.")
        return
    print(f"\n=== SANAL İŞLEM — {res['candle']} kapanışı ===")
    for s, d in res["details"].items():
        votes = "  ".join(f"{k.replace('momentum_', 'mom ').replace('breakout_', 'kırılım ')}:"
                          f"{'✓' if v == 1 else '✗' if v == 0 else '?'}" for k, v in d["votes"].items())
        print(f"\n{s}  fiyat {d['price']:,.2f}")
        print(f"  Oylar: {votes}")
        print(f"  Trend sinyali {d['trend_signal']:.0%} × volatilite çarpanı {d['vol_scale']:.2f} "
              f"(yıllık vol %{d['volatility'] * 100:.0f}) → hedef pozisyon %{d['target_exposure'] * 100:.0f}")
        tr = d["trade"]
        if tr:
            print(f"  ➜ {tr['side']} {tr['qty']:.6f} @ {tr['price']:,.2f}  (tutar {money(tr['notional'])}, "
                  f"maliyet {money(tr['fee'])})")
        else:
            print("  ➜ İşlem yok (hedef, mevcut pozisyona 10 puandan yakın)")
        print(f"  Pozisyon şimdi %{d['exposure'] * 100:.0f}, değer {money(d['value'])}")
    cap = res["capital"]
    print(f"\nToplam: {money(res['total'])} ({res['total'] / cap - 1:+.2%})   |   "
          f"Al-Tut olsaydı: {money(res['buy_hold'])} ({res['buy_hold'] / cap - 1:+.2%})")


def cmd_status(a) -> None:
    state = load_state(a.dir)
    path = os.path.join(a.dir, "equity.csv")
    stopped = os.path.exists(os.path.join(a.dir, "STOP"))
    print(f"\nSanal hesap — açılış {state['created'][:10]}, başlangıç {money(state['capital'])}"
          f"{'  ⛔ DURDURULDU' if stopped else ''}")
    if not os.path.exists(path):
        print("Henüz işlenmiş gün yok. Çalıştır:  python paper_trader.py run")
        return
    eq = pd.read_csv(path).drop_duplicates("date", keep="last")
    last = eq.iloc[-1]
    cap = state["capital"]
    days = len(eq)
    peak = eq["model_total"].cummax()
    dd = (eq["model_total"] / peak - 1).min()
    print(f"İşlenen gün: {days} (son: {last['date']})")
    print(f"Model:  {money(last['model_total'])}  ({last['model_total'] / cap - 1:+.2%}, en kötü düşüş {dd:.1%})")
    print(f"Al-Tut: {money(last['buy_hold_total'])}  ({last['buy_hold_total'] / cap - 1:+.2%})")
    for s in state["sleeves"]:
        print(f"  {s}: pozisyon %{last[f'{s}_exposure'] * 100:.0f}, değer {money(last[f'{s}_value'])}")
    tpath = os.path.join(a.dir, "trades.csv")
    if os.path.exists(tpath):
        print(f"Toplam sanal işlem: {len(pd.read_csv(tpath))}")
    if days < 30:
        print(f"Not: {days} gün çok kısa; anlamlı bir karşılaştırma için en az 1–2 ay gerekiyor.")


def cmd_report(a) -> None:
    state = load_state(a.dir)
    feed = feed_for(state["exchange"])
    closes = {s: feed.daily_closes(s, 990) for s in state["sleeves"]}
    cmp = compare_with_backtest(a.dir, closes)
    print("\nSanal işlem ile aynı günlerin backtest'i:\n")
    print(cmp.tail(15).round(2).to_string())
    print(f"\nGün sayısı {len(cmp)} | son fark %{cmp['fark_%'].iloc[-1]:+.2f} | "
          f"ortalama mutlak fark %{cmp['fark_%'].abs().mean():.2f}")
    print("Fark %1–2 civarında kalıyorsa bot backtest'teki gibi davranıyor demektir. Büyük ve büyüyen bir fark,\n"
          "kaçırılan günleri (bilgisayar kapalıyken) ya da backtest'in gerçeği iyi yansıtmadığını gösterir.")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(cmp.index, cmp["sanal"], label="Sanal işlem")
    ax.plot(cmp.index, cmp["backtest"], label="Backtest (aynı günler)", ls="--")
    ax.legend(frameon=False)
    ax.set_ylabel("USDT")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(a.dir, "karsilastirma.png")
    fig.savefig(out, dpi=130)
    print(f"Grafik: {out}")


def cmd_stop(a) -> None:
    state = load_state(a.dir)
    trades = flatten_all(a.dir, feed_for(state["exchange"]))
    print(f"⛔ Durduruldu. {len(trades)} sanal satış yapıldı, bot artık işlem yapmayacak.")


def cmd_resume(a) -> None:
    p = os.path.join(a.dir, "STOP")
    if os.path.exists(p):
        os.remove(p)
    print("✔ Bot yeniden işlem yapabilir. Sonraki 'run' modelin hedefine göre pozisyon alır.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ototrader sanal işlem botu (gerçek para YOK)")
    ap.add_argument("--dir", default="paper", help="sanal hesap klasörü")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="sanal hesap aç")
    p.add_argument("--capital", type=float, default=10_000)
    p.add_argument("--symbols", nargs="+", default=["BTC/USDT", "ETH/USDT"])
    p.add_argument("--exchange", default="binance")
    p.add_argument("--fee", type=float, default=0.001)
    p.add_argument("--slippage", type=float, default=0.0005)
    p = sub.add_parser("run", help="son günlük mumu işle")
    p.add_argument("--force", action="store_true", help="aynı gün için yeniden çalıştır")
    sub.add_parser("status", help="durum")
    sub.add_parser("report", help="backtest ile karşılaştır")
    sub.add_parser("stop", help="her şeyi sat ve durdur")
    sub.add_parser("resume", help="yeniden başlat")
    a = ap.parse_args()
    try:
        {"init": cmd_init, "run": cmd_run, "status": cmd_status, "report": cmd_report,
         "stop": cmd_stop, "resume": cmd_resume}[a.cmd](a)
    except PaperError as e:
        sys.exit(f"⚠ {e}")


if __name__ == "__main__":
    main()
