"""Full validation of the Ototrader model (ototrader/model.py).

    python validate_model.py                          # Binance BTC+ETH daily, development period (< 2025-01-01)
    python validate_model.py --source coinmetrics     # same, with longer history (BTC since 2014)
    python validate_model.py --extra LTC/USDT XRP/USDT ADA/USDT DOGE/USDT   # + robustness on more coins
    python validate_model.py --final                  # locked period 2025-01-01 → today — ONCE

Writes a full HTML report to results/<run>/rapor.html.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ototrader import htmlreport  # noqa: E402
from ototrader.coinmetrics import cm_path, load_cm  # noqa: E402
from ototrader.data import csv_path, load_csv  # noqa: E402
from ototrader.model import DEFAULT, LOCK_DATE, ModelConfig, target_exposure  # noqa: E402
from ototrader.portfolio import buy_and_hold, simulate  # noqa: E402
from ototrader.report import append_log, plot_equity  # noqa: E402
from ototrader.validation import deflated_sharpe, sharpe_diff_test, summary, yearly_returns  # noqa: E402

# ------------------------------------------ pass criteria, fixed 1 Dec 2026
P_MAX = 0.05            # bootstrap p-value for "model Sharpe > buy & hold"
DSR_MIN = 0.95          # deflated Sharpe probability (100 trials, Sharpe std 0.5)
SENS_MIN = 0.80         # share of sensitivity variants that must beat buy & hold
N_TRIALS = 100          # generous count of everything tried in phases 1–3
WARMUP_DAYS = 200

ROWS = [("total_return", "Toplam getiri", "{:+.0%}"), ("cagr", "Yıllık getiri (CAGR)", "{:+.1%}"),
        ("sharpe", "Sharpe oranı", "{:.2f}"), ("max_drawdown", "Maks. düşüş", "{:.1%}"),
        ("volatility", "Yıllık volatilite", "{:.1%}"), ("calmar", "Calmar (getiri/düşüş)", "{:.2f}"),
        ("n_trades", "İşlem sayısı", "{:.0f}"), ("fee_drag", "Yıllık maliyet yükü", "{:.2%}")]


def fmt_table(metrics: dict[str, dict]) -> pd.DataFrame:
    data = {}
    for name, m in metrics.items():
        data[name] = [f.format(m[k]) if k in m and pd.notna(m[k]) else "—" for k, _, f in ROWS]
    return pd.DataFrame(data, index=[label for _, label, _ in ROWS])


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Ototrader modelinin tam doğrulaması")
    ap.add_argument("--source", choices=["binance", "coinmetrics"], default="binance")
    ap.add_argument("--symbols", nargs="+", default=["BTC/USDT", "ETH/USDT"])
    ap.add_argument("--extra", nargs="*", default=[], help="sağlamlık için ek coinler (portföye girmez)")
    ap.add_argument("--start", default="2014-01-01", help="verinin kullanılacağı ilk tarih")
    ap.add_argument("--final", action="store_true", help=f"kilitli dönemi ({LOCK_DATE} sonrası) değerlendir — BİR KEZ")
    ap.add_argument("--capital", type=float, default=10_000)
    ap.add_argument("--fee", type=float, default=0.001)
    ap.add_argument("--slippage", type=float, default=0.0005)
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap tekrar sayısı")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--results-dir", default="results")
    return ap.parse_args()


def load_close(a, symbol: str) -> pd.Series:
    if a.source == "binance":
        path = csv_path(a.data_dir, "binance", symbol, "1d")
        hint = f"python download_data.py --symbol {symbol} --timeframe 1d --start 2017-08-01"
        if not os.path.exists(path):
            sys.exit(f"Veri yok: {path}\nÖnce indir:  {hint}")
        close = load_csv(path)["close"]
    else:
        asset = symbol.split("/")[0].lower()
        if not os.path.exists(cm_path(a.data_dir, asset)):
            sys.exit(f"Veri yok: {cm_path(a.data_dir, asset)}\n"
                     f"Önce indir:  python download_data.py --source coinmetrics --symbol {symbol}")
        close = load_cm(a.data_dir, asset)["close"]
    close = close[close.index >= pd.Timestamp(a.start, tz="UTC")]
    if not a.final:  # development: the locked period is never even loaded
        close = close[close.index < pd.Timestamp(LOCK_DATE, tz="UTC")]
    return close.dropna()


def period_bounds(closes: dict[str, pd.Series], final: bool):
    common = max(c.index[0] for c in closes.values())
    if final:
        return pd.Timestamp(LOCK_DATE, tz="UTC"), None
    return common + pd.Timedelta(days=WARMUP_DAYS), pd.Timestamp(LOCK_DATE, tz="UTC")


def run_model(closes, cost, a, cfg: ModelConfig = DEFAULT, lag: int = 0, start=None, end=None):
    targets = {s: target_exposure(c, cfg) for s, c in closes.items()}
    return simulate(closes, targets, cost, cfg.band, capital=a.capital, start=start, end=end, lag=lag)


def main() -> None:
    a = parse_args()
    cost = a.fee + a.slippage
    mode = "KİLİTLİ TEST" if a.final else "GELİŞTİRME"
    tag = f"{a.source}{'_final' if a.final else '_dev'}"
    marker = os.path.join(a.results_dir, f".kilitli_test_kullanildi_model_{a.source}")
    if a.final and os.path.exists(marker):
        print("⚠⚠ Kilitli test bu veri kaynağıyla DAHA ÖNCE çalıştırıldı; sonuçlar artık tarafsız değil.\n")

    closes = {s: load_close(a, s) for s in a.symbols}
    start, end = period_bounds(closes, a.final)
    model = run_model(closes, cost, a, start=start, end=end)
    bench = buy_and_hold(closes, cost, capital=a.capital, start=start, end=end)
    eq_m, eq_b = model.equity, bench.equity
    first, last = eq_m.index[0], eq_m.index[-1]
    days = (last - first).days

    out = os.path.join(a.results_dir, datetime.now().strftime("%Y%m%d-%H%M%S") + f"_model_{tag}")
    os.makedirs(out, exist_ok=True)
    print(f"\n=== Ototrader modeli — tam doğrulama — {mode} ===")
    print(f"Veri: {a.source} | {', '.join(a.symbols)} | {first:%Y-%m-%d} → {last:%Y-%m-%d} ({days} gün, "
          f"{days / 365:.1f} yıl) | maliyet işlem başına %{cost * 100:.2f}")

    # 1) portfolio --------------------------------------------------------------
    m_port = summary(eq_m["total"], model.trades)
    b_port = summary(eq_b["total"], bench.trades)
    t_port = fmt_table({"Model (portföy)": m_port, "Al-Tut (portföy)": b_port})
    print("\n[1] Portföy (coin başına eşit sermaye)\n" + t_port.to_string())

    # 2) per coin ----------------------------------------------------------------
    per_coin, coin_ok = {}, {}
    for s in a.symbols:
        tr_m = model.trades[model.trades["symbol"] == s] if len(model.trades) else model.trades
        mm, bb = summary(eq_m[s], tr_m), summary(eq_b[s])
        per_coin[f"Model {s}"], per_coin[f"Al-Tut {s}"] = mm, bb
        coin_ok[s] = mm["sharpe"] > bb["sharpe"]
    t_coin = fmt_table(per_coin)
    print("\n[2] Coin bazında\n" + t_coin.to_string())

    # 3) years -------------------------------------------------------------------
    yr = yearly_returns({"Model": eq_m["total"], "Al-Tut": eq_b["total"]})
    t_year = yr.map(lambda v: f"{v:+.0%}")
    print("\n[3] Yıllık getiri\n" + t_year.to_string())

    # 4) statistics -------------------------------------------------------------
    r_m, r_b = model.returns, bench.returns
    boot = sharpe_diff_test(r_m, r_b, n_boot=a.boot)
    dsr = {sd: deflated_sharpe(r_m, N_TRIALS, sd) for sd in (0.25, 0.5, 1.0)}
    print(f"\n[4] İstatistik\n  Sharpe farkı (model − Al-Tut): {boot['diff']:+.2f}  "
          f"%95 güven aralığı [{boot['ci_low']:+.2f}, {boot['ci_high']:+.2f}]  p = {boot['p_value']:.3f}")
    for sd, d in dsr.items():
        print(f"  Deflated Sharpe ({N_TRIALS} deneme, deneme Sharpe std {sd}): şansla beklenen en iyi "
              f"Sharpe {d['sr0']:.2f} → gerçek olma olasılığı {d['probability']:.1%}")

    # 5) stress ------------------------------------------------------------------
    stress_runs = {"Normal": (0, 1.0), "1 gün gecikme": (1, 1.0), "2 gün gecikme": (2, 1.0),
                   "2× maliyet": (0, 2.0), "3× maliyet": (0, 3.0)}
    stress = {}
    for name, (lag, k) in stress_runs.items():
        sim = run_model(closes, cost * k, a, lag=lag, start=start, end=end)
        bh = buy_and_hold(closes, cost * k, capital=a.capital, start=start, end=end)
        sm, sb = summary(sim.equity["total"], sim.trades), summary(bh.equity["total"])
        stress[name] = {"Model Sharpe": f"{sm['sharpe']:.2f}", "Al-Tut Sharpe": f"{sb['sharpe']:.2f}",
                        "Model maks. düşüş": f"{sm['max_drawdown']:.1%}", "Model CAGR": f"{sm['cagr']:+.1%}",
                        "_ok": sm["sharpe"] > sb["sharpe"], "_dd_ok": sm["max_drawdown"] > sb["max_drawdown"]}
    t_stress = pd.DataFrame(stress).T
    print("\n[5] Stres testleri\n" + t_stress.drop(columns=["_ok", "_dd_ok"]).to_string())

    # 6) sensitivity --------------------------------------------------------------
    variants = {"Bakış süreleri ×0.5": DEFAULT.scaled(0.5), "Bakış süreleri ×0.75": DEFAULT.scaled(0.75),
                "Bakış süreleri ×1.5": DEFAULT.scaled(1.5), "Bakış süreleri ×2": DEFAULT.scaled(2.0),
                "Hedef volatilite %30": ModelConfig(target_vol=0.30),
                "Hedef volatilite %60": ModelConfig(target_vol=0.60),
                "Volatilite hedefleme yok": ModelConfig(target_vol=10.0),
                "Bant %5": ModelConfig(band=0.05), "Bant %20": ModelConfig(band=0.20),
                "Volatilite penceresi 20 gün": ModelConfig(vol_window=20),
                "Volatilite penceresi 60 gün": ModelConfig(vol_window=60),
                "Sadece momentum oyları": ModelConfig(channels=()),
                "Sadece kırılım oyları": ModelConfig(mom_lookbacks=())}
    sens = {}
    for name, cfg in variants.items():
        sim = run_model(closes, cost, a, cfg=cfg, start=start, end=end)
        sm = summary(sim.equity["total"], sim.trades)
        sens[name] = sm
    bh_sharpe = b_port["sharpe"]
    share = np.mean([m["sharpe"] > bh_sharpe for m in sens.values()])
    t_sens = pd.DataFrame({k: {"Sharpe": f"{m['sharpe']:.2f}", "Maks. düşüş": f"{m['max_drawdown']:.1%}",
                               "CAGR": f"{m['cagr']:+.1%}",
                               "Al-Tut'u geçiyor": "✅" if m["sharpe"] > bh_sharpe else "❌"}
                           for k, m in sens.items()}).T
    print(f"\n[6] Hassasiyet (Al-Tut Sharpe {bh_sharpe:.2f}; model {m_port['sharpe']:.2f})\n" + t_sens.to_string())
    print(f"  Varyantların %{share * 100:.0f}'i Al-Tut'u geçiyor.")

    # 7) extra coins ---------------------------------------------------------------
    t_extra = None
    if a.extra:
        rows = {}
        for s in a.extra:
            c = {s: load_close(a, s)}
            st, en = period_bounds(c, a.final)
            sm = run_model(c, cost, a, start=st, end=en)
            sb = buy_and_hold(c, cost, capital=a.capital, start=st, end=en)
            mm, bb = summary(sm.equity["total"]), summary(sb.equity["total"])
            rows[s] = {"Başlangıç": f"{sm.equity.index[0]:%Y-%m}", "Model Sharpe": f"{mm['sharpe']:.2f}",
                       "Al-Tut Sharpe": f"{bb['sharpe']:.2f}", "Model düşüş": f"{mm['max_drawdown']:.0%}",
                       "Al-Tut düşüş": f"{bb['max_drawdown']:.0%}",
                       "Sharpe daha iyi": "✅" if mm["sharpe"] > bb["sharpe"] else "❌",
                       "Düşüş daha iyi": "✅" if mm["max_drawdown"] > bb["max_drawdown"] else "❌"}
        t_extra = pd.DataFrame(rows).T
        print("\n[7] Ek coinler (portföye girmez, sadece sağlamlık için)\n" + t_extra.to_string())

    # 8) verdict -----------------------------------------------------------------
    if not a.final:
        checks = [
            (m_port["sharpe"] > b_port["sharpe"] and boot["p_value"] < P_MAX,
             f"Portföy Sharpe'ı Al-Tut'tan yüksek ve şans değil (p = {boot['p_value']:.3f} < {P_MAX})"),
            (m_port["max_drawdown"] > b_port["max_drawdown"],
             f"Portföy maks. düşüşü Al-Tut'tan küçük ({m_port['max_drawdown']:.0%} vs {b_port['max_drawdown']:.0%})"),
            (all(coin_ok.values()), "Her coinde ayrı ayrı Sharpe Al-Tut'tan yüksek"),
            (stress["1 gün gecikme"]["_ok"] and stress["2× maliyet"]["_ok"],
             "1 gün gecikmede ve 2× maliyette de Al-Tut'u geçiyor"),
            (dsr[0.5]["probability"] >= DSR_MIN,
             f"Deflated Sharpe ≥ {DSR_MIN:.0%} ({N_TRIALS} deneme hesaba katıldığında: {dsr[0.5]['probability']:.1%})"),
            (share >= SENS_MIN, f"Parametre değişikliklerinin ≥ %{SENS_MIN * 100:.0f}'inde Al-Tut'u geçiyor "
                                f"(%{share * 100:.0f})"),
        ]
        ok_text, fail_text = "SANAL İŞLEME HAZIR — sıradaki adım: kilitli test (--final), bir kez", "HENÜZ DEĞİL"
    else:
        checks = [
            (m_port["max_drawdown"] > b_port["max_drawdown"],
             f"Portföy maks. düşüşü Al-Tut'tan küçük ({m_port['max_drawdown']:.0%} vs {b_port['max_drawdown']:.0%})"),
            (boot["ci_high"] > 0, "Model, Al-Tut'tan anlamlı derecede kötü değil (Sharpe farkı güven aralığının üstü > 0)"),
            (stress["1 gün gecikme"]["_dd_ok"], "1 gün gecikmede de düşüş Al-Tut'tan küçük"),
        ]
        ok_text = "KİLİTLİ TESTİ GEÇTİ — sıradaki adım: 1–2 ay sanal işlem (paper_trader.py)"
        fail_text = "KİLİTLİ TESTİ GEÇEMEDİ — geliştirme dönemindeki sonuç bu dönemde tekrarlanmadı"
    passed = all(ok for ok, _ in checks)
    print("\n[8] Karar")
    for ok, text in checks:
        print(f"  {'✅' if ok else '❌'} {text}")
    print(f"  ➜ {ok_text if passed else fail_text}")

    # ---------------------------------------------------------------- charts
    norm = lambda s: pd.DataFrame({"equity": s / s.iloc[0]})  # noqa: E731
    curves = {"Al-Tut": norm(eq_b["total"]), "Model (portföy)": norm(eq_m["total"])}
    for s in a.symbols:
        curves[f"Model — {s.split('/')[0]}"] = norm(eq_m[s])
    plot_equity(curves, os.path.join(out, "sermaye.png"),
                f"Ototrader modeli — {mode} — {first:%Y-%m-%d} → {last:%Y-%m-%d}")

    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(yr))
    ax.bar(x - 0.2, yr["Model"] * 100, 0.4, label="Model", color="#1f77b4")
    ax.bar(x + 0.2, yr["Al-Tut"] * 100, 0.4, label="Al-Tut", color="#b0b0b0")
    ax.set_xticks(x, yr.index)
    ax.set_yscale("symlog", linthresh=100)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+,.0f}%".replace(",", ".")))
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("Yıllık getiri (%)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "yillik.png"), dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(len(a.symbols), 1, figsize=(11, 2.6 * len(a.symbols)), sharex=True, squeeze=False)
    for ax, s in zip(axes[:, 0], a.symbols):
        px = closes[s].loc[first:last]
        ax.plot(px.index, px, color="#444", lw=1)
        ax.set_yscale("log")
        ax.set_ylabel(s.split("/")[0])
        ax2 = ax.twinx()
        ax2.fill_between(model.exposure.index, model.exposure[s], step="post", alpha=0.25, color="#1f77b4")
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("Pozisyon")
        ax.spines[["top"]].set_visible(False)
    axes[0, 0].set_title("Fiyat (çizgi) ve modelin pozisyonu (mavi alan, 0–1)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "pozisyon.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    names = list(sens)
    vals = [sens[n]["sharpe"] for n in names]
    ax.barh(names, vals, color=["#2a9d8f" if v > bh_sharpe else "#e76f51" for v in vals])
    ax.axvline(bh_sharpe, color="#555", ls="--", label=f"Al-Tut {bh_sharpe:.2f}")
    ax.axvline(m_port["sharpe"], color="#1f77b4", ls=":", label=f"Model {m_port['sharpe']:.2f}")
    ax.invert_yaxis()
    ax.set_xlabel("Sharpe oranı")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "hassasiyet.png"), dpi=130)
    plt.close(fig)

    # ---------------------------------------------------------------- report
    verdict_html = (f"<div class='verdict {'pass' if passed else 'fail'}'>{ok_text if passed else fail_text}</div>"
                    "<ul class='checks'>" + "".join(f"<li>{'✅' if ok else '❌'} {t}</li>" for ok, t in checks)
                    + "</ul>")
    stat_html = (f"<p>Sharpe farkı (model − Al-Tut): <b>{boot['diff']:+.2f}</b>, %95 güven aralığı "
                 f"[{boot['ci_low']:+.2f}, {boot['ci_high']:+.2f}], p = {boot['p_value']:.3f}. "
                 f"Getiriler {a.boot} kez, günlerin birbirine bağlılığını koruyan bloklarla yeniden örneklendi; "
                 f"p, modelin daha iyi <i>olmadığı</i> örneklemlerin oranıdır.</p>"
                 "<p>Deflated Sharpe: bugüne kadar denenen her şey (≈" + str(N_TRIALS) + " deneme) hesaba "
                 "katıldığında, en iyisinin şans eseri ne kadar iyi görünebileceği:</p>")
    t_dsr = pd.DataFrame({f"Deneme Sharpe std {sd}": {"Şansla beklenen en iyi Sharpe": f"{d['sr0']:.2f}",
                                                     "Modelin Sharpe'ı": f"{d['sharpe']:.2f}",
                                                     "Gerçek olma olasılığı": f"{d['probability']:.1%}"}
                          for sd, d in dsr.items()})
    sections = [
        ("Karar", [verdict_html]),
        ("Model nasıl çalışıyor", [
            "<p>Her gün kapanışta 7 basit trend oyu sayılır: fiyat 10, 20, 40, 80 ve 160 gün önceki seviyesinin "
            "üstünde mi, ve klasik 20/10 ile 55/20 günlük kırılım kanalları yükselişte mi. Pozisyon, 'evet' "
            "diyen oyların oranıdır. Coin'in son 30 günlük volatilitesi yıllık %40'ı aşarsa pozisyon orantılı "
            "küçülür. Pozisyon ancak hedef 10 puandan fazla değiştiğinde güncellenir. Spot, kaldıraç yok, "
            "her coin eşit sermayeyle başlar.</p>"]),
        ("Portföy", [t_port, ("img", os.path.join(out, "sermaye.png"))]),
        ("Coin bazında", [t_coin, ("img", os.path.join(out, "pozisyon.png"))]),
        ("Yıllık getiri", [t_year, ("img", os.path.join(out, "yillik.png"))]),
        ("Şans mı, gerçek mi?", [stat_html, t_dsr]),
        ("Stres testleri", ["<p>İşlemler gecikirse ya da maliyet beklenenden yüksek çıkarsa ne olur?</p>",
                            t_stress.drop(columns=["_ok", "_dd_ok"])]),
        ("Hassasiyet", [f"<p>Parametreler değişince sonuç çöküyor mu? Varyantların %{share * 100:.0f}'i "
                        f"Al-Tut'u geçiyor.</p>", t_sens, ("img", os.path.join(out, "hassasiyet.png"))]),
    ]
    if t_extra is not None:
        sections.append(("Ek coinler", ["<p>Model bu coinlerde geliştirilmedi; sadece sağlamlık için.</p>",
                                        t_extra]))
    htmlreport.build(os.path.join(out, "rapor.html"), f"Ototrader — Model Doğrulama Raporu ({mode})",
                     f"{a.source} · {', '.join(a.symbols)} · {first:%Y-%m-%d} → {last:%Y-%m-%d} · "
                     f"oluşturuldu {datetime.now():%Y-%m-%d %H:%M}", sections)

    eq_out = pd.DataFrame({"model": eq_m["total"], "al_tut": eq_b["total"]})
    eq_out.to_csv(os.path.join(out, "gunluk_sermaye.csv"))
    model.trades.to_csv(os.path.join(out, "islemler.csv"), index=False)
    with open(os.path.join(out, "ozet.json"), "w") as fh:
        json.dump({"mode": mode, "source": a.source, "symbols": a.symbols, "start": str(first), "end": str(last),
                   "model": m_port, "buy_hold": b_port, "bootstrap": boot,
                   "deflated_sharpe": {str(k): v for k, v in dsr.items()}, "sensitivity_share": share,
                   "passed": passed, "config": DEFAULT.as_dict()}, fh, indent=2, default=str)
    append_log(os.path.join(a.results_dir, "model_gunlugu.csv"), [{
        "zaman": datetime.now().isoformat(timespec="seconds"), "mod": mode, "kaynak": a.source,
        "coinler": " ".join(a.symbols), "baslangic": f"{first:%Y-%m-%d}", "bitis": f"{last:%Y-%m-%d}",
        "model_sharpe": round(m_port["sharpe"], 3), "al_tut_sharpe": round(b_port["sharpe"], 3),
        "model_dd": round(m_port["max_drawdown"], 3), "al_tut_dd": round(b_port["max_drawdown"], 3),
        "p": round(boot["p_value"], 4), "dsr": round(dsr[0.5]["probability"], 4), "gecti": passed}])
    if a.final:
        open(marker, "w").close()
    print(f"\nRapor: {out}/rapor.html")


if __name__ == "__main__":
    main()
