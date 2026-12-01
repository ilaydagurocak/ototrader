"""Phase 2: slow trend strategies, tested on several coins at once.

    python run_trend.py --demo        # synthetic random data (sanity check)
    python run_trend.py               # BTC/USDT + ETH/USDT, daily candles, development period
    python run_trend.py --final       # locked test period — ONCE, at the very end

Candidates and their parameters are fixed in advance (CANDIDATES below) and
are deliberately NOT command-line options. A candidate passes only if it meets
every criterion on EVERY coin.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import pandas as pd
from sklearn.metrics import roc_auc_score

from ototrader.backtest import compute_metrics, run_backtest
from ototrader.data import bars_per_day, bars_per_year, check_gaps, csv_path, load_csv, make_synthetic
from ototrader.features import make_labels
from ototrader.report import BUY_HOLD, append_log, metrics_table, plot_equity
from ototrader.strategies import proba_to_position, sma_cross
from ototrader.trend import apply_band, bars, build_slow_features, donchian, tsmom_ensemble, vol_target
from ototrader.walkforward import walk_forward

# ----------------------------------------------- fixed in advance (30 Nov 2026)
TARGET_VOL = 0.40        # volatility targeting: 40% a year
BAND = 0.10              # rebalance only on moves of 10+ percentage points
ML_HORIZON_DAYS = 7
ML_ENTER, ML_EXIT = 0.55, 0.45
MIN_CHANGES = 10         # slow strategies trade rarely; 10 position changes per coin
MIN_AUC = 0.52
VT_BASELINE = "Al-Tut+VH"
BASELINES = [BUY_HOLD, VT_BASELINE]
CANDIDATES = [
    ("SMA50/200", "50 günlük ortalama 200 günlüğün üstündeyse al"),
    ("Mom-3", "son 20, 60 ve 120 günün kaçında yükselmişse o kadar pozisyon (0, ⅓, ⅔, 1)"),
    ("Mom-3+VH", "Mom-3 + volatilite hedefleme (yıllık %40)"),
    ("Donchian", "son 20 günün zirvesini kırınca al, son 10 günün dibini kırınca sat"),
    ("ML-Rejim", "lojistik regresyon, yavaş özelliklerle 7 gün sonrasının yönünü tahmin eder"),
]
LOG_FILE = "trend_gunlugu.csv"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Ototrader — trend stratejileri (çoklu coin)")
    ap.add_argument("--exchange", default="binance")
    ap.add_argument("--symbols", nargs="+", default=["BTC/USDT", "ETH/USDT"])
    ap.add_argument("--timeframe", default="1d")
    ap.add_argument("--demo", action="store_true", help="sentetik rastgele veriyle çalıştır")
    ap.add_argument("--final", action="store_true", help="kilitli test dönemini değerlendir (bir kez!)")
    ap.add_argument("--holdout-frac", type=float, default=0.2)
    ap.add_argument("--fee", type=float, default=0.001)
    ap.add_argument("--slippage", type=float, default=0.0005)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--noise-check", type=int, default=0, metavar="N",
                    help="adayları N çift rastgele coinde çalıştırıp şans eseri geçme oranını ölç")
    return ap.parse_args()


def noise_check(a, bpd: float, bpy: float, cost: float) -> None:
    """Run every candidate on N pairs of synthetic random coins (no real edge
    exists there) and report how often each one 'passes' anyway."""
    n = a.noise_check
    print(f"\n=== Şans testi: adaylar {n} çift RASTGELE coinde ===")
    print("Bu veride gerçek bir avantaj yok; burada 'geçmek' tamamen şans.\n")
    single = {c: [] for c, _ in CANDIDATES}
    both = {c: [] for c, _ in CANDIDATES}
    edge = {c: [] for c, _ in CANDIDATES}
    for k in range(n):
        print(f"  {k + 1}/{n}", end="\r", flush=True)
        per_coin = []
        for j in range(2):
            df = make_synthetic(int(bpd * 365 * 9), a.timeframe, seed=10_000 + 2 * k + j, start="2017-08-17")
            per_coin.append(evaluate_coin(df, a, bpd, bpy, cost))
        for cand, _ in CANDIDATES:
            oks = []
            for r in per_coin:
                m, bh = r["metrics"][cand], r["metrics"][BUY_HOLD]
                checks = coin_checks(m, bh, r["auc"] if cand == "ML-Rejim" else None)
                oks.append(all(ok for ok, _ in checks))
                edge[cand].append(m["sharpe"] - bh["sharpe"])
            single[cand].extend(oks)
            both[cand].append(all(oks))
    table = pd.DataFrame({
        "Tek coinde şansla geçme": {c: f"%{100 * sum(v) / len(v):.0f}" for c, v in single.items()},
        "İki coinde birden": {c: f"%{100 * sum(v) / len(v):.0f}" for c, v in both.items()},
        "Şansla görülen en iyi %5 Sharpe farkı": {c: f"+{pd.Series(v).quantile(0.95):.2f}"
                                                  for c, v in edge.items()},
    })
    print("\n" + table.to_string())
    print("\nOkuma: gerçek veride bir adayın Al-Tut'a göre Sharpe farkı, son sütundaki değerin "
          "altındaysa\nbu fark rastgele veride de sık görülüyor demektir; şanstan ayırt edilemez.")


def load_coin(a, symbol: str, i: int, bpd: float) -> tuple[pd.DataFrame, str]:
    if a.demo:
        df = make_synthetic(int(bpd * 365 * 9), a.timeframe, seed=a.seed + i, start="2017-08-17")
        return df, f"DEMO-{i + 1}"
    path = csv_path(a.data_dir, a.exchange, symbol, a.timeframe)
    if not os.path.exists(path):
        sys.exit(f"Veri bulunamadı: {path}\nÖnce indir:  python download_data.py --symbol "
                 f"{' '.join(a.symbols)} --timeframe {a.timeframe} --start 2017-08-01")
    df = load_csv(path)
    n_gaps, missing = check_gaps(df, a.timeframe)
    if missing:
        print(f"⚠ {symbol}: {n_gaps} boşluk ({missing} eksik mum).")
    return df, symbol


def evaluate_coin(df: pd.DataFrame, a, bpd: float, bpy: float, cost: float) -> dict:
    holdout_idx = int(len(df) * (1 - a.holdout_frac))
    df_run = df if a.final else df.iloc[:holdout_idx]
    c = df_run["close"]

    # ML regime model, trained walk-forward exactly like phase 1
    X = build_slow_features(df_run, bpd)
    h = bars(ML_HORIZON_DAYS, bpd)
    y, _ = make_labels(c, h, threshold=2 * cost)
    proba = walk_forward(X, y, "logreg", bars(730, bpd), bars(30, bpd), purge=h,
                         start_at=holdout_idx if a.final else 0, seed=a.seed)
    first = proba.first_valid_index()
    if first is None:
        sys.exit("Tahmin üretilemedi: veri çok kısa. Daha eski tarihten indir (--start 2017-08-01).")
    eval_start = df.index[holdout_idx] if a.final else first

    bh = pd.Series(1.0, index=c.index)
    mom = tsmom_ensemble(c, bpd)
    raw = {
        BUY_HOLD: bh,
        VT_BASELINE: vol_target(bh, c, bpd, TARGET_VOL),
        "SMA50/200": sma_cross(c, bars(50, bpd), bars(200, bpd)),
        "Mom-3": mom,
        "Mom-3+VH": vol_target(mom, c, bpd, TARGET_VOL),
        "Donchian": donchian(c, df_run["high"], df_run["low"], bpd),
        "ML-Rejim": proba_to_position(proba, ML_ENTER, ML_EXIT),
    }
    positions = {k: apply_band(v, BAND) for k, v in raw.items()}

    ce = c.loc[eval_start:]
    bts = {k: run_backtest(ce, p.loc[eval_start:], cost) for k, p in positions.items()}
    metrics = {k: compute_metrics(bt, bpy) for k, bt in bts.items()}
    p, t = proba.loc[eval_start:], y.loc[eval_start:]
    mask = p.notna() & t.notna()
    auc = roc_auc_score(t[mask], p[mask]) if t[mask].nunique() == 2 else float("nan")
    return {"ce": ce, "bts": bts, "metrics": metrics, "auc": auc}


def coin_checks(m: dict, bh: dict, auc: float | None) -> list[tuple[bool, str]]:
    checks = [
        (m["total_return"] > 0, f"kâr ({m['total_return'] * 100:+.0f}%)"),
        (m["sharpe"] > bh["sharpe"], f"Sharpe ({m['sharpe']:.2f} vs {bh['sharpe']:.2f})"),
        (m["max_drawdown"] > bh["max_drawdown"],
         f"düşüş ({m['max_drawdown'] * 100:.0f}% vs {bh['max_drawdown'] * 100:.0f}%)"),
        (m["n_changes"] >= MIN_CHANGES, f"değişiklik ({m['n_changes']})"),
    ]
    if auc is not None:
        checks.append((auc > MIN_AUC, f"AUC ({auc:.3f})"))
    return checks


def main() -> None:
    a = parse_args()
    bpd, bpy = bars_per_day(a.timeframe), bars_per_year(a.timeframe)
    cost = a.fee + a.slippage
    if a.noise_check:
        noise_check(a, bpd, bpy, cost)
        return
    mode = "KİLİTLİ TEST" if a.final else "GELİŞTİRME"
    marker = os.path.join(a.results_dir, f".kilitli_test_kullanildi_trend_{a.timeframe}"
                                         f"{'_demo' if a.demo else ''}")
    if a.final and os.path.exists(marker):
        print("⚠⚠ Bu kilitli test dönemi DAHA ÖNCE kullanıldı; sonuçlar artık tarafsız değil.\n")

    print(f"\n=== Ototrader — Trend stratejileri — {mode} ===")
    print(f"Mum: {a.timeframe} | maliyet işlem başına %{cost * 100:.2f} | adaylar önceden sabitlendi:")
    print(f"  {'Al-Tut':10} coin'i al ve bekle (çıta)")
    print(f"  {VT_BASELINE:10} Al-Tut, ama volatilite yükselince pozisyon küçülür (karşılaştırma için)")
    for name, desc in CANDIDATES:
        print(f"  {name:10} {desc}")

    results = {}
    for i, symbol in enumerate(a.symbols):
        df, name = load_coin(a, symbol, i, bpd)
        print(f"\n{name}: model eğitiliyor ve stratejiler test ediliyor...", flush=True)
        results[name] = evaluate_coin(df, a, bpd, bpy, cost)

    for name, r in results.items():
        ce = r["ce"]
        print(f"\n--- {name} | {ce.index[0]:%Y-%m-%d} → {ce.index[-1]:%Y-%m-%d} "
              f"({(ce.index[-1] - ce.index[0]).days} gün) ---")
        print(metrics_table(r["metrics"]).to_string())
        print(f"ML-Rejim yön AUC: {r['auc']:.3f}")

    print("\n--- Başarı kriterleri (aday, HER coinde hepsini geçmeli) ---")
    if a.demo:
        print("(DEMO: veri tamamen rastgele — burada 'GEÇTİ' görünen her aday şans eseri geçmiştir.)")
    passed = []
    for cand, _ in CANDIDATES:
        lines, ok_all = [], True
        for name, r in results.items():
            m, bh, vt = r["metrics"][cand], r["metrics"][BUY_HOLD], r["metrics"][VT_BASELINE]
            checks = coin_checks(m, bh, r["auc"] if cand == "ML-Rejim" else None)
            ok_all &= all(ok for ok, _ in checks)
            marks = "  ".join(f"{'✅' if ok else '❌'} {txt}" for ok, txt in checks)
            lines.append(f"  {name:10} {marks}   | {VT_BASELINE}'ye göre Sharpe "
                         f"{m['sharpe'] - vt['sharpe']:+.2f}")
        print(f"{cand}: {'GEÇTİ' if ok_all else 'henüz değil'}")
        print("\n".join(lines))
        if ok_all:
            passed.append(cand)

    # ---------------------------------------------------------------- save
    run_id = (datetime.now().strftime("%Y%m%d-%H%M%S")
              + f"_trend_{a.timeframe}{'_demo' if a.demo else ''}_{'final' if a.final else 'dev'}")
    out = os.path.join(a.results_dir, run_id)
    os.makedirs(out, exist_ok=True)
    rows = []
    for name, r in results.items():
        tag = name.replace("/", "-")
        pd.DataFrame(r["metrics"]).to_csv(os.path.join(out, f"metrics_{tag}.csv"))
        ce = r["ce"]
        plot_equity(r["bts"], os.path.join(out, f"equity_{tag}.png"),
                    f"{name} {a.timeframe} — {mode} — {ce.index[0]:%Y-%m-%d} → {ce.index[-1]:%Y-%m-%d}")
        for strat, mv in r["metrics"].items():
            rows.append({"zaman": datetime.now().isoformat(timespec="seconds"), "run_id": run_id,
                         "mod": mode, "coin": name, "zaman_dilimi": a.timeframe, "strateji": strat,
                         **{k: round(float(v), 4) for k, v in mv.items()},
                         "auc": round(r["auc"], 4) if strat == "ML-Rejim" else ""})
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump({**vars(a), "target_vol": TARGET_VOL, "band": BAND, "ml_horizon_days": ML_HORIZON_DAYS,
                   "passed": passed}, fh, indent=2, default=str)
    log = append_log(os.path.join(a.results_dir, LOG_FILE), rows)
    if a.final:
        open(marker, "w").close()

    print(f"\nSonuçlar: {out}/  (grafikler: equity_<coin>.png)")
    if not a.final:
        n_dev = log.query("mod == 'GELİŞTİRME'")["run_id"].nunique()
        print(f"Trend aşamasında yapılan geliştirme deneyi sayısı: {n_dev}.")
        if passed and a.demo:
            print("➜ (DEMO) Rastgele veride geçen adaylar şanstır; gerçek veriyle çalıştır.")
        elif passed:
            print(f"➜ Geçen aday(lar): {', '.join(passed)}. Başka bir şey değiştirmeden kilitli testi "
                  f"(--final) BİR KEZ çalıştır.")
        else:
            print("➜ Hiçbir aday iki coinde birden geçemedi. Parametreleri kurcalamak yerine "
                  "neden geçmediğine bakalım.")


if __name__ == "__main__":
    main()
