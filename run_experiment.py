"""Run one experiment: train models walk-forward, backtest them with costs,
compare against baselines, and check the success criteria.

    python run_experiment.py --demo                 # synthetic random data (sanity check)
    python run_experiment.py                        # BTC/USDT 1h, development period
    python run_experiment.py --symbol ETH/USDT --timeframe 4h
    python run_experiment.py --final                # locked test period — run ONCE at the very end
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ototrader.backtest import compute_metrics, run_backtest
from ototrader.data import (bars_per_day, bars_per_year, check_gaps, csv_path, load_csv,
                            make_synthetic, timeframe_minutes)
from ototrader.features import build_features, make_labels
from ototrader.report import BUY_HOLD, append_log, checklist, metrics_table, plot_equity
from ototrader.strategies import buy_and_hold, proba_to_position, sma_cross
from ototrader.walkforward import MODEL_NAMES, walk_forward

LOG_FILE = "deney_gunlugu.csv"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Ototrader model deneyi (walk-forward backtest)")
    ap.add_argument("--exchange", default="binance")
    ap.add_argument("--symbol", default="BTC/USDT")
    ap.add_argument("--timeframe", default="1h")
    ap.add_argument("--models", default="logreg,gbm", help="virgülle: logreg,gbm")
    ap.add_argument("--demo", action="store_true", help="sentetik rastgele veriyle çalıştır")
    ap.add_argument("--final", action="store_true", help="kilitli test dönemini değerlendir (bir kez!)")
    ap.add_argument("--holdout-frac", type=float, default=0.2, help="verinin sonundaki kilitli test payı")
    ap.add_argument("--fee", type=float, default=0.001, help="işlem başına komisyon (0.001 = %%0.1)")
    ap.add_argument("--slippage", type=float, default=0.0005, help="işlem başına kayma tahmini")
    ap.add_argument("--horizon", type=int, default=4, help="kaç mum sonrası tahmin edilsin")
    ap.add_argument("--train-days", type=int, default=730, help="eğitim penceresi (gün)")
    ap.add_argument("--test-days", type=int, default=30, help="modeli kaç günde bir yeniden eğit")
    ap.add_argument("--enter", type=float, default=0.55, help="P(yükseliş) bu değeri geçince al")
    ap.add_argument("--exit", type=float, default=0.50, help="P(yükseliş) bunun altına inince sat")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    a = parse_args()
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    bpd, bpy = bars_per_day(a.timeframe), bars_per_year(a.timeframe)
    cost = a.fee + a.slippage

    # ---------------------------------------------------------------- data
    if a.demo:
        df = make_synthetic(n_bars=int(bpd * 365 * 6), timeframe=a.timeframe, seed=a.seed)
        source, tag = "SENTETİK rastgele veri (model burada kazanmamalı)", "DEMO"
    else:
        path = csv_path(a.data_dir, a.exchange, a.symbol, a.timeframe)
        if not os.path.exists(path):
            sys.exit(f"Veri bulunamadı: {path}\nÖnce indir:  python download_data.py "
                     f"--exchange {a.exchange} --symbol {a.symbol} --timeframe {a.timeframe}")
        df = load_csv(path)
        n_gaps, missing = check_gaps(df, a.timeframe)
        if missing:
            print(f"⚠ Veride {n_gaps} boşluk var ({missing} eksik mum). Az ise sorun değil.")
        source, tag = f"{a.exchange} {a.symbol} {a.timeframe}", a.symbol.replace("/", "-")

    holdout_idx = int(len(df) * (1 - a.holdout_frac))
    holdout_ts = df.index[holdout_idx]
    marker = os.path.join(a.results_dir, f".kilitli_test_kullanildi_{tag}_{a.timeframe}")

    if a.final:
        if os.path.exists(marker):
            print("⚠⚠ Bu kilitli test dönemi DAHA ÖNCE kullanıldı. Bu sonuçlar artık tarafsız değil;\n"
                  "    gerçek bir sınav için yeni veri (ör. canlı sanal işlem) gerekiyor.\n")
        df_run, start_at, mode = df, holdout_idx, "KİLİTLİ TEST"
    else:
        df_run, start_at, mode = df.iloc[:holdout_idx], 0, "GELİŞTİRME"

    # ---------------------------------------------------- features & labels
    X = build_features(df_run, timeframe_minutes(a.timeframe))
    y, _ = make_labels(df_run["close"], a.horizon, threshold=2 * cost)
    train_bars, test_bars = int(a.train_days * bpd), int(a.test_days * bpd)

    print(f"\n=== Ototrader deneyi — {mode} ===")
    print(f"Veri: {source}")
    print(f"Eğitim penceresi {a.train_days} gün, her {a.test_days} günde yeniden eğitim, "
          f"tahmin ufku {a.horizon} mum, maliyet işlem başına %{cost*100:.2f}")

    probas: dict[str, pd.Series] = {}
    for m in models:
        print(f"  {MODEL_NAMES[m]} eğitiliyor (walk-forward)...", flush=True)
        probas[m] = walk_forward(X, y, m, train_bars, test_bars, purge=a.horizon,
                                 start_at=start_at, seed=a.seed)

    first_pred = min((p.first_valid_index() for p in probas.values()
                      if p.first_valid_index() is not None), default=None)
    if first_pred is None:
        sys.exit("Tahmin üretilemedi: veri, eğitim penceresi için çok kısa. "
                 "--train-days değerini düşür veya daha eski tarihten veri indir.")
    eval_start = holdout_ts if a.final else first_pred

    # ------------------------------------------------------------ backtest
    close = df_run["close"]
    positions = {BUY_HOLD: buy_and_hold(close), "SMA 50/200": sma_cross(close)}
    for m in models:
        positions[MODEL_NAMES[m]] = proba_to_position(probas[m], a.enter, a.exit)

    ce = close.loc[eval_start:]
    bts = {k: run_backtest(ce, pos.loc[eval_start:], cost) for k, pos in positions.items()}
    metrics = {k: compute_metrics(bt, bpy) for k, bt in bts.items()}

    aucs = {}
    for m in models:
        p, t = probas[m].loc[eval_start:], y.loc[eval_start:]
        mask = p.notna() & t.notna()
        aucs[m] = roc_auc_score(t[mask], p[mask]) if t[mask].nunique() == 2 else float("nan")

    days = (ce.index[-1] - ce.index[0]).days
    print(f"\nTest dönemi: {ce.index[0]:%Y-%m-%d} → {ce.index[-1]:%Y-%m-%d} ({days} gün, "
          f"modelin hiç görmediği veri)")
    print(f"Etiket: {a.horizon} mum sonraki yön (±%{2*cost*100:.2f} altındaki hareketler sayılmaz); "
          f"bu dönemde yükselişlerin payı %{y.loc[eval_start:].mean()*100:.1f}\n")
    print(metrics_table(metrics).to_string())

    print("\n--- Başarı kriterleri ---")
    any_pass = False
    for m in models:
        name = MODEL_NAMES[m]
        ok, lines = checklist(name, metrics[name], metrics[BUY_HOLD], aucs[m])
        any_pass |= ok
        print(f"{name}: {'GEÇTİ' if ok else 'henüz değil'}")
        print("\n".join(lines))

    # ---------------------------------------------------------------- save
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{tag}_{a.timeframe}_{'final' if a.final else 'dev'}"
    out = os.path.join(a.results_dir, run_id)
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(metrics).to_csv(os.path.join(out, "metrics.csv"))
    pd.DataFrame({MODEL_NAMES[m]: probas[m].loc[eval_start:] for m in models}
                 ).assign(close=ce).to_csv(os.path.join(out, "predictions.csv"))
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump({**vars(a), "eval_start": str(eval_start), "aucs": aucs}, fh, indent=2, default=str)
    plot_equity(bts, os.path.join(out, "equity.png"),
                f"{source} — {mode} — {ce.index[0]:%Y-%m-%d} → {ce.index[-1]:%Y-%m-%d}")

    log_path = os.path.join(a.results_dir, LOG_FILE)
    auc_by_name = {MODEL_NAMES[m]: round(aucs[m], 4) for m in models}
    rows = [{"zaman": datetime.now().isoformat(timespec="seconds"), "run_id": run_id, "mod": mode,
             "veri": source, "strateji": k, **{kk: round(float(v), 4) for kk, v in mv.items()},
             "auc": auc_by_name.get(k, ""), "horizon": a.horizon, "enter": a.enter, "exit": a.exit}
            for k, mv in metrics.items()]
    log = append_log(log_path, rows)
    n_dev = log.query("mod == 'GELİŞTİRME' and veri == @source")["run_id"].nunique()

    if a.final:
        open(marker, "w").close()
    print(f"\nSonuçlar: {out}/  (grafik: equity.png)")
    if not a.final:
        print(f"Bu veri için yapılan geliştirme deneyi sayısı: {n_dev}. Deneme sayısı arttıkça "
              f"iyi bir sonucun şans eseri çıkma ihtimali de artar.")
        if any_pass:
            print("➜ Umut verici. Sıradaki adım: başka coin ve zaman diliminde de geçiyor mu bak; "
                  "sonra kilitli testi (--final) BİR KEZ çalıştır.")


if __name__ == "__main__":
    main()
