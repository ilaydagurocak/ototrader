"""Signal diagnostics: is the model's edge big enough to pay for trading costs?

Splits a finished experiment's out-of-sample predictions into 10 buckets by
model confidence and shows the average price move that followed each bucket.
If even the most confident bucket doesn't beat the round-trip cost, no entry
threshold can make the model profitable — we need a better model, not tuning.

    python analyze_signal.py results/<experiment-folder>
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.exit("Kullanım: python analyze_signal.py results/<deney-klasörü>")
    folder = sys.argv[1]
    with open(os.path.join(folder, "config.json")) as fh:
        cfg = json.load(fh)
    pred = pd.read_csv(os.path.join(folder, "predictions.csv"), index_col=0)
    horizon = int(cfg["horizon"])
    round_trip = 2 * (float(cfg["fee"]) + float(cfg["slippage"]))

    fwd = pred["close"].shift(-horizon) / pred["close"] - 1
    models = [c for c in pred.columns if c != "close"]
    market = fwd.mean()

    print(f"\nDeney: {os.path.basename(os.path.normpath(folder))}")
    print(f"Tahmin ufku {horizon} mum | bir alım-satımın maliyeti %{round_trip*100:.2f} | "
          f"piyasanın ortalama {horizon} mumluk hareketi %{market*100:+.3f}\n")

    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4.2), squeeze=False)
    for ax, m in zip(axes[0], models):
        d = pd.DataFrame({"p": pred[m], "fwd": fwd}).dropna()
        d["dilim"] = pd.qcut(d["p"], 10, labels=False, duplicates="drop") + 1
        g = d.groupby("dilim").agg(olasilik_min=("p", "min"), olasilik_max=("p", "max"),
                                   adet=("fwd", "size"), ort_hareket=("fwd", "mean"),
                                   yukselis_orani=("fwd", lambda s: (s > 0).mean()))
        g["piyasaya_gore"] = g["ort_hareket"] - market
        g["maliyeti_karsilar"] = g["ort_hareket"] > round_trip

        show = pd.DataFrame({
            "P(yükseliş) aralığı": [f"{a:.2f}–{b:.2f}" for a, b in zip(g.olasilik_min, g.olasilik_max)],
            "Örnek": g["adet"],
            "Sonraki ort. hareket": [f"{v*100:+.3f}%" for v in g["ort_hareket"]],
            "Piyasaya göre": [f"{v*100:+.3f}%" for v in g["piyasaya_gore"]],
            "Yükselme oranı": [f"{v*100:.1f}%" for v in g["yukselis_orani"]],
            "Maliyeti karşılar mı": ["✅" if v else "❌" for v in g["maliyeti_karsilar"]],
        }, index=g.index)
        print(f"--- {m} (1 = en düşük güven, 10 = en yüksek) ---")
        print(show.to_string())

        top = g.iloc[-1]
        spread = g["ort_hareket"].iloc[-1] - g["ort_hareket"].iloc[0]
        print(f"\nEn güvenli dilim (10) ile en güvensiz dilim (1) arasındaki fark: %{spread*100:+.3f}")
        if top["maliyeti_karsilar"]:
            print("➜ En güvenli dilim maliyeti karşılıyor: sadece bu sinyallerle işlem yapan bir kural denenebilir.\n")
        else:
            gap = round_trip - top["ort_hareket"]
            print(f"➜ En güvenli dilim bile maliyeti karşılamıyor (%{gap*100:.3f} eksik). "
                  "Eşik ayarı bunu çözmez; modele yeni bilgi lazım.\n")

        colors = ["#2a9d8f" if ok else "#c8c8c8" for ok in g["maliyeti_karsilar"]]
        ax.bar(g.index, g["ort_hareket"] * 100, color=colors)
        ax.axhline(round_trip * 100, color="#d62828", ls="--", lw=1.2, label=f"maliyet %{round_trip*100:.2f}")
        ax.axhline(market * 100, color="#555555", ls=":", lw=1.2, label="piyasa ortalaması")
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(m)
        ax.set_xlabel("Güven dilimi (1 = düşük, 10 = yüksek)")
        ax.set_ylabel(f"Sonraki {horizon} mumdaki ort. hareket (%)")
        ax.set_xticks(g.index)
        ax.legend(frameon=False, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(folder, "sinyal_dilimleri.png")
    fig.savefig(out, dpi=130)
    print(f"Grafik: {out}")


if __name__ == "__main__":
    main()
