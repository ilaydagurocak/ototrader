"""Terminal tables, equity-curve chart and the pass/fail checklist."""
from __future__ import annotations

import math
import os

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# (metric key, Turkish label, format)
ROWS = [
    ("total_return", "Toplam getiri", "pct"),
    ("cagr", "Yıllık getiri (CAGR)", "pct"),
    ("sharpe", "Sharpe oranı", "f2"),
    ("max_drawdown", "Maks. düşüş", "pct"),
    ("n_trades", "İşlem sayısı", "int"),
    ("n_changes", "Pozisyon değişikliği", "int"),
    ("win_rate", "Kazanan işlem oranı", "share"),
    ("avg_trade", "Ort. işlem getirisi", "pct2"),
    ("exposure", "Piyasada kalma süresi", "share"),
    ("costs_paid", "Komisyon + kayma (toplam)", "share"),
]

BUY_HOLD = "Al-Tut"
MIN_TRADES = 30
MIN_AUC = 0.52


def _fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if kind == "pct":
        return f"{v * 100:+.1f}%"
    if kind == "share":
        return f"{v * 100:.1f}%"
    if kind == "pct2":
        return f"{v * 100:+.2f}%"
    if kind == "f2":
        return f"{v:.2f}"
    return f"{int(v)}"


def append_log(path: str, rows: list[dict]) -> pd.DataFrame:
    """Append rows to a CSV log, tolerating new columns. Returns the full log."""
    log = pd.DataFrame(rows)
    if os.path.exists(path):
        log = pd.concat([pd.read_csv(path), log], ignore_index=True)
    log.to_csv(path, index=False)
    return log


def metrics_table(metrics: dict[str, dict]) -> pd.DataFrame:
    data = {name: [_fmt(m[k], kind) for k, _, kind in ROWS] for name, m in metrics.items()}
    return pd.DataFrame(data, index=[label for _, label, _ in ROWS])


def checklist(name: str, m: dict, bh: dict, auc: float) -> tuple[bool, list[str]]:
    checks = [
        ("Maliyetler düşüldükten sonra kârda", m["total_return"] > 0),
        (f"Sharpe oranı Al-Tut'tan yüksek ({m['sharpe']:.2f} vs {bh['sharpe']:.2f})",
         m["sharpe"] > bh["sharpe"]),
        (f"Maks. düşüş Al-Tut'tan küçük ({m['max_drawdown']*100:.1f}% vs {bh['max_drawdown']*100:.1f}%)",
         m["max_drawdown"] > bh["max_drawdown"]),
        (f"Yeterli işlem sayısı (≥{MIN_TRADES}, şu an {m['n_trades']})", m["n_trades"] >= MIN_TRADES),
        (f"Model gerçekten bir şey öğrenmiş (AUC > {MIN_AUC}, şu an {auc:.3f})",
         not math.isnan(auc) and auc > MIN_AUC),
    ]
    lines = [f"  {'✅' if ok else '❌'} {text}" for text, ok in checks]
    return all(ok for _, ok in checks), lines


def plot_equity(bts: dict[str, pd.DataFrame], path: str, title: str) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.3]})
    for name, bt in bts.items():
        if name == BUY_HOLD:
            style = {"color": "#888888", "lw": 1.4}
        elif name.startswith(BUY_HOLD):
            style = {"color": "#888888", "lw": 1.2, "ls": "--"}
        else:
            style = {"lw": 1.4}
        ax1.plot(bt.index, bt["equity"], label=name, **style)
        dd = bt["equity"] / bt["equity"].cummax() - 1
        ax2.plot(bt.index, dd * 100, **style)
    ax1.set_yscale("log")
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×")
    ax1.yaxis.set_major_formatter(fmt)
    lo = min(bt["equity"].min() for bt in bts.values())
    hi = max(bt["equity"].max() for bt in bts.values())
    # label in-between ticks only when the chart spans less than ~1.5 decades
    ax1.yaxis.set_minor_formatter(fmt if hi / max(lo, 1e-9) < 30 else matplotlib.ticker.NullFormatter())
    ax1.axhline(1, color="black", lw=0.6, ls=":")
    ax1.set_ylabel("Sermaye (başlangıç = 1×, log ölçek)")
    ncol = min(len(bts), 4)
    rows = math.ceil(len(bts) / ncol)
    ax1.set_title(title, fontsize=11, pad=16 + 16 * rows)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False)
    ax1.grid(alpha=0.25)
    ax2.set_ylabel("Düşüş (%)")
    ax2.grid(alpha=0.25)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
