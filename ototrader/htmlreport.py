"""Self-contained HTML report (charts embedded), easy to open, print or share."""
from __future__ import annotations

import base64
import html
import os

import pandas as pd

CSS = """
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif;max-width:980px;
     margin:40px auto;padding:0 20px;color:#1d1d1f;line-height:1.55}
h1{font-size:28px;margin-bottom:4px}h2{font-size:20px;margin-top:40px;border-bottom:1px solid #e5e5e5;padding-bottom:6px}
.sub{color:#6e6e73;margin-top:0}.note{color:#6e6e73;font-size:14px}
table{border-collapse:collapse;margin:12px 0;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:6px 12px;border-bottom:1px solid #eee;text-align:right}th:first-child,td:first-child{text-align:left}
th{background:#fafafa;font-weight:600}img{max-width:100%;margin:8px 0}
.verdict{padding:14px 18px;border-radius:10px;margin:16px 0;font-weight:600}
.pass{background:#e8f6ee;color:#11643a}.fail{background:#fdecea;color:#8a1c12}
ul.checks{list-style:none;padding-left:0}ul.checks li{margin:4px 0}
"""


def _img(path: str) -> str:
    with open(path, "rb") as fh:
        data = base64.b64encode(fh.read()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(os.path.basename(path))}">'


def build(path: str, title: str, subtitle: str, sections: list[tuple[str, list]]) -> None:
    """sections: [(heading, [items])]; item = str (paragraph html), DataFrame, or ('img', path)."""
    parts = [f"<!DOCTYPE html><html lang='tr'><head><meta charset='utf-8'>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>",
             f"<h1>{html.escape(title)}</h1><p class='sub'>{html.escape(subtitle)}</p>"]
    for heading, items in sections:
        parts.append(f"<h2>{html.escape(heading)}</h2>")
        for it in items:
            if isinstance(it, pd.DataFrame):
                parts.append(it.to_html(escape=True, border=0))
            elif isinstance(it, tuple) and it[0] == "img":
                parts.append(_img(it[1]))
            else:
                parts.append(it)
    parts.append("<p class='note'>Eğitim ve araştırma amaçlıdır, yatırım tavsiyesi değildir.</p></body></html>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
