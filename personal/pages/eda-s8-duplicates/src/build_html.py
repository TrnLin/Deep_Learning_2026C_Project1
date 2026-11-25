"""Build ../eda_s8_duplicates.html from _head.html + _body.html + _script.html and ../cache/results.json.

Fully self-contained: data and thumbnails (base64 PNG) are inlined; no external files.
Run:  ../../../../.venv/bin/python3 build_html.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = json.loads((HERE.parent / "cache" / "results.json").read_text())
tpl = "".join((HERE / f).read_text() for f in ("_head.html", "_body.html", "_script.html"))
assert tpl.count("/*DATA*/null") == 1
html = tpl.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
out = HERE.parent / "eda_s8_duplicates.html"
out.write_text(html)
print("wrote", out, out.stat().st_size // 1024, "KB")
