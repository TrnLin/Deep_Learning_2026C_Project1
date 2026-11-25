"""Build ../eda_s7_confusion.html from template.html and ../cache/results.json (made by compute.py).

The page is fully self-contained: data and thumbnails (base64 PNG) are inlined; no external files.
Run:  ../../../../.venv/bin/python3 build_html.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "..", "cache", "results.json")))
tpl = open(os.path.join(HERE, "template.html")).read()
assert tpl.count("/*DATA*/null") == 1
payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
html = tpl.replace("/*DATA*/null", payload)
out = os.path.join(HERE, "..", "eda_s7_confusion.html")
with open(out, "w") as f:
    f.write(html)
print("wrote", out, os.path.getsize(out) // 1024, "KB")
