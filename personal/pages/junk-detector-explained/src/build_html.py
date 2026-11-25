"""Build ../junk_detector_explained.html from template.html and ../cache/results.json (made by compute.py).

Run:  ../../../../.venv/bin/python build_html.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "..", "cache", "results.json")))
html = open(os.path.join(HERE, "template.html")).read().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
out = os.path.join(HERE, "..", "junk_detector_explained.html")
open(out, "w").write(html)
print("wrote", out, os.path.getsize(out) // 1024, "KB")
