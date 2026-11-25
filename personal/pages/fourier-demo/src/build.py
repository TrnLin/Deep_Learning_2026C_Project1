"""Build ../fourier_demo.html from template.html plus a few real dataset images.

Picks 2 typical images per class (EDA junk score < 0.05 and >= 80% of the
10 nearest neighbours share the label) and 3 confident junk single-line
images, using the EDA cache in ../../eda-overview/cache/results.npz.

Run:  ../../../../.venv/bin/python build.py
"""
import base64
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
DATA = os.path.join(ROOT, "student_dataset.npz")
CACHE = os.path.join(HERE, "..", "..", "eda-overview", "cache", "results.npz")
OUT = os.path.join(HERE, "..", "fourier_demo.html")

d = np.load(DATA, allow_pickle=False)
X, y = d["images"], d["labels"]
c = np.load(CACHE, allow_pickle=False)
pjunk, agree = c["pjunk"], c["knn_agree"]
print(f"knn_agree range {agree.min():.2f}..{agree.max():.2f}")

rng = np.random.default_rng(7)


def enc(i):
    return base64.b64encode(np.round(X[i] * 255).astype(np.uint8).tobytes()).decode()


items = []
for lab in sorted(set(y.tolist())):
    cand = np.flatnonzero((y == lab) & (pjunk < 0.05) & (agree >= 0.8))
    print(f"class {lab}: {cand.size} typical candidates")
    for i in rng.choice(cand, 2, replace=False):
        items.append({"label": lab, "idx": int(i), "b64": enc(i)})

cand = np.flatnonzero(pjunk > 0.97)
print(f"junk candidates: {cand.size}")
junk = [{"label": str(y[i]), "idx": int(i), "b64": enc(i)} for i in rng.choice(cand, 3, replace=False)]

payload = json.dumps({"items": items, "junk": junk}, separators=(",", ":"))
tpl = open(os.path.join(HERE, "template.html"), encoding="utf-8").read()
assert "__REAL_DATA__" in tpl
with open(OUT, "w", encoding="utf-8") as f:
    f.write(tpl.replace("__REAL_DATA__", payload))
print("wrote", os.path.abspath(OUT), f"{os.path.getsize(OUT) / 1e3:.0f} kB")
