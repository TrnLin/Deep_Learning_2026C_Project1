"""Summarise finished runs: mean over seeds per tag (and fold)."""
import json, glob, sys, collections
import numpy as np
rows = [json.load(open(f)) for f in glob.glob("out/*.json") if "_s" in f and not f.startswith("out/e1_")]
g = collections.defaultdict(list)
for r in rows:
    if "tag" in r: g[(r["tag"], "cv" if r["fold"] >= 0 else "val")].append(r)
pat = sys.argv[1] if len(sys.argv) > 1 else ""
print(f"{'tag':28s} {'eval':4s} {'n':>2s} {'all%':>7s} {'nonjunk%':>8s}  {'correct (per run)'}")
for (tag, ev), rs in sorted(g.items()):
    if pat and pat not in tag: continue
    if ev == "cv":
        tot = sum(r["correct"] for r in rs); n = sum(r["n_val"] for r in rs)
        nj = np.mean([r["acc_nonjunk"] for r in rs])
        print(f"{tag:28s} {ev:4s} {len(rs):2d} {100*tot/n:7.2f} {100*nj:8.2f}  " + " ".join(f"f{r['fold']}s{r['seed']}:{r['correct']}" for r in sorted(rs, key=lambda r: (r['fold'], r['seed']))))
    else:
        print(f"{tag:28s} {ev:4s} {len(rs):2d} {100*np.mean([r['acc_all'] for r in rs]):7.2f} {100*np.mean([r['acc_nonjunk'] for r in rs]):8.2f}  " + " ".join(f"s{r['seed']}:{r['correct']}" for r in sorted(rs, key=lambda r: r['seed'])))
