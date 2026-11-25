"""Second round (fixed 100-epoch budget): each change against the unchanged model, paired by seed.

Reference = `n_plain`, the unchanged model trained in the same batch with the same code. `base_nd`, the unchanged
model from the first night, is kept as a yardstick: the difference between two runs of the same thing (the
independent check, verification_round2.md, found `base_nd` to be a low draw, so it is not mixed into the reference).
Validation part only. Writes out/round2_summary.json.
"""
import glob, re
from scipy import stats as st
from common import *
setup(None)
d = load(); y, junk = d["yva"], d["junk_va"]
F, K = 5, 8
clean_fk = np.isin(y, [F, K]) & ~junk


def runs(tag):
    out = {}
    for f in sorted(glob.glob(str(OUT / f"{tag}_fv_s*_probs.npy"))):
        pr = np.load(f).argmax(1)
        info = json.load(open(f.replace("_probs.npy", ".json")))
        out[int(re.search(r"_s(\d+)_probs", f).group(1))] = {
            "correct": int((pr == y).sum()), "nonjunk": float((pr == y)[~junk].mean()),
            "fk": int((((y == F) & (pr == K)) | ((y == K) & (pr == F)))[~junk].sum()), "ok": pr == y,
            "params": info["params"], "last": info.get("correct_last")}
    return out


def interval(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return float(v.mean()), None, None
    h = st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(v.mean() - h), float(v.mean() + h)


LABELS = [("n_coord", "Coordinate channels (CoordConv)"), ("n_acorr", "Autocorrelation channel"),
          ("n_swa75", "Weight averaging (SWA), last 25 epochs"),
          ("n_swa50", "Weight averaging, last 50 epochs, every 20 steps"), ("n_supcon", "Contrastive loss added to cross-entropy"),
          ("n_supcon2", "Contrastive loss only, then linear classifier"), ("n_silu", "SiLU activation"),
          ("n_gelu", "GELU activation"), ("n_se8", "Squeeze-and-excitation blocks"),
          ("n_gelu_swa", "GELU + weight averaging"),
          ("n_arch4", "Coordinates + autocorrelation + SiLU + SE"),
          ("n_all6", "All six changes together"),
          ("n_c211", "One convolution fewer: 32,32 | 64 | 128"),
          ("n_c211_gelu_swa", "32,32 | 64 | 128 with GELU + weight averaging")]
A, B = runs("base_nd"), runs("n_plain")
seeds = sorted(set(A) & set(B))
ref = {s: B[s]["correct"] for s in seeds}
ref_fk = {s: B[s]["fk"] for s in seeds}
noise = interval([(A[s]["correct"] - B[s]["correct"]) / 45 for s in seeds])  # first-night run minus the reference
print(f"reference: base_nd {np.mean([A[s]['correct'] for s in seeds]) / 45:.2f}%  n_plain {np.mean([B[s]['correct'] for s in seeds]) / 45:.2f}%"
      f"  (base_nd - n_plain {noise[0]:+.2f} [{noise[1]:+.2f}, {noise[2]:+.2f}])  f/k errors {np.mean(list(ref_fk.values())):.1f}")
rows = [{"tag": "ref", "label": "Unchanged model", "n": len(seeds), "mean": float(np.mean(list(ref.values())) / 45),
         "params": A[seeds[0]]["params"], "fk": float(np.mean(list(ref_fk.values()))),
         "nonjunk": float(100 * np.mean([r["nonjunk"] for r in B.values()])), "first_night_mean": float(np.mean([A[s]["correct"] for s in seeds]) / 45),
         "rerun_diff": noise[0], "rerun_lo": noise[1], "rerun_hi": noise[2], "rerun_sd": float(np.std([(B[s]["correct"] - A[s]["correct"]) / 45 for s in seeds], ddof=1))}]
print(f"{'change':48s} {'n':>2s} {'val %':>6s} {'diff':>6s} {'95% interval':>16s} {'f/k':>5s} {'params':>8s}  correct by seed")
for tag, label in LABELS:
    R = runs(tag)
    ss = sorted(set(R) & set(ref))
    if not ss:
        continue
    m, lo, hi = interval([(R[s]["correct"] - ref[s]) / 45 for s in ss])
    row = {"tag": tag, "label": label, "n": len(ss), "mean": float(np.mean([R[s]["correct"] for s in ss]) / 45), "diff": m, "lo": lo,
           "hi": hi, "fk": float(np.mean([R[s]["fk"] for s in ss])), "params": R[ss[0]]["params"],
           "nonjunk": float(100 * np.mean([R[s]["nonjunk"] for s in ss])), "correct": [R[s]["correct"] for s in ss],
           "ref_correct": [ref[s] for s in ss]}
    if R[ss[0]]["last"] is not None:  # SWA: the same runs before averaging
        row["last_mean"] = float(np.mean([R[s]["last"] for s in ss]) / 45)
        row["avg_gain"] = interval([(R[s]["correct"] - R[s]["last"]) / 45 for s in ss])
    row["group"] = "single" if tag in ("n_coord", "n_acorr", "n_swa75", "n_swa50", "n_supcon", "n_supcon2", "n_silu", "n_gelu", "n_se8") else "combined"
    rows.append(row)
    print(f"{label:48s} {len(ss):2d} {row['mean']:6.2f} {m:+6.2f} {('[%+.2f, %+.2f]' % (lo, hi)) if lo is not None else '':>16s} "
          f"{row['fk']:5.1f} {row['params']:8d}  {row['correct']}" + (f"  before averaging {row['last_mean']:.2f}%" if "last_mean" in row else ""))
C, G = runs("n_c211"), runs("n_c211_gelu_swa")
ss = sorted(set(C) & set(G))
extra = {}
if ss:
    extra["c211_gelu_swa_vs_c211"] = dict(zip(("diff", "lo", "hi"), interval([(G[s]["correct"] - C[s]["correct"]) / 45 for s in ss])))
    print("32,32|64|128 with GELU + SWA against plain 32,32|64|128:", extra["c211_gelu_swa_vs_c211"])
E = runs("base_e300")  # first round: 300 epochs, against the same reference
ss = sorted(set(E) & set(ref))
extra["e300"] = dict(zip(("diff", "lo", "hi"), interval([(E[s]["correct"] - ref[s]) / 45 for s in ss])), n=len(ss),
                     mean=float(np.mean([E[s]["correct"] for s in ss]) / 45))
print("300 epochs against n_plain:", extra["e300"])
save("round2_summary", {"rows": rows, "seeds": seeds, **extra})
