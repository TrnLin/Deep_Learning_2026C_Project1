"""Can the phase retrieval be fooled? Controls for the claim that every image is the spectrum of a small image.

Run from the project root:  PYTHONPATH=src python3 scripts/check_phase_retrieval_controls.py [gpu]
Writes results/phase-retrieval-controls.json. Training-split images only; no label is used.

The retrieval fits a non-negative image inside a 22 x 22 box to 514 independent spectrum values. If that fit
were easy, a small round-trip error would prove nothing. So the same retrieval is run on images that look like
spectra but are not the spectrum of any small image:
* "blend": the pixel-wise mean of two different training spectra, min-max scaled again;
* "ring shuffle": each spectrum with its values permuted inside every one-pixel ring about the DC term
  (point symmetry, radial profile and value histogram kept).
It also shows how the error grows when the log range, the one free parameter of the forward model, is moved
away from its best value.
"""
import json
import sys

from p1.config import JUNK_THRESHOLD, SEED, select_gpu

select_gpu(int(sys.argv[1]) if len(sys.argv) > 1 else 0)

import numpy as np  # noqa: E402

from p1.data import load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402
from p1.phase import MAX_ROUND_TRIP, retrieve, retrieve_sources  # noqa: E402

N = 1024
X, letters = load_data("student_dataset.npz")
split = make_split(letters)
clean = split.train[junk_scores_for_split(X, letters, split)["train"] <= JUNK_THRESHOLD]
rng = np.random.default_rng(SEED)
rows = rng.choice(clean, N, replace=False)
real = X[rows]


def minmax(x):
    lo, hi = x.min(axis=(1, 2), keepdims=True), x.max(axis=(1, 2), keepdims=True)
    return (x - lo) / (hi - lo)


def ring_shuffle(x):
    """Permute the values inside each one-pixel ring, moving point-symmetric partners together."""
    r, c = np.indices((32, 32))
    partner_r, partner_c = (-r) % 32, (-c) % 32
    first = (r * 32 + c) <= (partner_r * 32 + partner_c)  # one representative per symmetric pair
    ring = np.rint(np.hypot(r - 16, c - 16)).astype(int)
    out = x.copy()
    for k in range(1, ring.max() + 1):
        rr, cc = np.nonzero(first & (ring == k))
        for i in range(len(x)):
            order = rng.permutation(len(rr))
            values = x[i, rr[order], cc[order]]
            out[i, rr, cc] = values
            out[i, partner_r[rr, cc], partner_c[rr, cc]] = values
    return out


def summary(error):
    q = np.percentile(error, [10, 50, 90, 99])
    edges = np.logspace(-3.3, -0.3, 31)
    return {"p10": float(q[0]), "median": float(q[1]), "p90": float(q[2]), "p99": float(q[3]),
            "within_tolerance": float(np.mean(error <= MAX_ROUND_TRIP)),
            "histogram": {"edges": edges.tolist(), "counts": np.histogram(error, edges)[0].tolist()}}


other = rng.permutation(N)
sets = {"real spectra": real, "blend of two spectra": minmax((real + real[other]) / 2), "ring shuffle": ring_shuffle(real)}
result = {"n": N, "tolerance": MAX_ROUND_TRIP, "sets": {}}
best = {}
for name, x in sets.items():
    sources, log_range, error = retrieve_sources(x)
    best[name] = (sources, log_range, error)
    result["sets"][name] = summary(error)
    print(f"{name:<22} round-trip RMS error: median {np.median(error):.4f}, 10th-90th percentile "
          f"{np.percentile(error, 10):.4f}-{np.percentile(error, 90):.4f}; within {MAX_ROUND_TRIP}: "
          f"{np.mean(error <= MAX_ROUND_TRIP):.1%}", flush=True)

# How much of the 22 x 22 box does a recovered digit use?
sources, log_range, _ = best["real spectra"]
used = (sources > 0.05 * sources.max(axis=(1, 2), keepdims=True)).sum(axis=(1, 2))
result["ink_pixels"] = {"median": float(np.median(used)), "p90": float(np.percentile(used, 90)), "box": 22 * 22,
                        "independent_spectrum_values": 514}
print(f"pixels above 5% of the peak: median {np.median(used):.0f}, 90th percentile {np.percentile(used, 90):.0f} "
      f"of the {22 * 22} in the box (514 independent spectrum values)")

# The log range is identifiable: the error has a sharp minimum.
result["log_range_offset"] = []
for offset in (-0.6, -0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4, 0.6):
    _, error = retrieve(real, log_range + offset)
    error = error.numpy()
    result["log_range_offset"].append({"offset": offset, "median": float(np.median(error)),
                                       "p90": float(np.percentile(error, 90))})
    print(f"log range moved by {offset:+.1f}: median error {np.median(error):.4f}", flush=True)

with open("results/phase-retrieval-controls.json", "w") as f:
    json.dump(result, f, indent=1)
print("wrote results/phase-retrieval-controls.json")
