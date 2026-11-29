"""Independent check of the width-32 cascade (margin 0.5, one seed-0 view, cap 900). Validation splits only.

Run from the experiment worktree root:
    CUDA_VISIBLE_DEVICES=0 TF_FORCE_GPU_ALLOW_GROWTH=true PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
        .venv/bin/python3 scripts/check_cascade.py results/cascade-check.json
"""
import json
import sys
from pathlib import Path
from time import perf_counter

import keras
import numpy as np

from p1.multiview_predict import source_views
from p1.predict import predict_proba
from p1.runner import prepare_data
from p1.source_predict import predict_cascade

MARGINS = (0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
TEST_SIZES = (4500, 6000, 9000, 15000, 30000)


def gaps_of(p):
    top = np.sort(p, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


def cascade_cached(p_spec, p_src, margin, keep=None):
    """Same rule as predict_cascade, from cached probabilities. keep = number of lowest-gap images routed."""
    gaps = gaps_of(p_spec)
    routed = gaps <= margin
    if keep is not None and routed.sum() > keep:
        chosen = np.flatnonzero(routed)
        chosen = chosen[np.argsort(gaps[chosen], kind="stable")[:keep]]
        routed[:] = False
        routed[chosen] = True
    p = p_spec.copy()
    p[routed] = 0.5 * (p[routed] + p_src[routed])
    return p.argmax(1), routed


def timed(fn):
    start = perf_counter()
    out = fn()
    return out, perf_counter() - start


def check(name, x, y, junk, spectrum, source, views, full_one_view):
    out = {"n": len(y), "n_junk": int(junk.sum())}
    p_spec = predict_proba(spectrum, x)
    base = p_spec.argmax(1)
    out["spectrum_correct"] = int((base == y).sum())

    # 1. End to end, exactly the benchmarked call, twice.
    seconds, preds = [], []
    for _ in range(2):
        (p, routed), s = timed(lambda: predict_cascade(x, spectrum, source, margin=0.5, reconstruction_seed=0,
                                                       max_routed=900))
        seconds.append(s)
        preds.append(p.argmax(1))
    pred = preds[0]
    out["end_to_end"] = {"seconds": seconds, "routed": int(routed.sum()), "correct": int((pred == y).sum()),
                         "repeat_identical": bool(np.array_equal(*preds)),
                         "nonjunk_correct": int((pred == y)[~junk].sum()), "junk_correct": int((pred == y)[junk].sum()),
                         "spectrum_nonjunk_correct": int((base == y)[~junk].sum())}

    # 2. Same images in a shuffled order.
    perm = np.random.default_rng(7).permutation(len(y))
    p_perm, _ = predict_cascade(x[perm], spectrum, source, margin=0.5, reconstruction_seed=0, max_routed=900)
    out["shuffled_label_changes"] = int((p_perm.argmax(1) != pred[perm]).sum())

    # 3. Cached seed-0 view of every image -> any margin without new retrievals.
    p_src = [predict_proba(source, v) for v in views]
    cached_pred, cached_routed = cascade_cached(p_spec, p_src[0], 0.5)
    out["cached_vs_end_to_end_label_changes"] = int((cached_pred != pred).sum())
    out["margin_sweep"] = []
    for m in MARGINS:
        q, r = cascade_cached(p_spec, p_src[0], m)
        out["margin_sweep"].append({"margin": m, "routed": int(r.sum()), "correct": int((q == y).sum()),
                                    "nonjunk_correct": int((q == y)[~junk].sum())})
    # 4. The 900 cap is per call: a test set of N images routes at most 900 * 4500 / N of every 4,500.
    out["cap_at_test_size"] = []
    for n_test in TEST_SIZES:
        keep = int(round(900 * len(y) / n_test))
        q, r = cascade_cached(p_spec, p_src[0], 0.5, keep=keep)
        out["cap_at_test_size"].append({"test_size": n_test, "routed_per_4500": int(r.sum()),
                                        "correct": int((q == y).sum())})
    # 5. The single source CNN on its own (half the parameters).
    one = p_src[0].argmax(1)
    three = np.mean(p_src, axis=0).argmax(1)
    out["source_only"] = {"one_view_correct": int((one == y).sum()), "three_view_correct": int((three == y).sum()),
                          "one_view_nonjunk_correct": int((one == y)[~junk].sum()),
                          "cascade_vs_one_view": {"cascade_only_right": int(((pred == y) & (one != y)).sum()),
                                                  "one_view_only_right": int(((pred != y) & (one == y)).sum())}}
    # 6. Single source CNN, one seed-0 view of all images, 200 HIO iterations: accuracy and time.
    runs = []
    for _ in range(2):
        v, s = timed(lambda: source_views(x, seeds=(0,), parallel_scales=True, hio_iterations=200)["sources"][0])
        q = predict_proba(source, v).argmax(1)
        runs.append({"seconds": s, "correct": int((q == y).sum()), "nonjunk_correct": int((q == y)[~junk].sum()),
                     "label_changes_vs_800": int((q != one).sum())})
    out["source_one_view_200_hio"] = runs
    if full_one_view:
        v, s = timed(lambda: source_views(x, seeds=(0,), parallel_scales=True)["sources"][0])
        out["source_one_view_800_hio"] = {"seconds": s, "max_abs_pixel_diff_vs_cached": float(np.abs(v - views[0]).max()),
                                          "correct": int((predict_proba(source, v).argmax(1) == y).sum())}
    print(name, json.dumps(out), flush=True)
    return out, p_spec


def main():
    data = prepare_data()
    images, y_all = data.X, data.y
    test = data.split.test
    result = {}

    val = data.split.val
    with np.load("runs/multiview/val-views-seeds-0-1-2.npz") as d:
        views = d["sources"]
    spectrum = keras.models.load_model("exports/s4043097_project1_model_fused.keras", compile=False)
    source = keras.models.load_model("exports/source_w32_min.keras", compile=False)
    result["params"] = {"spectrum": int(spectrum.count_params()), "source": int(source.count_params())}
    result["original"], _ = check("original", images[val], y_all[val], data.val_junk_flags(), spectrum, source, views, True)

    # Other training seeds on the original split, from cached views (no new retrieval).
    manifest = json.loads(Path("results/hybrid_cnn_source.json").read_text())
    rows = []
    for seed in (19, 20, 21):
        spec = keras.models.load_model(Path("runs") / manifest["member_run_ids"][str(seed)] / "model.keras", compile=False)
        src = keras.models.load_model(f"runs/source_cnn/seed-{seed}.keras", compile=False)
        p_spec = predict_proba(spec, images[val])
        p_src = [predict_proba(src, v) for v in views]
        q, r = cascade_cached(p_spec, p_src[0], 0.5)
        rows.append({"seed": seed, "spectrum_correct": int((p_spec.argmax(1) == y_all[val]).sum()),
                     "cascade_correct": int((q == y_all[val]).sum()), "routed": int(r.sum()),
                     "source_one_view_correct": int((p_src[0].argmax(1) == y_all[val]).sum()),
                     "source_three_view_correct": int((np.mean(p_src, axis=0).argmax(1) == y_all[val]).sum())})
    result["original_three_seeds"] = rows
    print("seeds", json.dumps(rows), flush=True)

    alt = Path("runs/alternate_split")
    with np.load(alt / "split.npz") as d:
        new_val = d["val"]
    assert len(new_val) == 4500 and not np.intersect1d(new_val, test).size
    with np.load(alt / "views/new-val-views-seeds-0-1-2.npz") as d:
        assert np.array_equal(d["rows"], new_val)
        views = d["sources"]
    with np.load(alt / "junk.npz") as d:
        junk = d["val"] > 0.5
    spectrum = keras.models.load_model(next((alt / "incumbent").glob("*/model.keras")), compile=False)
    source = keras.models.load_model(alt / "source_w32/model.keras", compile=False)
    result["alternate"], _ = check("alternate", images[new_val], y_all[new_val], junk, spectrum, source, views, False)

    Path(sys.argv[1]).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
