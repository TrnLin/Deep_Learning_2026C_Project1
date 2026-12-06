"""Measure the grid reader's f/k (6 vs 9) orientation step applied on top of NeuroHIO B2 (validation only).

The grid reader (uncommitted, in another worktree; read-only here) is a post-hoc step on its parent's
probabilities: for non-junk images where f+k > 45% and both keep >= 2.5% of the pair, it rebuilds the
ink with a Gauss-Newton solve, scores both 180-degree orientations against 48 learned raster-histogram
templates plus a loop-position cue, and moves probability between f and k (pair total unchanged).

This script swaps its parent (spectrum consensus) for B2 (seeds 19/20/21):
  * parent probabilities: B2 `predict_on_batch` at batch 1,024 on the GPU (the reported B2 path);
  * starting ink for the solve: B2's own HIO output, then the grid reader's parameter-free RefineSource
    (the grid reader's own start is B2-seed-19's initializer + HIO with r2=3, so this is the same path);
  * junk gate: the grid reader's folded junk Dense layer (1,025 weights), as in the original step;
  * fitted values (48 templates, priors, shape weights, orientation scale): frozen from grid_reader.keras.
The orientation scale is the only fitted value whose training rows depend on the parent (the training rows
the parent routes). `--refit` refits it for each B2 seed on the training split only, with four-fold
out-of-fold template margins, exactly as scripts/research/train_grid_reader.py does.

The hold-out/test part is never touched. Writes results/b2-grid-orientation.json.

  PYTHONPATH=src:exports/second_proposal_model CUDA_VISIBLE_DEVICES=0 \
      python3 scripts/research/b2_grid_orientation.py --grid-worktree <path> [--refit]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GRID = Path(
    "/localhome/local-lintran/.t3/worktrees/Deep_Learning_2026C_Project1/t3-3a0820e1-4334de6bddaa8bca"
)
CLASSES = "abcdefghk"
F, K = CLASSES.index("f"), CLASSES.index("k")
SEEDS = {19: "second_proposal_model.keras", 20: "second_proposal_model_seed20.keras",
         21: "second_proposal_model_seed21.keras"}


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid-worktree", type=Path, default=DEFAULT_GRID)
    p.add_argument("--refit", action="store_true", help="refit the orientation scale per B2 seed (train only)")
    p.add_argument("--cache", type=Path, default=None, help="where to keep training reference fits")
    p.add_argument("--output", type=Path, default=ROOT / "results/b2-grid-orientation.json")
    p.add_argument("--boot", type=int, default=10000)
    return p.parse_args()


ARGS = parse()
G = ARGS.grid_worktree.resolve()
# This worktree first (B2 + p1), then the grid worktree for exports.grid_reader / boundary_reader.
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "exports/second_proposal_model")]
sys.path.append(str(G))
sys.path.append(str(G / "scripts/research"))
sys.dont_write_bytecode = True  # never create files in the read-only grid worktree

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

import keras  # noqa: E402
import second_proposal_hio  # noqa: E402,F401  register B2's HIO layer
from exports.boundary_reader.boundary_hio import RefineSource  # noqa: E402
from exports.grid_reader import model as grid_model  # noqa: E402,F401  register GridReader
from exports.grid_reader.grid_features import correct  # noqa: E402
from exports.grid_reader.newton import solve  # noqa: E402
from p1.data import load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402

BLOCK = 64
REFINE = RefineSource()


@tf.function(jit_compile=True)
def refine(spectra, ink):
    return REFINE([spectra, ink])


@tf.function(input_signature=[tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 32, 32], tf.float32)])
def solve_rows(spectra, starts):
    """Gauss-Newton solve in fixed blocks of 64, as GridReader.call does."""
    n = tf.shape(spectra)[0]
    idx = tf.minimum(tf.range(((n + BLOCK - 1) // BLOCK) * BLOCK), n - 1)
    xs = tf.reshape(tf.gather(spectra, idx), [-1, BLOCK, 32, 32])
    gs = tf.reshape(tf.gather(starts, idx), [-1, BLOCK, 32, 32])
    images, errors = tf.map_fn(
        lambda a: solve(a[0], a[1]), (gs, xs),
        fn_output_signature=(tf.TensorSpec((BLOCK, 32, 32), tf.float32), tf.TensorSpec((BLOCK,), tf.float32)))
    return tf.reshape(images, [-1, 32, 32])[:n], tf.reshape(errors, [-1])[:n]


def trigger(probs, junk):
    pair = probs[:, F] + probs[:, K]
    amb = np.minimum(probs[:, F], probs[:, K]) / np.maximum(pair, 1e-7)
    return (pair > 0.45) & (amb > 0.025) & (junk < 0.5)


def batched(fn, x, size=1024):
    outs = [fn(x[i:i + size]) for i in range(0, len(x), size)]
    if isinstance(outs[0], (list, tuple)):
        return [np.concatenate([np.asarray(o[j]) for o in outs]) for j in range(len(outs[0]))]
    return np.concatenate([np.asarray(o) for o in outs])


def step(x, probs, junk, ink, weights, start_fn=None):
    """Apply the orientation step. `ink` = parent's HIO ink (refined here) unless start_fn is given."""
    rows = np.flatnonzero(trigger(probs, junk))
    out = probs.copy()
    info = dict(triggered=int(len(rows)), exact=0)
    if not len(rows):
        return out, info, rows, np.zeros(0, bool)
    xs = x[rows]
    if start_fn is None:
        starts = np.concatenate([refine(xs[i:i + BLOCK], ink[rows][i:i + BLOCK]).numpy()
                                 for i in range(0, len(rows), BLOCK)])
    else:
        starts = np.concatenate([start_fn(xs[i:i + BLOCK]).numpy() for i in range(0, len(rows), BLOCK)])
    images, err = (t.numpy() for t in solve_rows(xs, starts))
    ok = err < 2e-6
    info["exact"] = int(ok.sum())
    if ok.any():
        out[rows[ok]] = correct(images[ok], probs[rows[ok]], *weights)
    return out, info, rows, ok


def fk_errors(pred, truth, mask):
    t, p = truth[mask], pred[mask]
    return int(np.sum(np.isin(t, ["f", "k"]) & np.isin(p, ["f", "k"]) & (t != p)))


def bootstrap(before_ok, after_ok, n_boot, seed=19):
    d = after_ok.astype(int) - before_ok.astype(int)
    rng = np.random.default_rng(seed)
    sums = np.array([d[rng.integers(0, len(d), len(d))].sum() for _ in range(n_boot)])
    lo, hi = np.percentile(sums, [2.5, 97.5])
    return dict(images=[float(lo), float(hi)], points=[float(100 * lo / len(d)), float(100 * hi / len(d))],
                p_change_le_0=float(np.mean(sums <= 0)))


def compare(name, before, after, truth, nonjunk, rows, ok, n_boot):
    pb, pa = np.array(list(CLASSES))[before.argmax(1)], np.array(list(CLASSES))[after.argmax(1)]
    bo, ao = pb == truth, pa == truth
    changed = pb != pa
    res = dict(
        parent=name,
        correct_before=int(bo.sum()), correct_after=int(ao.sum()),
        accuracy_before=float(bo.mean()), accuracy_after=float(ao.mean()),
        nonjunk_correct_before=int(bo[nonjunk].sum()), nonjunk_correct_after=int(ao[nonjunk].sum()),
        fixed=int((ao & ~bo).sum()), broken=int((bo & ~ao).sum()), net=int(ao.sum() - bo.sum()),
        labels_changed=int(changed.sum()),
        fk_errors_before_all=fk_errors(pb, truth, np.ones_like(nonjunk)),
        fk_errors_after_all=fk_errors(pa, truth, np.ones_like(nonjunk)),
        fk_errors_before_nonjunk=fk_errors(pb, truth, nonjunk),
        fk_errors_after_nonjunk=fk_errors(pa, truth, nonjunk),
        triggered=int(len(rows)), solved_exact=int(ok.sum()),
        bootstrap95_all=bootstrap(bo, ao, n_boot),
        bootstrap95_nonjunk=bootstrap(bo[nonjunk], ao[nonjunk], n_boot),
    )
    # Reachability: f<->k errors (non-junk) that sit inside the trigger at all.
    errs = nonjunk & np.isin(truth, ["f", "k"]) & np.isin(pb, ["f", "k"]) & (pb != truth)
    trig = np.zeros(len(truth), bool)
    trig[rows] = True
    exact = np.zeros(len(truth), bool)
    exact[rows[ok]] = True
    res["fk_errors_nonjunk_in_trigger"] = int((errs & trig).sum())
    res["fk_errors_nonjunk_solved_exact"] = int((errs & exact).sum())
    return res


def ece(probs, truth, bins=15):
    conf, pred = probs.max(1), np.array(list(CLASSES))[probs.argmax(1)]
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == truth[m]).mean() - conf[m].mean())
    return float(total)


def b2_with_ink(path):
    b2 = keras.models.load_model(path, compile=False)
    both = keras.Model(b2.input, [b2.output, b2.get_layer("static_hio").output[0]])
    return b2, both


def predict_both(both, x):
    probs, ink = [], []
    for i in range(0, len(x), 1024):
        p, g = both.predict_on_batch(x[i:i + 1024])
        probs.append(np.asarray(p))
        ink.append(np.asarray(g))
    return np.concatenate(probs), np.concatenate(ink)


def refit_scale(seed, b2_both, junk_dense, x_tr, y_tr, weights, cache_dir):
    """Refit the orientation scale on the training split with this B2 seed routing the rows (as train_grid_reader)."""
    from scipy.special import logsumexp
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    from grid_reference_fit import fit_batch
    from train_grid_reader import fit_mixture, orientation_label
    from exports.grid_reader.grid_features import histogram, loop_below_center

    cache_dir.mkdir(parents=True, exist_ok=True)
    ref = cache_dir / "train_reference_fits.npz"
    with np.load(G / "runs/boundary/all-train.npz") as c:
        np.testing.assert_array_equal(c["y"], y_tr)
        idx = np.flatnonzero((c["j"] < 0.5) & np.isin(y_tr, list("fgk")))
        cache_starts = c["g"][idx].astype("float32")
    if ref.exists():
        with np.load(ref) as r:
            images, errors = r["images"], r["errors"]
    else:
        print("reference fits for", len(idx), "training rows", flush=True)
        images, errors = fit_batch(cache_starts, x_tr[idx])
        np.savez_compressed(ref, images=images, errors=errors)
    orientation = [orientation_label(g, letter) for g, letter in zip(images, y_tr[idx])]
    usable = np.array([v is not None for v in orientation]) & (errors < 2e-6)
    upright = np.array([histogram(g if v else g[::-1, ::-1]) for g, v in zip(images, orientation)])

    probs, ink = predict_both(b2_both, x_tr)  # in-sample, as the grid reader used its parent on train
    junk = batched(junk_dense, x_tr)[:, 0]
    rows = np.flatnonzero(trigger(probs, junk))
    starts = np.concatenate([refine(x_tr[rows][i:i + BLOCK], ink[rows][i:i + BLOCK]).numpy()
                             for i in range(0, len(rows), BLOCK)])
    routed, residual = fit_batch(starts, x_tr[rows])
    side = np.array([loop_below_center(g) for g in routed])
    fwd = np.array([histogram(g).ravel() for g in routed])
    rev = np.array([histogram(g[::-1, ::-1]).ravel() for g in routed])
    margins = np.zeros(len(rows))
    for _, held in KFold(4, shuffle=True, random_state=19).split(rows):
        keep = usable & ~np.isin(idx, rows[held])
        lp, pr = fit_mixture(upright[keep])
        margins[held] = (logsumexp(0.5 * (fwd[held] @ lp.T) + pr, axis=1)
                         - logsumexp(0.5 * (rev[held] @ lp.T) + pr, axis=1))
    reliable = ((side < 0.2) | (side > 0.8)) & np.isin(y_tr[rows], list("fk")) & (residual < 2e-6)
    labels = (side > 0.5) == (y_tr[rows] == "f")
    cal = LogisticRegression(C=1, fit_intercept=False).fit(np.clip(margins[reliable, None], -40, 40),
                                                           labels[reliable])
    return float(cal.coef_[0, 0]), dict(train_routed=int(len(rows)), train_reliable=int(reliable.sum()),
                                        train_exact=int((residual < 2e-6).sum()))


def main():
    x, y = load_data(ROOT / "student_dataset.npz")
    split = make_split(y)
    assert split.fingerprint() == "ce1ae4ceb3b1", split.fingerprint()
    xv, tv = x[split.val].astype("float32"), np.asarray(y[split.val])
    nonjunk = junk_scores_for_split(x, y, split)["val"] < 0.5
    print("validation", len(xv), "non-junk", int(nonjunk.sum()), flush=True)
    # split.test is never indexed below.

    grid = keras.models.load_model(G / "exports/grid_reader/grid_reader.keras", compile=False)
    reader = grid.get_layer("orientation_reader")
    weights = [reader.log_probs.numpy(), reader.log_priors.numpy(), np.float32(reader.slope.numpy()),
               reader.shape_weights.numpy()]
    fitted_values = int(sum(np.size(w) for w in weights))
    junk_dense = keras.Model(reader.base.input, reader.base.get_layer("junk_probability").output)
    junk_v = batched(junk_dense, xv)[:, 0]

    # --- Sanity: rebuild the grid reader's own result from its parent (expect 4,006; +24 / -3). ---
    @tf.function(input_signature=[tf.TensorSpec([None, 32, 32], tf.float32)])
    def consensus(x_):
        return reader.classifier(x_, training=False)

    cons_p, cons_j = batched(consensus, xv)
    out, info, rows, ok = step(xv, cons_p, cons_j[:, 0], None, weights, start_fn=reader.reconstruct)
    sanity = compare("spectrum_consensus (grid reader's own parent)", cons_p, out, tv, nonjunk, rows, ok, ARGS.boot)
    sanity["calibration_error_15bin"] = ece(cons_p, tv)
    sanity["junk_gate_agrees_with_p1_junk"] = int(np.sum((cons_j[:, 0] < 0.5) == nonjunk))
    print("sanity", {k: sanity[k] for k in ("correct_before", "correct_after", "fixed", "broken", "triggered")},
          flush=True)

    results = dict(
        split=split.fingerprint(), part="validation only (test part never scored)",
        validation_images=int(len(xv)), nonjunk_images=int(nonjunk.sum()),
        grid_reader_source=str(G), grid_reader_fitted_values=fitted_values,
        junk_gate_parameters=int(junk_dense.count_params()),
        frozen_orientation_scale=float(weights[2]),
        trigger=dict(pair_mass_gt=0.45, min_share_gt=0.025, junk_lt=0.5, residual_lt=2e-6),
        own_parent=sanity, seeds={},
        hardware=tf.config.experimental.get_device_details(tf.config.list_physical_devices("GPU")[0])["device_name"],
        tensorflow=tf.__version__, keras=keras.__version__, batch_size=1024,
    )
    if ARGS.refit:
        x_tr, y_tr = x[split.train].astype("float32"), np.asarray(y[split.train])
        cache = ARGS.cache or ROOT / "runs/b2-grid-orientation"

    for seed, fname in SEEDS.items():
        path = ROOT / "exports/second_proposal_model" / fname
        b2, both = b2_with_ink(path)
        probs, ink = predict_both(both, xv)
        ref_probs = np.concatenate([np.asarray(b2.predict_on_batch(xv[i:i + 1024])) for i in range(0, len(xv), 1024)])
        same_labels = int(np.sum(ref_probs.argmax(1) == probs.argmax(1)))
        out, info, rows, ok = step(xv, ref_probs, junk_v, ink, weights)
        r = compare(f"B2 seed {seed}", ref_probs, out, tv, nonjunk, rows, ok, ARGS.boot)
        r["labels_match_plain_predict_on_batch"] = same_labels
        r["calibration_error_15bin"] = ece(ref_probs, tv)
        # Same step but with the grid reader's own start image (B2-seed-19 init, HIO r2=3).
        out2, _, rows2, ok2 = step(xv, ref_probs, junk_v, None, weights, start_fn=reader.reconstruct)
        r2 = compare("", ref_probs, out2, tv, nonjunk, rows2, ok2, 1000)
        r["variant_grid_reader_start"] = {k: r2[k] for k in ("correct_after", "fixed", "broken", "net", "solved_exact")}
        if ARGS.refit:
            scale, meta = refit_scale(seed, both, junk_dense, x_tr, y_tr, weights, cache)
            w = [weights[0], weights[1], np.float32(scale), weights[3]]
            out3, _, rows3, ok3 = step(xv, ref_probs, junk_v, ink, w)
            r3 = compare("", ref_probs, out3, tv, nonjunk, rows3, ok3, ARGS.boot)
            r["refit_scale"] = dict(scale=scale, **meta, **{k: r3[k] for k in (
                "correct_after", "nonjunk_correct_after", "fixed", "broken", "net", "fk_errors_after_nonjunk",
                "bootstrap95_all")})

        # Timing (warm, median of five): B2 alone vs the extra step given B2's probabilities and ink.
        def b2_pass():
            return [b2.predict_on_batch(xv[i:i + 1024]) for i in range(0, len(xv), 1024)]

        def extra():
            j = batched(junk_dense, xv)[:, 0]
            return step(xv, ref_probs, j, ink, weights)

        for fn in (b2_pass, extra):
            fn()
        t_b2, t_step = [], []
        for _ in range(5):
            t0 = time.perf_counter(); b2_pass(); t_b2.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); extra(); t_step.append(time.perf_counter() - t0)
        r["seconds_b2_pass_median"] = float(np.median(t_b2))
        r["seconds_extra_step_median"] = float(np.median(t_step))
        results["seeds"][str(seed)] = r
        print(seed, {k: r[k] for k in ("correct_before", "correct_after", "fixed", "broken", "triggered",
                                      "solved_exact", "fk_errors_before_nonjunk", "fk_errors_after_nonjunk")},
              flush=True)

    ARGS.output.write_text(json.dumps(results, indent=2) + "\n")
    print("wrote", ARGS.output)


if __name__ == "__main__":
    main()
