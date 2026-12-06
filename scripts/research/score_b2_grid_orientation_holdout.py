"""Score the pre-registered B2 + grid-reader f/k orientation step ONCE on the hold-out test part.

Configuration (fixed in results/b2-grid-orientation-holdout-plan.json before scoring):
B2 seed 19 (exports/second_proposal_model/second_proposal_model.keras), predict_on_batch at batch 1,024 on
the GPU; the grid reader's f/k step on top with its frozen templates and shape weights, its folded junk gate,
and the orientation scale refitted for B2 seed 19 on the training split. No other seed or variant is scored.

Refuses to run unless every pinned sha256 matches and the result file does not exist; writes it once.

  PYTHONPATH=src:exports/second_proposal_model CUDA_VISIBLE_DEVICES=0 \
      python3 scripts/research/score_b2_grid_orientation_holdout.py
"""

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "results/b2-grid-orientation-holdout-plan.json"
RESULT = ROOT / "results/b2-grid-orientation-holdout-result.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


plan = json.loads(PLAN.read_text())
G = Path(plan["grid_reader"]["worktree"])
checks = []


def check(name, ok, detail=""):
    checks.append(dict(check=name, ok=bool(ok), detail=str(detail)))
    if not ok:
        sys.exit(f"REFUSED: {name} ({detail})")


check("result file does not exist yet", not RESULT.exists(), RESULT)
for key, entry in plan["pinned_files"].items():
    check(f"sha256 of {key}", sha(entry["path"]) == entry["sha256"], entry["path"])

sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "exports/second_proposal_model")]
sys.path.append(str(G))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

import keras  # noqa: E402
import second_proposal_hio  # noqa: E402,F401
from exports.boundary_reader.boundary_hio import RefineSource  # noqa: E402
from exports.grid_reader import model as grid_model  # noqa: E402,F401
from exports.grid_reader.grid_features import correct  # noqa: E402
from exports.grid_reader.newton import solve  # noqa: E402
from p1.data import load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402

CLASSES = np.array(list("abcdefghk"))
F, K, BLOCK = 5, 8, 64
cfg = plan["configuration"]
REFINE = RefineSource()


@tf.function(jit_compile=True)
def refine(spectra, ink):
    return REFINE([spectra, ink])


@tf.function(input_signature=[tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 32, 32], tf.float32)])
def solve_rows(spectra, starts):
    n = tf.shape(spectra)[0]
    idx = tf.minimum(tf.range(((n + BLOCK - 1) // BLOCK) * BLOCK), n - 1)
    xs = tf.reshape(tf.gather(spectra, idx), [-1, BLOCK, 32, 32])
    gs = tf.reshape(tf.gather(starts, idx), [-1, BLOCK, 32, 32])
    images, errors = tf.map_fn(
        lambda a: solve(a[0], a[1]), (gs, xs),
        fn_output_signature=(tf.TensorSpec((BLOCK, 32, 32), tf.float32), tf.TensorSpec((BLOCK,), tf.float32)))
    return tf.reshape(images, [-1, 32, 32])[:n], tf.reshape(errors, [-1])[:n]


def wilson(k, n, z=1.959963984540054):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(centre - half), float(centre + half)]


def main():
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    x, y = load_data(ROOT / "student_dataset.npz")
    split = make_split(y)
    check("split fingerprint", split.fingerprint() == plan["data"]["split_fingerprint"], split.fingerprint())
    xt, tt = x[split.test].astype("float32"), np.asarray(y[split.test])
    check("test size", len(xt) == plan["data"]["expected_images"], len(xt))
    nonjunk = junk_scores_for_split(x, y, split)["test"] < 0.5

    grid = keras.models.load_model(G / "exports/grid_reader/grid_reader.keras", compile=False)
    reader = grid.get_layer("orientation_reader")
    weights = [reader.log_probs.numpy(), reader.log_priors.numpy(), np.float32(cfg["orientation_scale"]),
               reader.shape_weights.numpy()]
    junk_dense = keras.Model(reader.base.input, reader.base.get_layer("junk_probability").output)
    junk = np.concatenate([np.asarray(junk_dense(xt[i:i + 1024])) for i in range(0, len(xt), 1024)])[:, 0]

    b2 = keras.models.load_model(ROOT / cfg["b2_model"], compile=False)
    inker = keras.Model(b2.input, b2.get_layer("static_hio").output[0])
    probs = np.concatenate([np.asarray(b2.predict_on_batch(xt[i:i + 1024])) for i in range(0, len(xt), 1024)])
    ink = np.concatenate([np.asarray(inker.predict_on_batch(xt[i:i + 1024])) for i in range(0, len(xt), 1024)])

    pair = probs[:, F] + probs[:, K]
    amb = np.minimum(probs[:, F], probs[:, K]) / np.maximum(pair, 1e-7)
    rows = np.flatnonzero((pair > 0.45) & (amb > 0.025) & (junk < 0.5))
    out = probs.copy()
    exact = 0
    if len(rows):
        starts = np.concatenate([refine(xt[rows][i:i + BLOCK], ink[rows][i:i + BLOCK]).numpy()
                                 for i in range(0, len(rows), BLOCK)])
        images, err = (t.numpy() for t in solve_rows(xt[rows], starts))
        ok = err < 2e-6
        exact = int(ok.sum())
        if ok.any():
            out[rows[ok]] = correct(images[ok], probs[rows[ok]], *weights)

    before, after = CLASSES[probs.argmax(1)], CLASSES[out.argmax(1)]
    bo, ao = before == tt, after == tt

    def fk(p, m):
        return int(np.sum(m & np.isin(tt, ["f", "k"]) & np.isin(p, ["f", "k"]) & (p != tt)))

    d = ao.astype(int) - bo.astype(int)
    rng = np.random.default_rng(19)
    boot = np.array([d[rng.integers(0, len(d), len(d))].sum() for _ in range(10000)])
    conf = np.zeros((9, 9), int)
    np.add.at(conf, (np.searchsorted(CLASSES, tt), out.argmax(1)), 1)
    n, nn = len(tt), int(nonjunk.sum())
    result = dict(
        plan=str(PLAN.relative_to(ROOT)), plan_sha256=sha(PLAN), started_utc=started,
        finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        checks=checks,
        device=tf.config.experimental.get_device_details(tf.config.list_physical_devices("GPU")[0])["device_name"],
        primary=dict(model="B2 seed 19 + grid f/k step", correct=int(ao.sum()), n=n, acc_all=float(ao.mean()),
                     ci95_wilson=wilson(int(ao.sum()), n)),
        nonjunk=dict(correct=int(ao[nonjunk].sum()), n=nn, acc_nonjunk=float(ao[nonjunk].mean()),
                     ci95_wilson=wilson(int(ao[nonjunk].sum()), nn)),
        b2_alone_same_pass=dict(correct=int(bo.sum()), acc_all=float(bo.mean()),
                                nonjunk_correct=int(bo[nonjunk].sum()),
                                note="B2 parent probabilities from this same pass; already reported as 87.69%"),
        paired=dict(fixed=int((ao & ~bo).sum()), broken=int((bo & ~ao).sum()), net=int(d.sum()),
                    bootstrap95_images=[float(v) for v in np.percentile(boot, [2.5, 97.5])]),
        fk_errors=dict(before_all=fk(before, np.ones(n, bool)), after_all=fk(after, np.ones(n, bool)),
                       before_nonjunk=fk(before, nonjunk), after_nonjunk=fk(after, nonjunk)),
        triggered=int(len(rows)), solved_exact=exact,
        confusion_after_rows_true_cols_pred=conf.tolist(),
    )
    with open(RESULT, "x") as fh:  # write once; never overwrite
        fh.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("primary", "nonjunk", "b2_alone_same_pass", "paired", "fk_errors",
                                             "triggered", "solved_exact")}, indent=1))


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print("seconds", round(time.perf_counter() - t0, 1))
