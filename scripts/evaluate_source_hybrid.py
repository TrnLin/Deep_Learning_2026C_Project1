"""hybrid_cnn on the source-domain base: the three source-augmented width-32 CNNs (seeds 19, 20, 21, probability
average) plus the add-ons that helped the rotation base. Run from the project root with PYTHONPATH=src.

    python scripts/evaluate_source_hybrid.py train <gpu>       # f/k experts with source-domain augmentation
    python scripts/evaluate_source_hybrid.py evaluate <gpu> OLD_PROJECT
                                                               # validation, package, reload check, timing

f/k expert: as scripts/evaluate_fk_specialist.py (cnn_base width 32 with a 2-way head, the f and k images of the
cleaned training split, label smoothing 0.05, 100-epoch cosine), but trained with the source-domain augmentation
of the base members. The routing rule is the earlier fixed one (combine() in evaluate_fk_specialist.py): when the
base's top class is f or k, the f/k probabilities are the mean of the base pair (renormalised) and the expert.

Fixed before looking at the results, so that no seed is picked on validation: the candidate is the base plus the
mean of the three source-trained experts. Single experts, the earlier rotation-trained experts (from OLD_PROJECT's
runs/, the worktree where they were trained) and ±5° test-time views are reported for comparison only. Views are
not packaged: they would need rotation inside the model.
Writes results/source-hybrid-validation.json, runs/fk_expert_source/ and runs/hybrid_cnn_source_fk/model.keras.
The hold-out test part is never read.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from p1.config import select_gpu

STAGE = sys.argv[1]
if STAGE == "time":
    select_gpu(None if sys.argv[3] == "cpu" else int(sys.argv[3]))
else:
    select_gpu(int(sys.argv[2]))

import keras  # noqa: E402
import numpy as np  # noqa: E402

SOURCE = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
MEMBERS = {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5",
           21: "20261120-172956_cnn_base_3b2c2f83"}
SEEDS = (19, 20, 21)
BATCH = 128  # as the earlier ensemble benchmarks (results/ensemble-package-validation.json)
EXPERTS = Path("runs/fk_expert_source")
PACKAGE = Path("runs/hybrid_cnn_source_fk")


def time_model(path):
    """Median time for the 4,500 validation images at batch 128 and single-image latency, as the earlier benchmarks."""
    from p1.data import load_data, make_split
    from p1.measure import environment_info, time_inference
    from p1.predict import make_predict_fn

    X, letters = load_data("student_dataset.npz")
    images = X[make_split(letters).val]
    model = keras.models.load_model(path, compile=False)
    timing = time_inference(make_predict_fn(model, BATCH), images)
    timing["batch_size"] = BATCH
    env = environment_info()
    timing["device"] = env["gpu"] or env["cpu"]
    return timing


if STAGE == "time":
    print(json.dumps(time_model(sys.argv[2])))
    raise SystemExit

from keras import layers  # noqa: E402

from p1.config import CLASSES, JUNK_THRESHOLD  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402

F, K = CLASSES.index("f"), CLASSES.index("k")
PAIR = [F, K]
X, letters = load_data("student_dataset.npz")
split = make_split(letters)
assert split.fingerprint() == "ce1ae4ceb3b1"
labels = encode_labels(letters)
junk = junk_scores_for_split(X, letters, split)

if STAGE == "train":
    from p1.models.cnn import cnn_base
    from p1.phase import MAX_ROUND_TRIP, sources_for_training
    from p1.train import set_seeds, train_model

    found = sources_for_training(X, split)
    rows = np.flatnonzero((junk["train"] <= JUNK_THRESHOLD) & np.isin(labels[split.train], PAIR))
    train = split.train[rows]
    target = (labels[train] == K).astype("int32")
    sources = {"sources": found["sources"][rows], "trusted": found["error"][rows] <= MAX_ROUND_TRIP}
    print(f"expert training images: {len(train)} (f {int((target == 0).sum())}, k {int(target.sum())})", flush=True)
    EXPERTS.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        keras.backend.clear_session()
        set_seeds(seed)
        base = cnn_base(width=32)
        expert = keras.Model(base.input, layers.Dense(2, activation="softmax")(base.layers[-2].output),
                             name="fk_expert")
        fit = train_model(expert, X[train], target, epochs=100, batch_size=BATCH, schedule="cosine", augment=SOURCE,
                          label_smoothing=0.05, seed=seed, sources=sources)
        expert.save(EXPERTS / f"expert-{seed}.keras")
        print(f"seed {seed}: final training accuracy {fit['history']['accuracy'][-1]:.4f}, "
              f"{fit['train_seconds']:.0f} s", flush=True)
    raise SystemExit

# ---- evaluate ----------------------------------------------------------------------------------------------------
import tensorflow as tf  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_fk_specialist import combine  # noqa: E402
from p1.augment import rotate, settle  # noqa: E402
from p1.measure import count_macs  # noqa: E402
from p1.predict import predict_proba  # noqa: E402

old = Path(sys.argv[3])
images, truth = X[split.val], labels[split.val]
clean = junk["val"] <= JUNK_THRESHOLD


def load(path, name=None):
    model = keras.models.load_model(path, compile=False)
    if name:
        model.name = name
    return model


members = {s: load(Path("runs") / run / "model.keras", f"cnn_seed_{s}") for s, run in MEMBERS.items()}
experts = {s: load(EXPERTS / f"expert-{s}.keras", f"fk_expert_source_{s}") for s in SEEDS}
old_experts = {19: load(old / "runs/fk_expert_seeds/expert-19.keras"), 20: load(old / "runs/fk_expert_seeds/expert-20.keras"),
               21: load(old / "runs/hybrid_cnn_fk_specialist/model.keras").get_layer("fk_expert")}


def views(x, degrees):
    out = []
    for start in range(0, len(x), BATCH):
        batch = tf.convert_to_tensor(x[start:start + BATCH])
        out.append(settle(rotate(batch, tf.fill([len(batch)], np.float32(np.deg2rad(degrees))))).numpy())
    return np.concatenate(out)


base = np.mean([predict_proba(m, images, BATCH) for m in members.values()], axis=0)
base_views = np.mean([predict_proba(m, v, BATCH) for m in members.values() for v in (images, views(images, -5), views(images, 5))], axis=0)
reference = base.argmax(1)
base_ok = reference == truth


def routed_rule(probabilities, expert_probs):
    """Fixed 50/50 rule on the images whose top class is f or k; expert_probs (N, 2) for all images."""
    pred = probabilities.argmax(1)
    routed = np.isin(pred, PAIR)
    pair = probabilities[routed][:, PAIR]
    pooled = pair / pair.sum(axis=1, keepdims=True) + expert_probs[routed]
    pred[routed] = np.array(PAIR)[pooled.argmax(1)]
    return pred, int(routed.sum())


def score(pred, routed=None):
    ok = pred == truth
    return {"correct": int(ok.sum()), "acc_all": float(ok.mean()), "nonjunk_correct": int(ok[clean].sum()),
            "acc_nonjunk": float(ok[clean].mean()), "fixed_vs_base": int((ok & ~base_ok).sum()),
            "lost_vs_base": int((~ok & base_ok).sum()),
            "nonjunk_f_as_k": int((clean & (truth == F) & (pred == K)).sum()),
            "nonjunk_k_as_f": int((clean & (truth == K) & (pred == F)).sum()), "routed": routed}


new_p = {s: predict_proba(e, images, BATCH) for s, e in experts.items()}
old_p = {s: predict_proba(e, images, BATCH) for s, e in old_experts.items()}
variants = {"base": score(reference)}
for tag, probs in (("source expert", new_p), ("rotation expert", old_p)):
    for s, p in probs.items():
        variants[f"base + {tag} {s}"] = score(*routed_rule(base, p))
    variants[f"base + mean of 3 {tag}s"] = score(*routed_rule(base, np.mean(list(probs.values()), axis=0)))
variants["base, ±5° views"] = score(base_views.argmax(1))
variants["base, ±5° views + mean of 3 source experts"] = score(*routed_rule(base_views, np.mean(list(new_p.values()), axis=0)))
for name, v in variants.items():
    print(f"{name:<46} {v['correct']} / {len(truth)} = {v['acc_all']:.2%}   non-junk {v['acc_nonjunk']:.2%}   "
          f"fixed {v['fixed_vs_base']:>2} lost {v['lost_vs_base']:>2}   f→k {v['nonjunk_f_as_k']} k→f {v['nonjunk_k_as_f']}",
          flush=True)

# Package the base and the fixed candidate, check the reload, time both on this GPU and on the CPU.
inputs = keras.Input((32, 32), name="spectrum")
base_model = keras.Model(inputs, layers.Average()([m(inputs, training=False) for m in members.values()]),
                         name="source_ensemble")
expert_in = keras.Input((32, 32))
mean_expert = keras.Model(expert_in, layers.Average()([e(expert_in, training=False) for e in experts.values()]),
                          name="mean_fk_expert_source")
system = combine(base_model, mean_expert)
PACKAGE.mkdir(parents=True, exist_ok=True)
paths = {"base": PACKAGE / "source_ensemble.keras", "candidate": PACKAGE / "model.keras"}
base_model.save(paths["base"])
system.save(paths["candidate"])
expected = {"base": reference, "candidate": routed_rule(base, np.mean(list(new_p.values()), axis=0))[0]}
package = {}
for name, path in paths.items():
    loaded = load(path)
    probs = predict_proba(loaded, images, BATCH)
    package[name] = {"bytes": path.stat().st_size, "parameters": int(loaded.count_params()),
                     "trainable": int(sum(np.prod(w.shape) for w in loaded.trainable_weights)),
                     "macs": int(count_macs(loaded)),
                     "reload_label_disagreements": int((probs.argmax(1) != expected[name]).sum()),
                     "max_probability_sum_error": float(np.abs(probs.sum(axis=1) - 1).max())}
env = dict(os.environ, PYTHONPATH="src", TF_CPP_MIN_LOG_LEVEL="3")
for name, path in paths.items():
    for device in (sys.argv[2], "cpu"):
        out = subprocess.run([sys.executable, __file__, "time", str(path), device], env=env, capture_output=True,
                             text=True, check=True).stdout.strip().splitlines()[-1]
        package[name]["timing_" + ("cpu" if device == "cpu" else "gpu")] = json.loads(out)
    print(f"{name}: {package[name]['parameters']:,} parameters, {package[name]['bytes'] / 1e6:.2f} MB, "
          f"reload disagreements {package[name]['reload_label_disagreements']}, "
          f"GPU {package[name]['timing_gpu']['total_ms_median']:.0f} ms, CPU {package[name]['timing_cpu']['total_ms_median']:.0f} ms "
          f"(4,500 images, batch {BATCH})", flush=True)

result = {"split": split.fingerprint(), "validation": len(truth), "nonjunk": int(clean.sum()),
          "members": MEMBERS, "expert_augment": SOURCE, "candidate": "base + mean of 3 source experts",
          "rule": "base top-1 f or k: mean of the renormalised base f/k pair and the expert; otherwise base",
          "old_experts_from": str(old), "variants": variants, "package": package}
Path("results/source-hybrid-validation.json").write_text(json.dumps(result, indent=2) + "\n")
print("wrote results/source-hybrid-validation.json")
