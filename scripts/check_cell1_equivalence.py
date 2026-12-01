"""Check that the reduced notebook's Cell 1 defines the submitted model (NeuroHIO B2), without training it.

    CUDA_VISIBLE_DEVICES=0 python3 scripts/check_cell1_equivalence.py [--sources-cache PATH]

Cell 1's definitions (its code up to the "# ---- Run ----" line) are executed, and each part is compared:
1. split: indices and fingerprint (ce1ae4ceb3b1) against p1.data;
2. junk detector: out-of-fold training scores against p1.junk, and the flagged count (2,215);
3. training rows (only with --sources-cache, the cached retrieved digits of the training part): 20,988 trusted
   digits for the Guesser and 18,653 rows kept for the teachers and the Reader;
4. model: the Guesser, Fixer and Reader built by Cell 1 against the submitted file: trainable weights (51,582 +
   107,727 = 159,309), every layer's class and settings in order, and the fixed Fourier and turn matrices;
5. forward pass: Cell 1's model with the file's weights gives the file's probabilities on 1,024 validation images,
   and Cell 1's predict_fn on the file gives the validation count in second_proposal_model.json (within 5 labels,
   because GPU runs of this model differ by a few labels);
6. the custom layer's code is the same text in Cell 1 and in Cell 2.
The submitted file is exports/second_proposal_model/second_proposal_model.keras (uploaded as
s4043097_project1_model.keras). The hold-out test part is never predicted, scored or read out.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
NOTEBOOK = REPO / "submission" / "s4043097_project1_reduced_notebook.ipynb"
EXPORT = REPO / "exports" / "second_proposal_model"
MARKER = "# ---- Run ----"
LAYER = '@keras.saving.register_keras_serializable(package="p1_hio")'


def cells():
    import nbformat

    return [c.source for c in nbformat.read(NOTEBOOK, as_version=4).cells if c.cell_type == "code"]


def layer_text(code):
    """The custom layer's class, from its decorator to the next top-level statement."""
    start = code.index(LAYER)
    lines = code[start:].splitlines()
    end = next(i for i, line in enumerate(lines[2:], 2) if line and not line[0].isspace())
    return "\n".join(lines[:end]).rstrip()


def flat_layers(model, keras):
    out = []
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            out += flat_layers(layer, keras)
        else:
            config = {k: str(v) for k, v in layer.get_config().items() if k not in ("name", "kernel_initializer")}
            out.append((type(layer).__name__, config))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sources-cache", type=Path, help="npz with sources, error and log_range of the training part")
    args = parser.parse_args()

    import numpy as np

    cell1, cell2, _ = cells()
    scope = {}
    exec(compile(cell1[:cell1.index(MARKER)], "cell1-definitions", "exec"), scope)
    keras, tf = scope["keras"], scope["tf"]
    from p1.data import load_data, make_split
    from p1.junk import junk_scores_for_split

    results = []
    check = lambda name, ok, detail="": (results.append(bool(ok)),  # noqa: E731
                                         print(f"[{'ok' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else "")))

    X, letters = load_data(REPO / "student_dataset.npz")
    split = make_split(letters)
    train, val, test = scope["make_split"](letters)
    fingerprint = scope["split_fingerprint"](train, val, test)
    check("split equals p1.data.make_split", np.array_equal(train, split.train) and np.array_equal(val, split.val)
          and fingerprint == split.fingerprint() == scope["SPLIT_FINGERPRINT"], fingerprint)
    del test  # never used

    oof, _ = scope["fit_junk_detector"](X[train], letters[train], scope["SEED"], **scope["JUNK_PARAMS"])
    reference = junk_scores_for_split(X, letters, split, use_cache=False)["train"]
    flagged = int((oof > scope["JUNK_THRESHOLD"]).sum())
    check("junk scores equal p1.junk", np.allclose(oof, reference, atol=1e-6), f"{flagged:,} flagged")

    if args.sources_cache:
        with np.load(args.sources_cache) as z:
            sources, error = z["sources"].astype(np.float32), z["error"]
        trusted = error <= scope["MAX_ROUND_TRIP"]
        keep = (oof <= scope["JUNK_THRESHOLD"]) & (scope["thin_axis"](sources) >= scope["THIN_MIN"])
        check("training rows", (int(trusted.sum()), int(keep.sum())) == (20988, 18653),
              f"{trusted.sum():,} trusted, {keep.sum():,} kept")

    record = json.loads((EXPORT / "second_proposal_model.json").read_text())["models"][0]
    submitted = keras.models.load_model(EXPORT / record["file"], compile=False)
    keras.utils.set_random_seed(scope["SEED"])
    guesser, reader = scope["build_guesser"](**scope["GUESSER"]), scope["build_reader"](**scope["READER"])
    model = scope["assemble"](guesser, reader)
    count = lambda weights: int(sum(int(np.prod(w.shape)) for w in weights))  # noqa: E731
    sizes = (count(guesser.trainable_weights), count(reader.trainable_weights), count(model.trainable_weights))
    check("trainable weights", sizes == (51582, 107727, 159309) and sizes[2] == count(submitted.trainable_weights),
          f"Guesser {sizes[0]:,} + Reader {sizes[1]:,} = {sizes[2]:,}")
    mine, theirs = flat_layers(model, keras), flat_layers(submitted, keras)
    check("layers: same classes and settings in order", mine == theirs, f"{len(mine)} layers")
    shapes = lambda m: [(tuple(w.shape), w.trainable) for w in m.weights]  # noqa: E731
    check("weights: same shapes in order", shapes(model) == shapes(submitted), f"{len(model.weights)} tensors")
    fixed = [(a.numpy(), b.numpy()) for a, b in zip(model.weights, submitted.weights)
             if not a.trainable and a.path.endswith("kernel")]
    check("fixed Fourier and turn matrices identical", all(np.array_equal(a, b) for a, b in fixed), f"{len(fixed)}")
    check("Fixer settings", model.get_layer("static_hio").get_config() | {"name": 0, "dtype": 0}
          == submitted.get_layer("static_hio").get_config() | {"name": 0, "dtype": 0}, str(scope["FIXER"]))

    model.set_weights(submitted.get_weights())
    sample = X[val][:1024]
    gap = float(np.abs(np.asarray(model.predict_on_batch(sample)) - np.asarray(submitted.predict_on_batch(sample))).max())
    check("Cell 1's model with the file's weights gives the file's probabilities", gap < 1e-5, f"max gap {gap:.1e}")
    scope["model"] = submitted
    correct = int((scope["predict_fn"](X[val]) == letters[val]).sum())
    device = "check_gpu" if tf.config.list_physical_devices("GPU") else "check_cpu"
    check("Cell 1's predict_fn on the submitted file", abs(correct - record[device]["correct"]) <= 5,
          f"{correct:,} / {len(val):,}; recorded {record[device]['correct']:,} ({device})")
    check("the custom layer is the same text in Cell 1 and Cell 2", layer_text(cell1) == layer_text(cell2),
          f"{len(layer_text(cell1).splitlines())} lines")

    print(f"\n{sum(results)} of {len(results)} checks pass.")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
