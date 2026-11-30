"""Paired comparison of 22- and 26-pixel HIO support on given and noisy spectra."""
import argparse
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from p1.data import encode_labels, load_data, make_split
from p1.phase import MAX_ROUND_TRIP, spectrum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sources_val", type=Path)
    parser.add_argument("junk_scores", type=Path)
    parser.add_argument("--data", default="student_dataset.npz")
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkpoint.resolve().parent))
    import second_proposal_hio

    model = keras.models.load_model(args.checkpoint, compile=False)
    init, fixer, reader = model.layers[1:]
    images, letters = load_data(args.data)
    split = make_split(letters)
    if any(split.fingerprint() not in p.name for p in (args.sources_val, args.junk_scores)):
        raise ValueError("Expected reconstruction and junk-score caches for this split")
    with np.load(args.sources_val) as s, np.load(args.junk_scores) as j:
        eligible = np.flatnonzero((s["error"] <= MAX_ROUND_TRIP) & (j["val"] <= 0.5))
        rows = np.random.default_rng(19).choice(eligible, 1024, replace=False)
        source = s["sources"][rows].astype("float32")

    indices = split.val[rows]
    labels = encode_labels(letters[indices])
    noise = tf.random.stateless_normal(source.shape, [42, 19], stddev=0.05)
    conditions = [images[indices], spectrum(tf.maximum(source + noise, 0))]
    correct = []
    for box in [22, 26]:
        config = dict(fixer.get_config(), box=box)
        layer = second_proposal_hio.StaticMultiStartHIOLayer.from_config(config)

        @tf.function(jit_compile=True)
        def predict(x):
            start = init(x, training=False)
            g, err = layer([x, start["s0"], start["log_range"]])
            return reader([g, x, err], training=False), err

        outputs = []
        for condition in conditions:
            probs, err = predict(tf.constant(condition))
            outputs.append(probs.numpy().argmax(1) == labels)
            print("box", box, "correct", outputs[-1].sum(), "median e", np.median(err.numpy()))
        correct.append(np.array(outputs))
    a, b = correct
    print("gains", (~a & b).sum(1), "losses", (a & ~b).sum(1))


if __name__ == "__main__":
    main()
