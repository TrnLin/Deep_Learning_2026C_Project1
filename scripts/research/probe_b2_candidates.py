"""Compare the frozen B2 Reader on the best two of the seven existing HIO starts."""
import argparse
import json
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from p1.data import encode_labels, load_data, make_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="B2 export, beside second_proposal_hio.py")
    parser.add_argument("junk_scores", type=Path, help="split-matched junk-score NPZ")
    parser.add_argument("--data", default="student_dataset.npz")
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkpoint.resolve().parent))
    import second_proposal_hio  # registers the saved custom layer

    model = keras.models.load_model(args.checkpoint, compile=False)
    init, fixer, reader = model.layers[1:]
    images, letters = load_data(args.data)
    split = make_split(letters)
    images = images[split.val]
    labels = encode_labels(letters[split.val])
    if split.fingerprint() not in args.junk_scores.name:
        raise ValueError("Expected junk scores for the validation split")
    with np.load(args.junk_scores) as data:
        clean = data["val"] <= 0.5

    @tf.function(jit_compile=True)
    def predict(x):
        starts = init(x, training=False)
        # Capture the two batches of candidate images inside the original search.
        candidates = []
        original = fixer._run_hio

        def capture(*args):
            result = original(*args)
            candidates.append(tf.reshape(result, [tf.shape(x)[0], -1, 32, 32]))
            return result

        fixer._run_hio = capture
        try:
            winner, err = fixer.call([x, starts["s0"], starts["log_range"]])
        finally:
            fixer._run_hio = original
        bank = tf.concat(candidates, axis=1)
        flat = tf.reshape(bank, [-1, 32, 32])
        specs = tf.reshape(fixer._spec(flat), tf.shape(bank))
        errors = tf.sqrt(tf.reduce_mean(tf.square(specs - x[:, None]), axis=(2, 3)))
        idx = tf.argsort(errors, axis=1, stable=True)[:, 1]
        second = fixer._centre(tf.gather(bank, idx, batch_dims=1))
        e2 = tf.gather(errors, idx, batch_dims=1)[:, None]
        return reader([winner, x, err], training=False), reader([second, x, e2], training=False)

    pairs = [predict(tf.constant(images[i:i + 1024])) for i in range(0, len(images), 1024)]
    best, second = (np.concatenate(parts) for parts in zip(*pairs))
    a, b = best.argmax(1), second.argmax(1)
    mix = (best + second).argmax(1)
    for name, mask in (("all", np.ones(len(labels), bool)), ("nonjunk", clean)):
        right = (a == labels) & mask
        wrong = (a != labels) & mask
        print(json.dumps(dict(group=name, n=int(mask.sum()), best=int(right.sum()),
                              disagree=int(((a != b) & mask).sum()),
                              runner_up_rescues=int((wrong & (b == labels)).sum()),
                              runner_up_breaks=int((right & (b != labels)).sum()),
                              mean_rescues=int((wrong & (mix == labels)).sum()),
                              mean_breaks=int((right & (mix != labels)).sum()))))


if __name__ == "__main__":
    main()
