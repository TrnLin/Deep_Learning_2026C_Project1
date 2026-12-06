"""Rebuild the trained B2 model without the Reader's reshape round trip (32x32 -> 32x32x1 -> 32x32 before the
180-degree turn), copy the trained weights over, check that nothing changed, and save model_clean.keras.

    cd <research worktree>
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts/research <main checkout>/.venv/bin/python3 scripts/research/clean_b2_reshape.py [run_dir]

No training. The original model.keras is left untouched.
"""
import sys
from pathlib import Path

import keras
import numpy as np

import neuro_physics_hio as nph
from p1.data import encode_labels, load_data, make_split

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/research/fair100_b2_nhio_153k_100ep_s19")
PRESET = "v3_153k_pro"
BS = 1024


def n_trainable(m):
    return int(sum(int(np.prod(w.shape)) for w in m.trainable_weights))


def round_trip_reshapes(cls):
    """Reshape layers that turn a 32x32x1 tensor back into 32x32 (the step being removed)."""
    out = []
    for l in cls.layers:
        if isinstance(l, keras.layers.Reshape):
            shp_in = tuple(l._inbound_nodes[0].input_tensors[0].shape[1:])
            if shp_in == (32, 32, 1) and tuple(l.output.shape[1:]) == (32, 32):
                out.append(l.name)
    return out


def batched(fn, *arrays):
    parts = [fn(*[a[i:i + BS] for a in arrays]) for i in range(0, len(arrays[0]), BS)]
    if isinstance(parts[0], (list, tuple)):
        return [np.concatenate([np.asarray(p[k]) for p in parts]) for k in range(len(parts[0]))]
    return np.concatenate([np.asarray(p) for p in parts])


def main():
    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    x = X[split.val].astype(np.float32)
    y = encode_labels(letters)[split.val]

    old = keras.models.load_model(RUN / "model.keras", compile=False)
    init = [l for l in old.layers if l.name.startswith("init")][0]
    cls = [l for l in old.layers if l.name.startswith("cls")][0]
    hio = [l for l in old.layers if isinstance(l, nph.StaticMultiStartHIOLayer)][0]

    # 1. the clean Reader: the saved Reader's own layer list with reshape_12 deleted and the turn's first matrix
    #    fed straight from s_rec, so every other layer keeps its trained name; then the same trained weights
    cfg = cls.get_config()
    rt = [l["name"] for l in cfg["layers"] if l["class_name"] == "Reshape"
          and any(n["args"][0]["config"]["keras_history"][0] == "reshape_11" for n in l["inbound_nodes"])]
    assert rt == ["reshape_12"], rt
    cfg["layers"] = [l for l in cfg["layers"] if l["name"] != "reshape_12"]
    rot = [l for l in cfg["layers"] if l["name"] == "cls_rot180_c"][0]
    hist = rot["inbound_nodes"][0]["args"][0]["config"]
    assert hist["keras_history"][0] == "reshape_12"
    hist["keras_history"] = ["s_rec", 0, 0]
    new_cls = keras.Model.from_config(cfg)
    assert nph.PRESETS[PRESET]["cls_cfg"]["digit_w"] == 20
    ow = cls.get_weights()
    assert [w.shape for w in ow] == [w.shape for w in new_cls.get_weights()], "weight lists differ"
    new_cls.set_weights(ow)
    J = np.eye(32, dtype=np.float32)[::-1]
    for n in ("cls_rot180_c", "cls_rot180_r"):
        assert np.array_equal(new_cls.get_layer(n).get_weights()[0], J), n

    inp = keras.Input((32, 32), name="spectrum")
    io = init(inp)
    s, e = hio([inp, io["s0"], io["log_range"]])
    new = keras.Model(inp, new_cls([s, inp, e]), name=old.name)

    print("round-trip reshapes  old:", round_trip_reshapes(cls), " new:", round_trip_reshapes(new_cls))
    print("Reader layers        old:", len(cls.layers), " new:", len(new_cls.layers))
    names_old = [l.name for l in cls.layers if l.name != "reshape_12"]
    print("other layer names identical:", names_old == [l.name for l in new_cls.layers])
    print("trainable weights    old:", n_trainable(old), " new:", n_trainable(new))

    # 2. Reader alone on identical inputs: must be bit-for-bit equal
    probe = keras.Model(old.input, [old.get_layer(hio.name).output[0], old.get_layer(hio.name).output[1]])
    s_val, e_val = batched(probe.predict_on_batch, x)
    p_old = batched(lambda a, b, c: cls.predict_on_batch([a, b, c]), s_val, x, e_val)
    p_new = batched(lambda a, b, c: new_cls.predict_on_batch([a, b, c]), s_val, x, e_val)
    print(f"Reader, same inputs: identical={np.array_equal(p_old, p_new)}  max|diff|={np.abs(p_old - p_new).max():.3g}"
          f"  labels changed={int((p_old.argmax(1) != p_new.argmax(1)).sum())}")

    # 3. whole model, end to end
    f_old = batched(old.predict_on_batch, x)
    f_new = batched(new.predict_on_batch, x)
    print(f"whole model: correct old={int((f_old.argmax(1) == y).sum())} new={int((f_new.argmax(1) == y).sum())} of {len(y)}"
          f"  labels changed={int((f_old.argmax(1) != f_new.argmax(1)).sum())}")

    # 4. save, reload, check again
    out = RUN / "model_clean.keras"
    new.save(out)
    back = keras.models.load_model(out, compile=False)
    back_cls = [l for l in back.layers if l.name.startswith("cls")][0]
    p_back = batched(lambda a, b, c: back_cls.predict_on_batch([a, b, c]), s_val, x, e_val)
    print(f"saved {out}; reloaded Reader identical={np.array_equal(p_old, p_back)}; round-trip reshapes: {round_trip_reshapes(back_cls)};"
          f" trainable={n_trainable(back)}")


if __name__ == "__main__":
    main()
