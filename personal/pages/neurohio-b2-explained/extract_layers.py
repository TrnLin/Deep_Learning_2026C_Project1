"""Layer-by-layer details for the clickable diagrams: every layer's settings and, for the page's 15 examples,
what selected layers produce. Writes src_data/layers_detail.json. Run after extract.py, the same way:

    cd <research worktree>
    CUDA_VISIBLE_DEVICES= PYTHONPATH=src:scripts/research <main checkout>/.venv/bin/python3 <this folder>/extract_layers.py

Feature maps are stored as 8-bit images, scaled per channel (lo, hi given), for display only.
"""
import base64
import json
import sys
from pathlib import Path

import keras
import numpy as np

import neuro_physics_hio  # noqa: F401
from p1.data import load_data, make_split

HERE = Path(__file__).resolve().parent
RUN = "runs/research/fair100_b2_nhio_153k_100ep_s19"
TAPS = {
    "init": ["activation_7", "activation_8", "activation_10", "activation_12", "conv2d_6", "average_pooling2d", "activation_13",
             "global_average_pooling2d", "concatenate_2", "dense", "log_range", "reshape_7", "conv2d_8", "activation_15"],
    "enc": ["dense_4", "max_pooling2d", "dense_6", "max_pooling2d_1", "dense_8", "max_pooling2d_2"],
    "spec": ["max_pooling2d_3", "max_pooling2d_4", "max_pooling2d_5"],
}
CFG_KEYS = ("kernel_size", "strides", "filters", "units", "activation", "use_bias", "padding", "pool_size", "rate", "scale", "offset", "cropping")


def f32b64(a):
    return base64.b64encode(np.ascontiguousarray(a, np.float32).tobytes()).decode()


def layer_info(model):
    rows = []
    for l in model.layers:
        if isinstance(l, keras.layers.InputLayer):
            continue
        node = l._inbound_nodes[0]
        ins = [t._keras_history[0].name for t in node.input_tensors]
        in_shapes = [tuple(t.shape[1:]) for t in node.input_tensors]
        cfg = {k: v for k, v in l.get_config().items() if k in CFG_KEYS}
        rows.append({"name": l.name, "type": type(l).__name__, "shape": list(l.output.shape[1:]), "in": ins,
                     "in_shape": [list(s) for s in in_shapes],
                     "tr": int(sum(int(np.prod(w.shape)) for w in l.trainable_weights)),
                     "nt": int(sum(int(np.prod(w.shape)) for w in l.non_trainable_weights)), "cfg": cfg})
    return rows


def pack(arr):
    """(B, ...) activations -> per example: vector as list, or (C, H, W) uint8 + per-channel ranges."""
    out = []
    for a in arr:
        if a.ndim == 1:
            out.append({"v": np.round(a, 4).tolist()})
            continue
        a = a.reshape(a.shape[0], a.shape[1], -1).transpose(2, 0, 1)  # (C, H, W)
        lo = a.min(axis=(1, 2)); hi = a.max(axis=(1, 2))
        q = np.round((a - lo[:, None, None]) / np.maximum(hi - lo, 1e-12)[:, None, None] * 255).astype(np.uint8)
        out.append({"q": base64.b64encode(q.tobytes()).decode(), "lo": np.round(lo, 4).tolist(), "hi": np.round(hi, 4).tolist(),
                    "c": int(a.shape[0]), "h": int(a.shape[1]), "w": int(a.shape[2])})
    return out


def main():
    page = json.loads((HERE / "src_data/page_data.json").read_text())
    X, letters = load_data("student_dataset.npz")
    Xv = X[make_split(letters).val].astype(np.float32)
    idx = [e["idx"] for e in page["examples"]]
    dec = lambda s: np.frombuffer(base64.b64decode(s), np.float32).reshape(32, 32)
    x = Xv[idx]
    assert np.allclose(x, np.stack([dec(e["x"]) for e in page["examples"]])), "examples do not match page_data.json"
    srec = np.stack([dec(e["srec"]) for e in page["examples"]])
    err = np.array([[e["rt_err"]] for e in page["examples"]], np.float32)

    # model_clean.keras: the same trained weights without the Reader's reshape round trip (reshape_12);
    # made by scripts/research/clean_b2_reshape.py, predictions unchanged
    model_path = sys.argv[1] if len(sys.argv) > 1 else f"{RUN}/model_clean.keras"  # or the adopted fine-tune export
    full = keras.models.load_model(model_path, compile=False)
    init = [l for l in full.layers if l.name.startswith("init")][0]
    cls = [l for l in full.layers if l.name.startswith("cls")][0]
    enc = cls.get_layer("digit_encoder")

    acts = {}
    m = keras.Model(init.input, [init.get_layer(n).output for n in TAPS["init"]])
    for n, a in zip(TAPS["init"], m.predict_on_batch(x)):
        acts["init/" + n] = pack(np.asarray(a))
    m = keras.Model(enc.input, [enc.get_layer(n).output for n in TAPS["enc"]])
    for n, a in zip(TAPS["enc"], m.predict_on_batch(srec[..., None])):
        acts["enc/" + n] = pack(np.asarray(a))
    m = keras.Model(cls.inputs, [cls.get_layer(n).output for n in TAPS["spec"]])
    for n, a in zip(TAPS["spec"], m.predict_on_batch([srec, x, err])):
        acts["spec/" + n] = pack(np.asarray(a))

    # real weights of the brightness head, for the "190 -> 24" picture
    W = {}
    for n in ("dense", "m_delta"):
        k, b = init.get_layer(n).get_weights()
        W[n] = {"k": np.round(k, 5).tolist(), "b": np.round(b, 5).tolist()}
    sw = lambda z: z / (1 + np.exp(-z))
    xin = np.array([a["v"] for a in acts["init/concatenate_2"]])
    h = sw(xin @ np.array(W["dense"]["k"]) + np.array(W["dense"]["b"]))
    print("dense recomputed from weights matches tap:", np.allclose(h, [a["v"] for a in acts["init/dense"]], atol=2e-3))
    mh = h @ np.array(W["m_delta"]["k"])[:, 0] + W["m_delta"]["b"][0]
    print("log_range layer:", init.get_layer("log_range").get_config())
    print("m_delta + offset vs log_range tap:", np.round(mh[:4], 4), [round(a["v"][0], 4) for a in acts["init/log_range"]][:4])

    out = {"init": layer_info(init), "enc": layer_info(enc), "cls": layer_info(cls), "acts": acts, "w": W}
    path = HERE / "src_data/layers_detail.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", path, path.stat().st_size // 1024, "KB")
    m_hat = [a["v"][0] for a in acts["init/log_range"]]
    print("log_range taps match page_data m_hat:", np.allclose(m_hat, [e["m_hat"] for e in page["examples"]], atol=1e-2))


if __name__ == "__main__":
    main()
