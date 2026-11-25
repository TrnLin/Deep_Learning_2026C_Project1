"""Build conv_block_explained.html: one block (Conv 3x3 -> BatchNorm -> ReLU) of the width-32 cnn_base.

Run from this folder (plain python3, no packages needed):
    python3 build.py && node src/test.js
Reads ../cnn-w32-explained/src_data/page_data.json (trained weights and 60 validation images of run
20261120-172448_cnn_base_7abc102c; rebuild that page first if the model changes), keeps only the first two
conv blocks, and inlines src/style.css, src/core.js and src/app_*.js into src/template.html. Also writes src/data.json
for the node test.
"""
import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "cnn-w32-explained/src_data/page_data.json"


def main():
    full = json.loads(SRC.read_text())
    raw = base64.b64decode(full["weights"])
    assert len(raw) == 4 * full["n_weights"]
    assert full["convs"][0] == {"cin": 1, "cout": 32} and full["convs"][1] == {"cin": 32, "cout": 32}
    kinds = [layer["kind"] for layer in full["layers"]][2:8]
    assert kinds == ["Conv2D", "BatchNormalization", "ReLU", "Conv2D", "BatchNormalization", "ReLU"], kinds

    at = 0

    def take(n):  # n float32 values, in the order the first page's build.py wrote them
        nonlocal at
        chunk = raw[4 * at:4 * (at + n)]
        at += n
        return base64.b64encode(chunk).decode()

    data = {
        "run_id": full["run_id"], "classes": full["classes"], "digits": full["digits"],
        "k1": take(32 * 1 * 9), "bn1": take(4 * 32),      # kernel [filter, input map, 3, 3]; gamma, beta, mean, variance
        "k2": take(32 * 32 * 9), "bn2": take(4 * 32),
        "images": full["images"], "sources": full["sources"],
        "samples": [{"y": s["y"], "junk": s["junk"], "pred": max(range(9), key=lambda k: s["p"][k])} for s in full["samples"]],
        "ref": {name: full["reference"][name] for name in ("conv2d", "batch_normalization", "re_lu", "conv2d_1")},
        "total_params": full["run"]["params_trainable"],
    }
    (HERE / "src/data.json").write_text(json.dumps(data))

    page = (HERE / "src/template.html").read_text()
    parts = {"/*__STYLE__*/": (HERE / "src/style.css").read_text(),
             "/*__DATA__*/": "const DATA = " + json.dumps(data, separators=(",", ":")) + ";",
             "/*__APP__*/": "(() => {\n" + "\n".join(p.read_text() for p in [HERE / "src/core.js", *sorted((HERE / "src").glob("app_*.js"))])
                            + "\n})();"}
    for token, text in parts.items():
        assert page.count(token) == 1, token
        page = page.replace(token, text)
    out = HERE / "conv_block_explained.html"
    out.write_text(page)
    print(f"{out}  {out.stat().st_size / 1e3:.0f} kB, {len(data['samples'])} images")


if __name__ == "__main__":
    main()
