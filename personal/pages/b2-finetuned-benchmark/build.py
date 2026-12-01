"""Assemble b2_finetuned_benchmark.html from src/ and src_data/.

    python3 build.py   # no TensorFlow needed

Inputs:
  src_data/measured.json   extract.py (TensorFlow, GPU): accuracy, calibration, layers, weight change, speed, repeatability
  src_data/holdout.json    the one hold-out score of B2 (results/b2-holdout-result.json; copied from PR #36 while it is
                           unmerged, re-read from results/ once it exists there)
  ../neurohio-b2-explained/src_data/results.json   three-seed comparison with the CNN, 13-condition stress test
  results/b2-finetune-options.json, exports/second_proposal_model/second_proposal_model.json
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def layer_change(measured):
    """Per layer: every variable's relative change ||new - old|| / ||old|| (variable path = '<layer>/<var>')."""
    out = {}
    for w in measured["weight_change"]:
        if w.get("missing") or w.get("rel") is None:
            continue
        layer, var = w["path"].split("/", 1)
        out.setdefault(layer, {})[var] = {"rel": round(w["rel"], 5), "tr": w["trainable"]}
    return out


def main():
    m = json.loads((HERE / "src_data/measured.json").read_text())
    ho_path = REPO / "results/b2-holdout-result.json"
    ho = json.loads(ho_path.read_text()) if ho_path.exists() else json.loads((HERE / "src_data/holdout.json").read_text())
    for k in ("predictions", "junk_flags"):
        ho.pop(k, None)
    ho.get("device_runs", {}).get("cpu", {}).pop("predictions", None)
    cnn_ho = json.loads((REPO / "results/final-model-holdout-result.json").read_text())
    res = json.loads((HERE.parent / "neurohio-b2-explained/src_data/results.json").read_text())
    opts = json.loads((REPO / "results/b2-finetune-options.json").read_text())
    meta = json.loads((REPO / "exports/second_proposal_model/second_proposal_model.json").read_text())
    change = layer_change(m)
    for r in m["layers"]:
        r["chg"] = change.get(r["name"]) if (r["tr"] or r["nt"]) and not r["nested"] else None
    m.pop("weight_change")
    data = {
        "m": m,
        "holdout": ho,
        "cnn_holdout": {"primary": cnn_ho["primary"], "nonjunk": cnn_ho["secondary"]["nonjunk"],
                        "recall_nonjunk": cnn_ho["secondary"]["recall_nonjunk"]},
        "seeds": res["b2_seeds"], "seeds_orig": res["b2_orig_seeds"], "cnn_seeds": res["cnn_seeds"],
        "delta_all": res["delta_all"], "delta_nj": res["delta_nj"], "shift": res["shift"], "shift_n": res["shift_n"],
        "options": {k: {"val": a["val"]["accuracy_pct"], "val_d": a["val"]["delta_pp"], "val_ci": a["val"]["interval_pp"],
                        "nj": a["nonjunk_accuracy_pct"], "fk": a["nonjunk_fk_errors"],
                        "n05": a["noise05"]["accuracy_pct"], "n05_d": a["noise05"]["delta_pp"],
                        "geo": a["geometry"]["accuracy_pct"], "geo_d": a["geometry"]["delta_pp"]} for k, a in opts["arms"].items()},
        "stress_n": opts["stress_n"],
        "export": meta,
        "sizes": {"b2": (REPO / "exports/second_proposal_model/second_proposal_model.keras").stat().st_size,
                  "cnn": (REPO / "exports/s4043097_project1_model.keras").stat().st_size},
    }
    # train vs validation (extract_train.py) and the learning curves of the logged seed-19 re-runs (curves/)
    data["tv"] = json.loads((HERE / "src_data/trainval.json").read_text())
    load = lambda p: json.loads(p.read_text()) if p.exists() else None
    data["curves"] = {"stages": load(HERE / "curves/stages_s19.json"), "ft": load(HERE / "curves/finetune_s19.json"),
                      "cnn": load(HERE / "src_data/cnn_history.json")}
    src = HERE / "src"
    html = (src / "template.html").read_text()
    html = html.replace("/*__STYLE__*/", (src / "style.css").read_text() + "\n" + (src / "bench.css").read_text())
    html = html.replace("/*__DATA__*/", "const DATA = " + json.dumps(data, separators=(",", ":")) + ";")
    html = html.replace("/*__APP__*/", (src / "app.js").read_text() + "\n" + (src / "app_train.js").read_text())
    out = HERE / "b2_finetuned_benchmark.html"
    out.write_text(html)
    print(f"wrote {out.name} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
