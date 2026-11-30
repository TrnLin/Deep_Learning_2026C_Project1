"""Assemble b2_finetune_decision.html from src/ and src_data/.

    python3 build.py            # rebuild from src_data/results.json (no TensorFlow needed)
    python3 build.py --refresh  # first re-copy the result files from results/ in this checkout

The numbers come from scripts/research/train_b2_measured_reader.py (fine-tunes),
eval_b2_finetune_options.py (stress tests) and summarize_b2_finetune_options.py, which write
results/b2-finetune-options.json and results/b2-measured-reader-validation.json.
"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def refresh():
    options = json.loads((REPO / "results/b2-finetune-options.json").read_text())
    validation = json.loads((REPO / "results/b2-measured-reader-validation.json").read_text())
    lat = validation["reload_and_latency"]
    out = {
        "options": options,
        "first_run": {
            "seeds": validation["seeds"],
            "paired_deltas_pp": validation["paired_deltas_pp"],
            "noise_sweep": validation.get("supplemental_source_noise_sweep_correct_of_1024"),
        },
        "latency": {
            "batch": lat["cpu_batch_size"],
            "threads": lat["intra_threads"],
            "baseline_median_s": statistics.median(lat["seconds"]["baseline"]),
            "measured_median_s": statistics.median(lat["seconds"]["measured"]),
        },
        # Trainable weights of the Reader by part, counted from build_dual_hio_classifier(v3_153k_pro).
        "parts": {"guesser": 51582, "draw": 57306, "spec": 20436, "gates": 6, "out": 29979, "reader": 107727, "total": 159309},
    }
    (HERE / "src_data/results.json").write_text(json.dumps(out, indent=1))
    print("refreshed src_data/results.json")


def build():
    src = HERE / "src"
    data = json.loads((HERE / "src_data/results.json").read_text())
    html = (src / "template.html").read_text()
    html = html.replace("/*__STYLE__*/", (src / "style.css").read_text() + "\n" + (src / "extra.css").read_text())
    html = html.replace("/*__DATA__*/", "const DATA = " + json.dumps(data, separators=(",", ":")) + ";")
    html = html.replace("/*__APP__*/", (src / "app.js").read_text())
    out = HERE / "b2_finetune_decision.html"
    out.write_text(html)
    print(f"wrote {out.name} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    if "--refresh" in sys.argv or not (HERE / "src_data/results.json").exists():
        refresh()
    build()
