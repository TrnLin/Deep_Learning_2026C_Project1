"""Build holdout_score.html from results/final-model-holdout-result.json (and the plan) in the main checkout.

    cd personal/pages/holdout-score && python3 build.py
"""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
repo = here.parents[2]
r = json.loads((repo / "results/final-model-holdout-result.json").read_text())
plan = json.loads((repo / "results/final-model-holdout-plan.json").read_text())
s = r["secondary"]
data = {
    "all": {"acc": r["primary"]["acc_all"], "ci": r["primary"]["ci95_wilson"], "k": r["primary"]["correct"],
            "n": r["primary"]["n"], "val": r["descriptive_only"]["validation_acc_all"]},
    "clean": {"acc": s["nonjunk"]["acc_nonjunk"], "ci": s["nonjunk"]["ci95_wilson"], "k": s["nonjunk"]["correct"],
              "n": s["nonjunk"]["n"], "val": r["descriptive_only"]["validation_acc_nonjunk"]},
    "junk": s["junk"], "junk_share": s["junk_share"], "ceiling": s["ceiling"],
    "recall_all": s["recall_all"], "recall_clean": s["recall_nonjunk"],
    "conf_all": s["confusion_all"], "conf_clean": s["confusion_nonjunk"], "counts": s["class_counts"],
    "seed_mean": plan["model"]["validation"]["acc_all_mean_seeds_19_20_21"],
    "prov": {"run_id": r["model"]["run_id"], "model_file": r["model"]["file"], "model_sha": r["model"]["sha256"],
             "data_sha": r["data"]["sha256"], "split": r["data"]["split_fingerprint"], "commit": r["git_commit"][:7],
             "plan_sha": r["plan_sha256"], "finished": r["finished_utc"], "checks": sum(c["ok"] for c in r["checks"]),
             "n_checks": len(r["checks"]), "keras": r["predictor"]["keras"], "tf": r["predictor"]["tensorflow"],
             "gpus": r["predictor"]["gpus_visible"], "batch": plan["inference"]["batch_size"]},
}
html = (here / "src/template.html").read_text().replace("__DATA__", json.dumps(data))
(here / "holdout_score.html").write_text(html)
print("wrote", here / "holdout_score.html")
