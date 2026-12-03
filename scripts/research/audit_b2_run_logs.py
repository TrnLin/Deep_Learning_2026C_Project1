"""Re-score the research runs behind NeuroHIO B2 from their saved validation probabilities and compare with the logs.

    PYTHONPATH=src python3 scripts/research/audit_b2_run_logs.py <research worktree> <fine-tune worktree>

The common runner logs to results/runs.jsonl. NeuroHIO B2 and its controls were trained by separate research scripts,
which log to results/research_100ep_fair.jsonl and results/research_learnable_phys.jsonl, and the Reader fine-tune
logs to results/b2-measured-reader-validation.json. Those rows do not carry the split fingerprint. This audit shows
that they were scored on the project's validation part: it takes each run's saved validation probabilities
(runs/research/fair100_<tag>_s<seed>/val_probs.npy, runs/b2_measured_reader/<seed>/measured.npz), scores them against
the labels of the validation part of split ce1ae4ceb3b1 with junk flags fitted on the training part, and compares the
counts with the logged ones. It writes results/b2-run-log-audit.json. The hold-out test part is never read out.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from p1.config import JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split

REPO = Path(__file__).resolve().parents[2]
RESEARCH, FINETUNE = Path(sys.argv[1]), Path(sys.argv[2])
LOGS = ("results/research_100ep_fair.jsonl", "results/research_learnable_phys.jsonl")
OUT = REPO / "results/b2-run-log-audit.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    images, letters = load_data(REPO / "student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)[split.val]
    clean = junk_scores_for_split(images, letters, split, use_cache=False)["val"] <= JUNK_THRESHOLD

    def score(probs):
        ok = probs.argmax(axis=1) == y
        return int(ok.sum()), int(ok[clean].sum())

    runs = []
    for log in LOGS:
        for line in (REPO / log).read_text().splitlines():
            row = json.loads(line)
            if "correct_all" not in row:  # marker rows without a result
                continue
            folder = RESEARCH / f"runs/research/fair100_{row['tag']}_s{row['seed']}"
            correct, correct_clean = score(np.load(folder / "val_probs.npy"))
            runs.append({
                "log": log, "tag": row["tag"], "model": row["model"], "seed": row["seed"], "epochs": row["epochs"],
                "params_trainable": row["params_trainable"],
                "logged": [row["correct_all"], row["correct_nonjunk"]], "rescored": [correct, correct_clean],
                "match": [correct, correct_clean] == [row["correct_all"], row["correct_nonjunk"]],
                "model_sha256": sha256(folder / "model.keras"),
            })
    tuned = json.loads((REPO / "results/b2-measured-reader-validation.json").read_text())
    exported = {m["seed"]: m for m in json.loads(
        (REPO / "exports/second_proposal_model/second_proposal_model.json").read_text())["models"]}
    for seed, record in tuned["seeds"].items():
        folder = FINETUNE / f"runs/b2_measured_reader/{seed}"
        with np.load(folder / "measured.npz") as z:
            correct, correct_clean = score(z["val"])
        logged = [record["measured"]["all"], record["measured"]["nonjunk"]]
        runs.append({
            "log": "results/b2-measured-reader-validation.json", "tag": "b2_reader_finetune", "model": "v3_153k_pro",
            "seed": int(seed), "epochs": tuned["protocol"]["epochs"], "params_trainable": 159309,
            "logged": logged, "rescored": [correct, correct_clean], "match": [correct, correct_clean] == logged,
            "exported_as": exported[int(seed)]["file"], "exported_sha256": exported[int(seed)]["sha256"],
        })

    by_log = {}
    for run in runs:
        by_log.setdefault(run["log"], []).append(run["match"])
    report = {
        "what": __doc__.split("\n\n")[0],
        "split": split.fingerprint(), "n_val": int(len(y)), "n_val_nonjunk": int(clean.sum()),
        "counts": "[correct of all validation images, correct of non-junk validation images]",
        "runs_checked": len(runs), "runs_matching_their_log": int(sum(r["match"] for r in runs)),
        "by_log": {log: {"runs": len(m), "matching": int(sum(m))} for log, m in by_log.items()},
        "runs": runs,
    }
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=1))
    for run in runs:
        if not run["match"]:
            print("MISMATCH", run["log"], run["tag"], run["seed"], run["logged"], run["rescored"])
    sys.exit(0 if all(r["match"] for r in runs) else 1)


if __name__ == "__main__":
    main()
