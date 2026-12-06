"""Write the Section 7 report figures to report/figures/ (F7.1-F7.3), validation part only.

    python3 scripts/make_section7_figures.py --root FOLDER_WITH_student_dataset.npz_AND_cache

F7.1 and F7.2 read results/b2-validation-eval.json (scripts/evaluate_b2_validation.py) and mark the hidden 1s from
the cached validation reconstructions in <root>/cache/ (if missing, p1.phase rebuilds it, for hours on a CPU; cache/ is git-ignored, build it as in
scripts/make_section6_figures.py); F7.3 reads
results/b2-finetune-shift-robustness.json. The numbers behind each figure are printed, so they can be checked
against the report text.
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from p1 import report_figures_s7 as rf  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="folder holding student_dataset.npz and cache/")
    args = parser.parse_args()
    made = rf.make_all(out=REPO / "report" / "figures", root=args.root, repo=REPO)
    f71 = made["F7.1"]
    print(f"F7.1 non-junk {f71['overall']:.2f}%; recall " +
          ", ".join(f"{c} {r:.1f}" for c, r in f71["recall"].items()))
    print(f"F7.1 errors by group: {made['groups']}; hidden 1s {made['hidden_correct']} of {made['hidden_total']} right")
    for ex in made["F7.2"]:
        print(f"F7.2 {ex['group']:12s} val #{ex['val_index']:4d} {ex['true']} -> {ex['predicted']}  "
              f"p {ex['p']:.2f}  e {ex['e']:.4f}")
    print(f"F7.3 {made['F7.3']['n_images']:,} images")
    for name, acc in made["F7.3"]["accuracy"].items():
        print(f"     {name:20s} " + "  ".join(f"{m} {a:.1f}" for m, a in acc.items()))


if __name__ == "__main__":
    main()
