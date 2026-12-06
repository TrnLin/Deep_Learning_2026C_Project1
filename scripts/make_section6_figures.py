"""Write the Section 6 report figures to report/figures/ (F5.1, F6.1-F6.8 and D2; D2, F6.3-F6.5 need --root).

    python3 scripts/make_section6_figures.py [--root FOLDER_WITH_student_dataset.npz]

D2 and F6.4 read the dataset and the cached reconstructions in <root>/cache/ (if missing, p1.phase rebuilds it, for hours on a CPU). cache/ is git-ignored:
build it once on the training and validation parts with p1.phase (notebook 05 does this); never on the test part. The numbers
behind F6.1, F6.2 and F6.7 are printed, so they can be checked against the report text.
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from p1 import report_figures_s6 as rf  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", help="folder holding student_dataset.npz and cache/ (for D2 and F6.4)")
    args = parser.parse_args()
    made = rf.make_all(out=REPO / "report" / "figures", root=args.root, runs_path=REPO / "results" / "runs.jsonl",
                       repo=REPO)
    for label, summary, _ in made["F6.1"]:
        print(f"F6.1 {label:18s} {summary['acc']:.2f}% ± {summary['sd']:.2f}, {summary['params']:,} parameters, "
              f"{summary['cpu_ms']:.0f} ms")
    for panel, items in made["F6.2"].items():
        print(f"F6.2 {panel}")
        for label, r in items:
            print(f"     {label:34s} {r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]  n = {r['n']}")
    for name in ("source", "none"):
        for label, s in made["F6.7"][name]:
            print(f"F6.7 {name:6s} {label:4s} {s['acc']:.2f}% ± {s['sd']:.2f}, {s['params']:,} parameters")
    s = made["F6.7"]["stage3_64"]
    print(f"F6.7 source w32, 64 filters in stage 3: {s['acc']:.2f}% ± {s['sd']:.2f}, {s['params']:,} parameters")
    if "D2" in made:
        print(f"D2 example: {made['D2']}")


if __name__ == "__main__":
    main()
