"""Write the Section 2 report figures F2.1-F2.4 to report/figures/.

    python3 scripts/make_section2_figures.py [--data PATH_TO_student_dataset.npz]

F2.2 and F2.4 use the exploratory junk detector of notebook 01. Like the EDA before the split, it is fitted on all
30,000 images, the hold-out part included, and F2.4b cross-validates a logistic regression on all of them; it chooses
nothing (report Section 2.3 says so). Every fitted step of the models refits it on the training part (Section 3.4).
F2.3 shows image 17427 (class e).
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from p1 import report_figures as rf  # noqa: E402
from p1.data import load_data  # noqa: E402

F23_EXAMPLE = 17427


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=str(REPO / "student_dataset.npz"))
    args = parser.parse_args()
    out = REPO / "report" / "figures"
    X, y = load_data(args.data)
    rf.values_and_classes(X, y, path=out / "F2.1_values_and_classes.png")
    junk = rf.eda_junk(X, y)
    print(f"junk: {(junk['score'] > 0.5).sum():,} images score > 0.5, {(junk['evenness'] >= 0.97).sum()} junk clusters")
    rf.class_gallery(X, y, junk["score"], path=out / "F2.2_class_gallery.png")
    rf.dc_and_symmetry(X, F23_EXAMPLE, path=out / "F2.3_dc_and_symmetry.png")
    rf.junk_evidence(y, junk, path=out / "F2.4_junk_evidence.png")


if __name__ == "__main__":
    main()
