"""Run one execution path of the reduced notebook from a fresh kernel, in its own folder, as the brief requires.

    python3 scripts/check_reduced_notebook.py --path 2-3            # Cell 2 -> Cell 3 (primary evaluation)
    python3 scripts/check_reduced_notebook.py --path 1-3 --gpu 0    # Cell 1 -> Cell 3 (training from scratch)

The notebook lives in submission/ (brief §3B: every file sits beside it, bare file names). Before a run, three files
are put in place and checked: the frozen model (committed there since 2026-12-03), and the git-ignored
student_dataset.npz and instructor_dataset.npz. The frozen
model is NeuroHIO B2, exports/second_proposal_model/second_proposal_model.keras (sha256 from
second_proposal_model.json beside it), copied under its submission name s4043097_project1_model.keras. The latter is, by default (--instructor val), the 4,500 images of
the validation part (split ce1ae4ceb3b1), so Cell 3 prints a validation accuracy and no hold-out test image is ever
predicted. --instructor copy makes it a renamed copy of student_dataset.npz, as brief §8 suggests; that copy holds
the hold-out test part, so its accuracy is not a result and it must not be used with a newly trained model.
exports/ is never written: the run fails if the frozen model's sha256 changes.

A fresh `project1-tf` kernel starts in submission/ with CUDA_VISIBLE_DEVICES set from --gpu ("none" = CPU only),
runs the code cells of the path in order and reports each cell's wall time and printed output. The executed copy is
saved as submission/executed/<path>_<device>.ipynb (git-ignored).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO / "submission"
NOTEBOOK = FOLDER / "s4043097_project1_reduced_notebook.ipynb"
FROZEN = REPO / "exports" / "second_proposal_model" / "second_proposal_model.keras"
SUBMITTED = "s4043097_project1_model.keras"  # the name the brief asks for; Cell 2 loads this file
DATA = REPO / "student_dataset.npz"
KERNEL = "project1-tf"
SPLIT = "ce1ae4ceb3b1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stage(instructor):
    """Put the model and the two data files beside the notebook (copies, never links) and check them."""
    record = json.loads(FROZEN.with_suffix(".json").read_text())["models"]
    frozen_sha = next(m["sha256"] for m in record if m["file"] == FROZEN.name)
    if sha256(FROZEN) != frozen_sha:
        sys.exit(f"{FROZEN} does not match the frozen sha256 {frozen_sha[:8]}; refusing to run")
    data_sha = sha256(DATA)
    wanted = {SUBMITTED: (FROZEN, frozen_sha), DATA.name: (DATA, data_sha)}
    if instructor == "copy":
        wanted["instructor_dataset.npz"] = (DATA, data_sha)
    else:
        write_validation_part(FOLDER / "instructor_dataset.npz")
    for name, (source, digest) in wanted.items():
        target = FOLDER / name
        if target.is_symlink() or (target.exists() and sha256(target) != digest):
            target.unlink()
        if not target.exists():
            shutil.copyfile(source, target)
        assert sha256(target) == digest, name
    return frozen_sha


def write_validation_part(target):
    """instructor_dataset.npz holding only the validation part of the fixed split; the test part is not read out."""
    import numpy as np

    sys.path.insert(0, str(REPO / "src"))
    from p1.data import load_data, make_split

    images, labels = load_data(DATA)
    split = make_split(labels)
    assert split.fingerprint() == SPLIT, split.fingerprint()
    if target.exists() or target.is_symlink():
        target.unlink()
    np.savez(target, images=images[split.val], labels=labels[split.val])


def code_cells(nb):
    cells = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"]
    if len(cells) != 3:
        sys.exit(f"the notebook must have exactly three code cells, found {len(cells)}")
    return cells


def text_output(cell):
    parts = []
    for out in cell.get("outputs", []):
        if out.output_type == "stream":
            parts.append(out.text)
        elif out.output_type in ("execute_result", "display_data"):
            parts.append(out.get("data", {}).get("text/plain", ""))
        elif out.output_type == "error":
            parts.append("\n".join(out.traceback))
    return "".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--path", choices=("2-3", "1-3"), required=True)
    parser.add_argument("--gpu", default="none", help="GPU index to make visible, or 'none' for CPU only")
    parser.add_argument("--instructor", choices=("val", "copy"), default="val",
                        help="what instructor_dataset.npz holds (default: the validation part only)")
    parser.add_argument("--timeout", type=int, default=None, help="per-cell timeout in seconds (default: none)")
    args = parser.parse_args()

    if args.path == "1-3" and args.instructor == "copy":
        sys.exit("--instructor copy holds the hold-out test part; never use it with a newly trained model")
    frozen_sha = stage(args.instructor)
    nb = nbformat.read(NOTEBOOK, as_version=4)
    order = [code_cells(nb)[int(c) - 1] for c in args.path.split("-")]
    device = "cpu" if args.gpu == "none" else f"gpu{args.gpu}"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "KERAS_BACKEND")}
    env["CUDA_VISIBLE_DEVICES"] = "" if args.gpu == "none" else args.gpu

    client = NotebookClient(nb, kernel_name=KERNEL, timeout=args.timeout,
                            resources={"metadata": {"path": str(FOLDER)}})
    report = {"path": args.path, "device": device, "instructor": args.instructor, "cells": []}
    t_all = time.perf_counter()
    failed = False
    with client.setup_kernel(env=env):
        for index in order:
            cell = nb.cells[index]
            t0 = time.perf_counter()
            try:
                client.execute_cell(cell, index)
            except Exception:  # the traceback is in the cell's outputs
                failed = True
            seconds = time.perf_counter() - t0
            number = code_cells(nb).index(index) + 1
            report["cells"].append({"cell": number, "seconds": round(seconds, 1)})
            print(f"--- Cell {number}: {seconds:.1f} s\n{text_output(cell).rstrip()}", flush=True)
            if failed:
                break
    report["total_seconds"] = round(time.perf_counter() - t_all, 1)

    executed = FOLDER / "executed" / f"{args.path}_{device}.ipynb"
    executed.parent.mkdir(exist_ok=True)
    nbformat.write(nb, executed)
    if sha256(FROZEN) != frozen_sha or sha256(FOLDER / SUBMITTED) != frozen_sha:
        sys.exit("the frozen model file changed during the run")
    print(json.dumps(report))
    print(f"executed copy: {executed.relative_to(REPO)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
