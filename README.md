# COSC3007 Deep Learning, Project 1 (s4043097)

A Keras (TensorFlow backend) classifier for 32 × 32 single-channel images in nine classes (`a b c d e f g h k`).
The images turned out to be Fourier magnitude spectra of handwritten digits, so the final model, **NeuroHIO B2**,
rebuilds the digit inside the network: a small CNN (the Guesser) guesses the digit, a phase-retrieval layer with no
weights (HIO + ER, 1,290 iterations) refines it, and a second CNN (the Reader) classifies the rebuilt digit together
with the spectrum.

| | |
|---|---|
| Trainable parameters | 159,309 (186,897 in total) |
| Validation accuracy, 4,500 images | 88.07% for the submitted file (3,963, GPU); 88.01% mean of seeds 19 to 21 |
| Hold-out test accuracy, 4,500 images | 87.69% [86.70%, 88.62%] (3,946, GPU, scored once for this file) |
| Inference, 4,500 images | 0.83 s on one RTX A6000 |

## The three submitted files

| File | What it is |
|---|---|
| [`submission/s4043097_project1_model.keras`](submission/s4043097_project1_model.keras) | The trained model (sha256 `a406ed25c1e9…`), a byte copy of `exports/second_proposal_model/second_proposal_model.keras` |
| [`submission/s4043097_project1_reduced_notebook.ipynb`](submission/s4043097_project1_reduced_notebook.ipynb) | Three cells: Cell 1 trains B2 from `student_dataset.npz` (about 27 min on one GPU), Cell 2 loads the file, Cell 3 scores `instructor_dataset.npz` |
| [`report/export/s4043097_project1_report.pdf`](report/export/s4043097_project1_report.pdf) | The 30-page report, exported from [`report/s4043097_project1_report.ipynb`](report/s4043097_project1_report.ipynb) |

The numbers in the report's main tables are re-read in [`report/report_checks.ipynb`](report/report_checks.ipynb).

## Load the model

```python
import sys
sys.path[:0] = ["src", "exports/second_proposal_model"]
import keras
import second_proposal_hio  # registers the phase-retrieval layer
from p1.data import load_data, make_split

model = keras.models.load_model("submission/s4043097_project1_model.keras", compile=False)
X, y = load_data("student_dataset.npz")
val = make_split(y, seed=19).val[:8]                       # validation images only, never the test part
print(second_proposal_hio.predict_fn(model, X[val]))       # (N, 32, 32) float32 in [0, 1] -> letters a to k
```

The reduced notebook's Cell 2 defines the same layer inline, so it needs no file from this repository.

## Run it

Python 3.12 with the packages in [`requirements.txt`](requirements.txt); setup, the one GPU workaround and the
exact versions are in [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md). To run both paths of the reduced notebook from a
fresh kernel, as the brief requires:

```bash
python3 scripts/check_reduced_notebook.py --path 2-3 --gpu 0    # load the file, then score (3,963; CPU default: 3,959)
python3 scripts/check_reduced_notebook.py --path 1-3 --gpu 0    # train from scratch, then score
```

By default `instructor_dataset.npz` is the 4,500-image validation part, so no test image is predicted.

## Repository layout

| Folder | Contents |
|---|---|
| `src/p1/` | The project package: data split, junk detector, phase retrieval, augmentation, models, training, report figures |
| `scripts/` | Experiments, exports, checks and figure scripts; `scripts/research/` holds the B2 research scripts ([README](scripts/research/README.md)) |
| `results/` | Every logged result: `runs.jsonl` (283 runs of the common runner), research logs, validation and hold-out records |
| `decision/` | One record per significant decision ([README](decision/README.md)) |
| `notebooks/` | The experimental notebooks: `01_eda` to `05_sources_and_final_model` |
| `exports/` | Exported models, including the reference width-32 CNN and B2 ([README](exports/README.md)) |
| `report/` | The report notebook, its figures, the evidence notebook and the PDF |
| `docs/` | Environment, experiment plan, the assignment brief and rubric, and working notes (`report_journey.md`, `report_layout.md`) |
| `submission/` | The two submitted files besides the PDF; `scripts/check_reduced_notebook.py` stages the data here |
| `data_preview/` | Sample images written by `scripts/visualize_dataset.py` |
| `personal/` | Study and explainer pages made along the way (`personal/index.html`); not part of the submission |

## The hold-out rule

The split (`p1.data.make_split`, seed 19, fingerprint `ce1ae4ceb3b1`) keeps 4,500 test images aside. Every choice was
made on the validation part. The test part was read four times, all disclosed in the report: the reference CNN
(22 Nov 2026), B2 (1 Dec), and two later experiments that were not submitted
([`decision/ADR-later-holdout-reads.md`](decision/ADR-later-holdout-reads.md)). Please do not score it again.
