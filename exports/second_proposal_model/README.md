# Second proposal model (NeuroHIO B2, Reader fine-tuned)

NeuroHIO B2 (research preset `v3_153k_pro`). **Since 2026-12-01 this is the final model**: the lecturer agreed to it,
and `second_proposal_model.keras` (seed 19) is submitted under the name `s4043097_project1_model.keras`
(`decision/ADR-final-model-neurohio-b2.md`). The folder keeps its earlier name, from when B2 was the second proposal
next to the width-32 CNN (`../s4043097_project1_model.keras`), because the hold-out plan pins these files by path.

The model guesses a starting drawing from the spectrum (Guesser, 51,582 weights), refines it with a 0-weight HIO + ER
phase-retrieval layer (Fixer), and classifies the rebuilt drawing together with the spectrum (Reader, 107,727 weights).
159,309 trainable weights in total. The explainer page is `personal/pages/neurohio-b2-explained/`.

**Adopted 2026-11-30: the Reader is fine-tuned on real HIO output.** In the original training, the Reader mostly saw
clean redrawn digits with a random fit error of 0.002–0.006. At test time it sees HIO reconstructions with artifacts
and their measured error. These files keep the original Guesser and Fixer unchanged and retrain all of the Reader's
existing weights for 12 epochs on real HIO reconstructions with their measured error. The architecture, weight count
and speed are unchanged. Nine fine-tune options were compared on three seeds. The decision and evidence are in
`personal/pages/b2-finetune-decision/` and `results/b2-finetune-options.json`.

| File | Seed | Correct of 4,500 on GPU (batch 1,024) | On CPU | Before the fine-tune (GPU) |
|---|---|---|---|---|
| `second_proposal_model.keras` | 19 | 3,963 (88.07%) | 3,959 (87.98%) | 3,971–3,972 |
| `second_proposal_model_seed20.keras` | 20 | 3,958 (87.96%) | 3,957 (87.93%) | 3,960–3,963 |
| `second_proposal_model_seed21.keras` | 21 | 3,961 (88.02%) | 3,949 (87.76%) | 3,954 |

Ordinary validation accuracy is a tie with the earlier files: a mean change of −0.03 points, with a paired 95%
interval of −0.18 to +0.13. The gain is robustness. On 1,024 training-domain digits with strong source noise
(σ 0.05), the mean accuracy rises from 76.46% to 82.88%, +6.41 points (interval +5.31 to +7.52). With doubled
handwriting distortion it rises from 83.46% to 85.09%, +1.63 points (interval +0.91 to +2.34). Both gains hold on
every seed. The submitted CNN gets 3,936 (87.47%) on the same validation images.

**Hold-out test (scored once, 2026-12-01).** `second_proposal_model.keras` (seed 19) was scored on the 4,500 hold-out
images under a pre-registered plan (`results/b2-holdout-plan.json`, `decision/ADR-b2-holdout-protocol.md`). On GPU
with batch 1,024, the primary setting, it gets 3,946 right: 87.69%, 95% interval 86.70% to 88.62%; 96.20% on
non-junk images. A second GPU run gave the same 4,500 labels. On CPU the same file gets 3,965 (88.11%), with 95
labels different. The width-32 CNN got 3,918 (87.07%) on the same images, so B2 is 0.62 points higher (paired 95%
interval +0.05 to +1.19). The result is in `results/b2-holdout-result.json`. The seed-20 and seed-21 files were not
scored on the hold-out.

Each file is 1.94 MB, inference-only (no optimizer state).

**Load.** The reduced notebook's Cell 2 defines the layer class inline and needs no other file. Outside the notebook,
keep `second_proposal_hio.py` next to the file:

```python
import keras
import second_proposal_hio   # registers the one custom layer, StaticMultiStartHIOLayer
model = keras.models.load_model("second_proposal_model.keras", compile=False)
letters = second_proposal_hio.predict_fn(model, X)   # X: (N, 32, 32) -> letters "abcdefghk"
```

Unlike the submitted CNN, this model cannot be loaded with `keras` and `numpy` alone. It needs that module and
TensorFlow. Without the module, `load_model` fails.

**Labels depend on the device and batch size.** HIO amplifies float rounding, so the same file gives about 75–115
different labels on CPU than on GPU. On GPU, repeated runs differ by a few labels. Report numbers from one stated
setting.

**Verified 2026-12-01.** The checks ran on GPU and on CPU, each in a fresh process whose folder held only the three
`.keras` files, with the layer class defined inline as Cell 2 of the reduced notebook must do. Only validation images
were used.
- Every file loads. Each has 159,309 trainable values (Guesser 51,582, Reader 107,727) and 27,588 frozen ones.
- All 144 weight tensors equal the fine-tuned checkpoints `runs/b2_measured_reader/<seed>/measured.keras`. The
  Guesser's 62 tensors equal the files from before the fine-tune, and all 48 trainable Reader tensors differ.
- The files hold no optimizer state. Saving and reloading keeps every weight and label.
- `predict_fn` returns letters of dtype `<U1` and shape `(N,)` for N = 0, 1 and 1,025, changes no weight, and gives
  the same labels when called twice. Outputs stay finite for all-zero, all-one, constant and noise images.
- Keras runs the model with XLA when a GPU is visible and without XLA on a CPU-only machine. With XLA turned off on
  GPU, seed 19 gets 3,967 right and 79 labels change (3,964 right and 72 changed in a later run, `results/b2-label-sensitivity.json`).
- Batch size changes more labels than the note in `second_proposal_hio.py` says. For seed 19 on GPU, batch 128 gives
  3,960 right (55 labels differ from batch 1,024), batch 512 gives 3,967 (14 differ) and one batch of 4,500 gives
  3,967 (22 differ). Use batch 1,024 to match the reported numbers.
- Time for 4,500 images at batch 1,024, with the project's timing protocol on an idle machine: 0.83 s on an RTX
  A6000 (first call 29 s, one image 17 ms) and 20.2 s on CPU (`results/b2-reduced-notebook-check.json`).
- The reduced notebook's Cell 1 retrains this model from `student_dataset.npz` in 27 min on one GPU. That run got
  3,959 of 4,500 validation images right, against 3,963 for this file; two later retrains got 3,948 and 3,947
  (`results/b2-reduced-notebook-check.json`, `later_retrains`).

**How these files were made.** The starting point was the earlier export of this folder: the trained runs
`runs/research/fair100_b2_nhio_153k_100ep_s{19,20,21}` (git-ignored; trained by
`scripts/research/eval_100ep_fair.py`, see `scripts/research/README.md`), rebuilt without the Reader's reshape
round trip (`model_clean.keras`, no label changed). `scripts/research/train_b2_measured_reader.py` froze the Guesser
and the Fixer and trained the Reader for 12 epochs with AdamW + EMA, batch 128 and cosine decay from 1.5·10⁻⁴. The
inputs were two fixed redraws per trusted training source plus 25% originals, each passed through the frozen Guesser
and HIO, with the original B2 label and teacher targets. `scripts/export_second_proposal.py` re-saves those
checkpoints without optimizer state, writes `second_proposal_hio.py`, and loads every file in a fresh process. That
process sees only this folder, with no project code. Results, sha256 checksums and the checksums of the files they
replace are in `second_proposal_model.json`. The Guesser weights are byte-identical to the earlier files. The
hold-out test split was not used.
