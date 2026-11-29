# Second proposal model (NeuroHIO B2)

A checkpoint of the research model NeuroHIO B2 (preset `v3_153k_pro`), kept as the second proposal next to the
submitted width-32 CNN (`../s4043097_project1_model.keras`). It is not the submission.

The model guesses a starting drawing from the spectrum (Guesser, 51,582 weights), refines it with a 0-weight HIO + ER
phase-retrieval layer (Fixer), and classifies the rebuilt drawing together with the spectrum (Reader, 107,727 weights).
159,309 trainable weights in total. The explainer page is `personal/pages/neurohio-b2-explained/`.

| File | Seed | Correct of 4,500 on GPU (batch 1,024) | On CPU |
|---|---|---|---|
| `second_proposal_model.keras` | 19 | 3,971–3,972 (88.2%) | 3,957 (87.9%) |
| `second_proposal_model_seed20.keras` | 20 | 3,960–3,963 (88.0–88.1%) | 3,949 (87.8%) |
| `second_proposal_model_seed21.keras` | 21 | 3,954 (87.9%) | 3,948 (87.7%) |

Each file is 1.95 MB, inference-only (no optimizer state), with weights unchanged from training. The GPU ranges come
from repeated runs of the same file. The submitted CNN gets 3,936 (87.47%) on the same images.

**Load.** Keep `second_proposal_hio.py` next to the file:

```python
import keras
import second_proposal_hio   # registers the one custom layer, StaticMultiStartHIOLayer
model = keras.models.load_model("second_proposal_model.keras", compile=False)
letters = second_proposal_hio.predict_fn(model, X)   # X: (N, 32, 32) -> letters "abcdefghk"
```

Unlike the submitted CNN, this model cannot be loaded with `keras` and `numpy` alone. It needs that module and
TensorFlow. Without the module, `load_model` fails.

**Labels depend on the device and batch size.** HIO amplifies float rounding, so the same file gives about 90–110
different labels on CPU than on GPU (net 6–15 fewer correct). On GPU, repeated runs differ by a few labels. Report
numbers from one stated setting.

**How these files were made.** No retraining. The trained runs `runs/research/fair100_b2_nhio_153k_100ep_s{19,20,21}`
in the research worktree were rebuilt without a reshape round trip in the Reader (32×32×1 → 32×32 before the 180°
turn, which computed nothing). The trained weights were copied across by `scripts/research/clean_b2_reshape.py`,
giving `model_clean.keras`. In that comparison no label changed for any seed, and probabilities differed by at most
5·10⁻⁶. `scripts/export_second_proposal.py` copies those files here, writes `second_proposal_hio.py`, and loads every
file in a fresh process. That process sees only this folder, with no project code. Results and sha256 checksums are in
`second_proposal_model.json`. The hold-out test split was not used.
