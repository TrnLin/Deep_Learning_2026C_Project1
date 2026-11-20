# Exported models

Inference-only `.keras` files (optimizer state removed, weights unchanged) of three trained runs, each with seed 19,
the project's fixed seed (no seed was picked on validation). Built by `scripts/export_models.py`; provenance, cost
and sha256 checksums in `manifest.json`. All runs: 100-epoch cosine protocol, validation split of `ce1ae4ceb3b1`.

| File | Size | Val acc (logged, GPU) | Val acc (reloaded, CPU) | Trainable / total params | CPU ms, 4,500 images | Run @ commit |
|---|---|---|---|---|---|---|
| `resnet50_finetuned_seed19.keras` | 95.1 MB | 85.69% | 85.73% | 23,499,913 / 23,606,153 | 12,174 | `20261118-070106_resnet50_7d848cab` @ `fc80cc6` |
| `cnn_base_w32_seed19.keras` | 0.7 MB | 85.58% | 85.58% | 157,609 / 158,249 | 582 | `20261116-145814_cnn_base_88ccac96` @ `ab1e6a7` |
| `efficientnetb0_finetuned_seed19.keras` | 17.1 MB | 84.71% | 84.71% | 3,977,061 / 4,061,100 | 11,613 | `20261118-072824_efficientnetb0_f082ecab` @ `fc80cc6` |

**Check.** A fresh CPU-only process importing only `keras` and `numpy` (as Cell 2 would) loads each file, runs
`predict_fn` (argmax → letters `abcdefghk`) on the 4,500 validation images, and compares with the predictions logged
for the run. Images where CPU and GPU disagree come from float rounding on near ties. The hold-out test split was not used.

**Load.** `model = keras.models.load_model("<file>")`: built-in layers only, no custom objects, no downloads (the
ImageNet weights are inside the fine-tuned files). For submission, copy the chosen file to
`<student_id>_project1_model.keras`.

## Three-seed ensemble (`hybrid_cnn`)

[cnn_w32_rotation_ensemble.keras](cnn_w32_rotation_ensemble.keras) averages the nine class probabilities from three width-32 CNNs trained with ±10° rotation (seeds 19, 20 and 21). The single 2.14 MB file contains all three members and loads with built-in Keras layers. Run [ensemble_cell2.py](ensemble_cell2.py) beside it for standalone letter prediction.

The ensemble classified 3,916 of 4,500 validation images correctly (87.02%). Seed 21 classified 3,901 correctly (86.69%). At batch size 128, the median time for the ensemble was 96.26 ms on an RTX A6000 and 1,486.49 ms on a Threadripper 3970X. The [benchmark record](../results/ensemble-package-validation.json) identifies the original checkpoints and timing protocol. Rebuilding the artifact requires those checkpoints in the local training run directory. The [interactive report](../results/ensemble-test-plan.html) covers the comparison and reproduction commands.
