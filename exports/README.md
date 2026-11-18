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
