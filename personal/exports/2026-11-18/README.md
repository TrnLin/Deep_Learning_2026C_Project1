# Exported models, 2026-11-18

Inference-only `.keras` files (optimizer state removed) of three trained runs, seed 19 each (the project's fixed seed,
chosen before any result, so no seed was picked on validation). Built by `../export_models.py`; details in `manifest.json`.

| File | Size | Val acc (logged, GPU) | Val acc (reloaded, CPU) | Trainable / total params | CPU ms, 4,500 images | Run @ commit | sha256 |
|---|---|---|---|---|---|---|---|
| `resnet50_finetuned_seed19.keras` | 95.1 MB | 85.69% | 85.73% | 23,499,913 / 23,606,153 | 12,174 | `20261118-070106_resnet50_7d848cab` @ fc80cc6 | `f5dc07de0871` |
| `cnn_base_w32_seed19.keras` | 0.7 MB | 85.58% | 85.58% | 157,609 / 158,249 | 582 | `20261116-145814_cnn_base_88ccac96` @ ab1e6a7 | `5e9eac0479d9` |
| `efficientnetb0_finetuned_seed19.keras` | 17.1 MB | 84.71% | 84.71% | 3,977,061 / 4,061,100 | 11,613 | `20261118-072824_efficientnetb0_f082ecab` @ fc80cc6 | `132c04358115` |

Checked like Cell 2: a fresh CPU-only process importing only `keras` and `numpy` loads each file, runs `predict_fn`
(argmax → letters `abcdefghk`) on the 4,500 validation images and compares with the logged predictions. The hold-out
test split was not used. ResNet50 differs from its GPU run on 2 of 4,500 images (CPU vs GPU float rounding on near ties).

Load: `model = keras.models.load_model("<file>")` (no custom objects; built-in layers only). For submission, copy the
chosen file to `<student_id>_project1_model.keras`.
