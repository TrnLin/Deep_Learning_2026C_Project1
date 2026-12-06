# Exported models

The first table lists inference-only `.keras` files (optimizer state removed, weights unchanged) of three trained runs, each with seed 19,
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

## Three-seed ensemble with an f/k specialist

[hybrid_cnn_fk_specialist_seed21.keras](hybrid_cnn_fk_specialist_seed21.keras) contains the original seed-19/20/21 ensemble and a binary CNN trained on 2,068 f and 2,106 k images. The filename's seed refers to the specialist. Load it with `keras.models.load_model(path, compile=False)`. Inputs and letter order match the ordinary ensemble. When the base predicts f or k, the output gives equal weight to the specialist and to the base probabilities renormalized over those two letters. For other images the output is the base distribution. The graph evaluates both branches.

On the fixed validation split, 947 of 4,500 images were routed. The seed-21 specialist corrected 10 errors and introduced 4, reaching **3,922/4,500 (87.16%)** versus **3,916/4,500 (87.02%)**. Other specialist seeds reached 3,913 and 3,916, and averaging all three reached 3,918. The observed gain depends on the seed. The [primary benchmark](../results/fk-specialist-validation.json) and [seed comparison](../results/fk-expert-seeds-validation.json) include paired GPU timings.

To repeat the experiment from the repository root with the project environment active:

```bash
export PYTHONPATH=src
python scripts/evaluate_fk_specialist.py .
for seed in 19 20; do
    python scripts/evaluate_fk_expert_seeds.py . --train-seed "$seed"
done
python scripts/evaluate_fk_expert_seeds.py .
```

For the hard-example ablation, run `scripts/test_fk_hard_examples.py . --seed SEED` for 19, 20 and 21, then run it once without the seed. The [saved training indices](../results/fk-hard-training-indices.txt) identify the hardest quarter of the cleaned f/k training images by the conditional probability assigned to their true letter by a two-fold out-of-fold CNN. These rows receive twice the loss weight of the other training rows. [Hard-example results](../results/fk-hard-examples-validation.json)

## Width-32 CNN, the final model until 2026-12-01 (frozen 2026-11-21)

Since 2026-12-01 the submission is NeuroHIO B2 (next section, `decision/ADR-final-model-neurohio-b2.md`). This CNN is
now the reference model that B2 is compared with, and this file is no longer uploaded.

[s4043097_project1_model.keras](s4043097_project1_model.keras) was the submission file
(`decision/ADR-final-model-source-aug-cnn-w32.md`): `cnn_base` width 32 trained with source-domain augmentation and
label smoothing 0.05, seed 19, run `20261120-172448_cnn_base_7abc102c`. 0.71 MB, 157,609 trainable / 158,249 total
parameters, built-in Keras layers only; load with `keras.models.load_model(path, compile=False)`.

Rebuild and check with `PYTHONPATH=src python3 scripts/export_final_model.py`. A fresh CPU-only process that imports
only `keras` and `numpy`, run in a folder holding only the exported file, applies Cell 2's `predict_fn` to the 4,500
validation images: 3,936 correct (87.47%), identical to every logged prediction. Provenance, cost, sha256 and the
check are in [final_model.json](final_model.json). The hold-out test split was not used.

[s4043097_project1_model_with_adamw.keras](s4043097_project1_model_with_adamw.keras) (1.99 MB) has the same trained
weights, with the AdamW optimizer state kept: the first and second moment estimates for every trainable
weight (315,219 values), the step counter (14,700 steps), the loss and the metrics. Weights and validation predictions
are identical to `s4043097_project1_model.keras`. It is only needed to resume training, so it stays in the repository
and was **not** uploaded.

## Final model since 2026-12-01: NeuroHIO B2 (`second_proposal_model/`)

[second_proposal_model/](second_proposal_model/README.md) holds NeuroHIO B2 (159,309 trainable weights; seeds 19, 20
and 21), with the Reader fine-tuned on real HIO reconstructions. The lecturer agreed to it
(`decision/ADR-final-model-neurohio-b2.md`, 2026-12-01). The submission is the seed-19 file,
`second_proposal_model/second_proposal_model.keras`, uploaded under the name `s4043097_project1_model.keras`.
That copy is committed beside the reduced notebook as
`submission/s4043097_project1_model.keras`, and `scripts/check_reduced_notebook.py` checks its sha256 before every run. The file keeps its folder and name
here because the hold-out plan pins it by path and checksum.

Seed 19 gets 3,963 of 4,500 validation images right on GPU (88.07%) and 3,959 on CPU, and 3,946 of the 4,500 hold-out
images on GPU (87.69%; 3,965 on CPU). Loading it needs TensorFlow and one custom layer, which Cell 2 of the reduced
notebook defines inline.

## Other exported experiments

Files from experiments that were not submitted. Each was scored on validation only; its record is in `results/`.

| File | Experiment | Record |
|---|---|---|
| `cnn_acb_w32_folded_seed19.keras` | Width-32 CNN trained with asymmetric convolution blocks, folded back to plain convolutions | `results/acb-reparam-validation.json` |
| `s4043097_project1_model_compact.keras` | Width-32 CNN with 1 × 1 bottlenecks (95,081 trainable weights) | `results/compact-bottleneck.json` |
| `s4043097_project1_model_fused.keras` | Reference CNN with BatchNorm folded into the convolutions, an inference-speed option | `results/fused-inference-speed.json` |
| `source_cnn_w32_seed19.keras`, `source_cnn_w16_seed19.keras` | Source CNNs: classify the offline-recovered digit (width 32 and 16) | `results/source-inference-exports.json`, `results/source-classifier-w16-validation.json` |
| `source_cnn_lowrank_r32_seed19.keras` | Width-32 source CNN compressed to rank 32 | `results/source-cnn-lowrank-validation.json` |
| `source_w16_seed19_20.keras` | The two-seed width-16 source pair before packaging | `results/source-inference-exports.json` |
| `source_w32_min.keras`, `source_w16_min.keras`, `source_w16_pair_min.keras` | Parameter-efficient inference packaging of the source CNNs and of that pair, no retraining | `results/source-inference-exports.json`, `results/source-deployment-validation.json` |
