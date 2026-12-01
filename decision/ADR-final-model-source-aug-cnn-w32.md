---
status: Superseded by ADR-final-model-neurohio-b2  # the lecturer agreed to NeuroHIO B2 (recorded 2026-12-01); this CNN is now the reference model
date: 2026-11-21
areas: [model, training, evaluation]
---

# ADR — Final model: one width-32 CNN with source-domain augmentation, seed 19

Context: experiments are closed. The candidates were single CNNs, seed ensembles, f/k specialists, hybrids and
fine-tuned ImageNet backbones; 80 of 100 marks rank hidden-test accuracy and efficiency (trainable parameters, time).
Decision: submit `cnn_base` width 32 (157,609 trainable parameters), label smoothing 0.05, source-domain augmentation
(rotate 12, shear 0.2, scale 0.08, aspect 0.08, elastic 1), 100-epoch cosine, junk-cleaned training split, seed 19:
run `20261120-172448_cnn_base_7abc102c`, 3,936 / 4,500 validation (87.47%; mean of seeds 19–21 87.30%), exported as
`exports/s4043097_project1_model.keras` (`scripts/export_final_model.py`). Cell 1 trains this configuration.
Why: the most accurate single model; seed 19 is the fixed project seed, not picked on validation. One ordinary
`.keras` file with built-in layers keeps Cell 2 and `predict_fn` simple. The hold-out test is scored once, on it.
Rejected: 3-seed source ensemble (87.56%, +0.26 for ×3 parameters, ~×2 CPU time); width 16 (−0.60 [−1.18, −0.02]
for ×0.28 parameters); width 48 (no gain, ×2.2 parameters); f/k specialists, distillation, test-time views (no gain
on the new base); ResNet50 / EfficientNet-B0 (no more accurate at 25–150× the parameters).
