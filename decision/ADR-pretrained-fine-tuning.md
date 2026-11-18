---
status: Accepted
date: 2026-11-18
areas: [model, training]
---

# ADR — Pretrained backbones: frozen, or 20 head epochs then fine-tuning within the 100-epoch budget

Context: the plan compares ImageNet backbones "frozen, then fine-tuned" (P1–P3) under the shared protocol.
Decision: builders return the backbone frozen, behind built-in input adaptation (resize, grey to 3 channels,
rescale). Frozen runs use the protocol unchanged. Fine-tuned runs set `ExperimentConfig.fine_tune =
{"after": 20, "learning_rate": 1e-4}`: 20 head-only epochs (cosine from 1e-3), then every layer except
BatchNormalization is unfrozen (`p1.train.unfreeze`) and the other 80 epochs run with a cosine from 1e-4.
Same 100 epochs and seeds as every model. Pretrained models are compared on total parameters as well as trainable.
Why: the book's recipe (ch. 8): a random head's gradients would damage the pretrained features, and frozen
BatchNorm keeps its statistics; `training=False` alone did not keep them fixed in Keras 3 (measured). A frozen
backbone's trainable count (5,193 for P1) hides the 0.9 M parameters it stores and runs.
Rejected: fine-tuning from the first epoch (head gradients hit the backbone); a longer budget for pretrained
models (unequal budgets); BatchNorm trained on the new data (small batches of a new domain; untested).
