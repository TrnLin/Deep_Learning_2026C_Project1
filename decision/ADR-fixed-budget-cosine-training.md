---
status: Superseded by ADR-fixed-budget-100-epochs # a one-seed pilot was too thin to rule out under-training at 60 epochs
date: 2026-11-16
areas: [training, evaluation]
---

# ADR — Every neural model trains for a fixed 60-epoch cosine budget, 3 seeds each

Context: early stopping on validation loss cut wide models off while their accuracy was still rising
(width 32 kept 82.2% at epoch 5 but reached 84.6%), so it, not the models, decided the comparison.
Decision: every neural experiment and the final model train for exactly 60 epochs, the learning rate
decaying from 1e-3 to 0 along a cosine, keeping the final weights (`p1.runner.PROTOCOL`). Validation
only measures. Every configuration gets seeds 19, 20, 21; results are mean ± sd, compared paired by seed.
Screening uses this one recipe for all; finalists get the same small tuning grid each.
Why: equal budget and seeds give each model the same chance, and no epoch is selected on the validation
set that is reported. Pilot: 100 epochs added only 0.2–0.4 points (within seed noise) for 67% more time.
Rejected: early stopping on validation loss (biased against large models, noisy); on validation accuracy
(selects on the reported set); 100 epochs (no measurable gain). Training the final model on training +
validation images is left open; Cell 1 still trains on the training split.
