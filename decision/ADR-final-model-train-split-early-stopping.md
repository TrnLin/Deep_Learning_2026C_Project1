---
status: Superseded by ADR-fixed-budget-cosine-training # early stopping biased the comparison against large models
date: 2026-11-16
areas: [training, evaluation]
---

# ADR — Final model trains on the training split with early stopping

Context: the reduced notebook's Cell 1 must retrain the final model from scratch. It could train on the
training split only, or on all non-junk data for a fixed number of epochs.
Decision: Cell 1 rebuilds the 70/15/15 split, removes junk from the training part only, and trains with
early stopping on validation loss (best weights restored), exactly as every experiment does
(`p1.train.train_model`, `p1.runner.run_experiment`).
Why: the submitted model is then the configuration the report measures, so its validation and hold-out
test scores describe it directly, and Cell 1 needs no epoch count chosen elsewhere.
Rejected: retraining on all data for a fixed epoch count (≈ 28% more data, but the submitted model could
not be scored on unseen data and stopping would rest on another run's epoch count).
