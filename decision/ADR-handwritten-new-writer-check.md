---
status: Accepted
date: 2026-11-22
areas: [data, evaluation]
---

# ADR — Author's hand-written digits as a test-only new-writer check

Context: the hold-out split (ADR-split-70-15-15-holdout) comes from the same file as the training data, so it
cannot show how the model handles digits from a writer it has never seen.
Decision: the author's own hand-written digits, drawn as sources and pushed through the forward model
(`scripts/evaluate_handwritten.py`, outputs in the git-ignored `private_test/`), are scored with frozen models
only. No model or setting is chosen on them; they stay out of the reduced notebook and the saved model.
Why: §5 of the instructions bans external data for training and validation; self-written test data is neither.
It adds real handwriting to the shift-robustness test. One writer and few digits: supporting evidence, not an
accuracy figure. The hold-out stays the final test.
Rejected: MNIST (external data, and possibly where the dataset's digits come from, so it may overlap the training
and instructor sets); using these results to pick settings (that makes the set validation data, which §5 forbids).
