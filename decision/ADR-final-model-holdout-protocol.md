---
status: Accepted
date: 2026-11-21
areas: [evaluation]
---

# ADR — Pre-registered, report-only hold-out score for the final model (the width-32 CNN)

Context: ADR-split-70-15-15-holdout reserves a 4,500-image test part, scored once for the final model only;
the model is now frozen (ADR-final-model-source-aug-cnn-w32), so the scoring rules must be fixed before the score exists.
Decision: `results/final-model-holdout-plan.json` pins the model, data and scorer sha256, the split, CPU inference with
the Cell 2 `predict_fn` (batch 128), the primary metric (correct / 4,500, junk included), the secondary metrics
(non-junk accuracy with train-fitted junk flags, ceiling, per-class recall, confusion) and a 95% Wilson interval.
`scripts/score_holdout.py` refuses to run unless the plan is approved and committed and every hash matches, and
writes the result once. The score is reported only: no model, setting or other model changes because of it.
Why: fixing the metrics and their uses in advance keeps the one unbiased estimate unbiased; hash gates stop a
different file or split from being scored by mistake. Wilson is closed form: no seed, the same answer every time.
Rejected: the ensemble plan (`hybrid_cnn-holdout-plan.json`, superseded: wrong model); a bootstrap interval (needs a
seed, no gain at n = 4,500); acting on the score (turns the test part into validation data).
Scope: the CNN's read of 22 Nov. B2's read follows ADR-b2-holdout-protocol; all four reads: ADR-later-holdout-reads.
