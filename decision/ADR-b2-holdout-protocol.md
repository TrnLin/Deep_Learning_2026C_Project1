---
status: Accepted
date: 2026-12-01
areas: [evaluation]
---

# ADR — A second pre-registered hold-out score, for NeuroHIO B2

Context: ADR-final-model-holdout-protocol scored the width-32 CNN on the test part once (87.07%) and ruled out any
other score. On 2026-12-01 the lecturer agreed that NeuroHIO B2 may be submitted, so the final model changes.
Decision: score the frozen B2 file (`exports/second_proposal_model/second_proposal_model.keras`, seed 19, Reader
fine-tuned) on the test part once, under `results/b2-holdout-plan.json` and `scripts/score_holdout_b2.py`. Same
metrics, Wilson interval, hash gates and write-once rule as for the CNN. B2's labels depend on the device, so the
plan fixes three runs of the same file: GPU batch 1,024 (primary), CPU and a GPU repeat (secondary). It also fixes
a paired comparison with the CNN's stored test predictions. The score is reported only: B2 stays the final model.
Why: the report needs an unbiased number for the model that is submitted. B2 was built and chosen on the training
and validation parts only, so its first test score is still unbiased; the report says the test part was used twice
(four times after two later report-only reads the same day: ADR-later-holdout-reads).
Rejected: reporting only the CNN's test score (it is not the submitted model); scoring seeds 20 and 21 or the
pre-fine-tune files (more looks at the test part with no use); CPU as primary (B2's reported numbers are GPU ones).
