---
status: Accepted
date: 2026-12-01
areas: [training, evaluation]
---

# ADR — NeuroHIO B2 is trained outside the one-recipe rule, and the report says so

Context: ADR-fixed-budget-100-epochs gives every neural experiment and the final model one recipe: a single
100-epoch cosine run from 1e-3, final weights, op determinism. B2, now the final model, was not trained that way.
Decision: B2 is a recorded exception. Its two teachers train for 160 epochs each, the Guesser for 100, the Reader
for 100 on targets that mix the label with the teachers, and the Reader for 12 more on Fixer output: 212 epochs
for the submitted weights. It uses warm-up, weight averaging (EMA 0.995), a thin-stroke filter on the training
images, and XLA without op determinism. Kept from the rule: fixed epoch counts, final weights, no use of the
validation set during training, seeds 19–21, and the paired comparison with the CNN on the same split.
Why: the Fixer between B2's two networks has no weights, so the networks train one after the other. Controls at
the same seeds show the extras alone do not lift a spectrum CNN: warm-up + EMA + thin filter −0.21 [−0.92, +0.51],
200 epochs + EMA −0.03 [−0.67, +0.61], teachers on a 243,387-weight CNN 87.32% → 87.24%.
Not shown: no run removes the teachers, the EMA or the filter from B2 itself, so their share in its gain is
unknown. The report states this, the longer training (27 min against 10 for Cell 1) and that reruns differ.
Rejected: describing B2 as within the rule because each stage has 100 epochs (it hides the teachers and the
fine-tune); retraining B2 under the exact recipe (a single run cannot train both networks).
