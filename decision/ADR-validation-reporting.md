---
status: Accepted
date: 2026-11-16
areas: [evaluation]
---

# ADR — Report validation accuracy on all and on non-junk images

Context: about 10% of validation (and probably test) images are junk with random labels, so no model can
beat ≈ 90.7% overall accuracy (1 − 0.104 × 8/9; EDA §6.7). The baselines leave only ~12 points of headroom.
Decision: report validation accuracy on **all** images (the metric the hidden test uses) and on
**non-junk** images (what the model can learn), against the ceiling. Repeat key comparisons over several
seeds. The baseline to beat is the PCA-100 + RBF-SVM: 79.2% on all and 86.7% on non-junk images (§9.2).
Why: an all-images score alone mixes model quality with irreducible junk noise. Gains will be a point or
two, which is the size of seed-to-seed variation.
Rejected: reporting only overall accuracy (hides where the errors are); reporting only non-junk accuracy
(not what the hidden test measures).
