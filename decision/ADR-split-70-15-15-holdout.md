---
status: Accepted
date: 2026-11-16
areas: [data, evaluation]
---

# ADR — 70 / 15 / 15 split with an untouched hold-out test set

Context: ADR-stratified-split-and-seeds allows either a final hold-out split or k-fold. Model selection
will use early stopping and many comparisons on the validation split, which makes it optimistic.
Decision: `p1.data.make_split` with seed 19 gives train 21,000 / validation 4,500 / test 4,500, stratified
and shuffled; the test part is taken first. Test is scored once, for the final model only (in the
end it was read four times, all disclosed: ADR-later-holdout-reads). Junk flags
come from a detector fitted on the training part (≈ 10.4% junk in every part).
Why: an untouched test set gives one unbiased estimate after all tuning (Chollet & Watson, 2025, ch. 5),
and 4,500 images keep the standard error near 0.6 points. Seed repeats handle variance on validation.
Rejected: the EDA's 80/20 split (no hold-out left; its baseline is re-run on this split instead);
k-fold for every run (5× the cost for many models; kept for a few key comparisons if needed).
