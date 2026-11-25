---
status: Proposed # not in force: a draft from the 2026-11-25 overnight search, awaiting the author's decision
date: 2026-11-25
areas: [model, training, evaluation]
---

# ADR — Final model: width 32 with convolutions (2, 1, 1), 300 epochs (proposed)

Context: an overnight search (`research/NOTES.md`, about 300 runs, validation and 3-fold CV only) found no approach
that breaks the accuracy ceiling; two changes to the current model help a little on both ranked criteria.
Decision (proposed): `cnn_base` width 32, `convs_per_stage` (2, 1, 1) (120,617 trainable parameters), 300-epoch
cosine, everything else as `ADR-final-model-source-aug-cnn-w32`: 87.45% validation over seeds 19–24 (current
recipe 87.30%), run `20261125-135110_cnn_base_6ab9713c` for seed 19 (3,945 / 4,500). It would supersede that ADR.
Why: 300 epochs instead of 100 adds +0.20 [−0.05, +0.44] in the project pipeline and +0.30 [+0.14, +0.46] in CV,
with no further gain shown at 600 or 1,000; dropping one convolution removes 23% of the parameters and about 16% of the CPU time
(504 ms against 603) and is not shown to cost accuracy (CV −0.04 [−0.22, +0.15] against the full model).
Rejected: the full model at 300 epochs (not shown to differ, more parameters); width 24 (2, 1, 1) (71,457
parameters, 0.20 below the full width-32 model in CV); GAP head (−0.39 [−0.62, −0.17]); teachers, SAM, stronger augmentation, width 48 (no
gain shown); dropping 102 rejected training labels (+0.09 in CV, optional); ensembles (26x the parameters).
Open: whether the hold-out is scored again for this model (`ADR-final-model-holdout-protocol` scored it once).
Second round (same day, `research/NOTES.md` Result 5): the author questioned the 300 epochs. At a fixed 100 epochs no
new approach (CoordConv, autocorrelation channel, SWA, contrastive loss, SiLU/GELU, squeeze-and-excitation) shows a
gain, and `convs_per_stage` (2, 1, 1) at 100 epochs scores 87.16% against 87.30% (−0.14 [−0.34, +0.06]). If the budget
stays at 100 epochs, the current model (`ADR-final-model-source-aug-cnn-w32`) stays and this ADR is dropped.
