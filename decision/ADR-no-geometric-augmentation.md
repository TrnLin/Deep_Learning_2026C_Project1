---
status: Superseded by ADR-small-centred-rotation-augmentation # small centred rotations kept labels and helped; every other rejection here carries over
date: 2026-11-16
areas: [data, training]
---

# ADR — No geometric augmentation by default

Context: pixel position means frequency, with the DC term fixed at (16, 16). Orientation (near vertical
for `b`, `c`, `e`; diagonal for the rest) and spiral direction are class cues (EDA §2.5, §5.2–§5.5).
Decision: no shifts, crops, zooms, flips or rotations in the default pipeline. Never use Keras
`RandomFlip`/`RandomRotation` on this data: they pivot on (15.5, 15.5) and move the centre. Regularise
with dropout, weight decay, early stopping and model size instead. A class-restricted centred transpose
stays an optional ablation (§10.2).
Why: shifts and crops create impossible spectra. Every centred mirror or rotation breaks orientation or
spiral direction for some classes, e.g. a transposed `d` points like `b`, and transposed `f`/`k` spirals
turn the wrong way (§5.4). The hidden test set shares the training orientations, so invariance gains nothing.
Rejected: standard image augmentation (invalid inputs); centred rotation/mirror for all classes
(destroys class cues).
