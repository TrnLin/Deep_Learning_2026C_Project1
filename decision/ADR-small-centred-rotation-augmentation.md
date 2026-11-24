---
status: Superseded by ADR-source-domain-augmentation # changing the rebuilt digit gives exact spectra and beat spectrum rotation on 3 seeds and 3-fold CV; the rejections here carry over
date: 2026-11-19
areas: [data, training]
---

# ADR — Small rotations about the DC term are the one training augmentation

Context: under the 100-epoch protocol `cnn_base` reaches 100% training accuracy by epoch 25. The previous ADR
rejected 90° turns and mirrors (they break orientation or spiral cues) but never tested small angles.
Decision: allow `augment={"rotate": 10}` (`p1.augment`): each epoch, every training image is rotated by U(−10°, 10°)
about pixel (16, 16), with cubic interpolation, periodic edges, clipping, the DC term kept as the maximum and
min-max scaling again. It runs in the input pipeline, so the saved model is unchanged; Cell 1 must include it
when the final model uses it. The protocol default stays no augmentation, so earlier runs remain comparable.
Shifts, crops, zooms, flips, transposes, 90° turns and Keras `RandomFlip`/`RandomRotation` stay rejected.
Why: a small rotation of the source image rotates its spectrum, keeping spiral direction and radial profile, within
each class's orientation spread. `cnn_base` width 32: +0.88 points [+0.02, +1.75] over 3 seeds (86.51%), every seed
up; clean-train minus non-junk validation gap 5.8 → 5.0. No change in parameters or inference time.
Rejected: mixup α 0.2 (+0.33 [−0.48, +1.15], nothing on top of rotation); gamma + noise (baseline level); bilinear
sampling (keeps ×0.54 of centre sharpness at 10° vs cubic ×0.72); Lanczos-3 (overshoots to 1.10 next to the DC).
