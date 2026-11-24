---
status: Accepted
date: 2026-11-23
areas: [data, training]
---

# ADR — Source-domain augmentation replaces spectrum rotation

Context: phase retrieval (Fienup HIO, `p1.phase`, no labels) shows every image is `minmax(log1p(|fftshift(fft2(s))|))`
of a small handwritten digit (median round-trip error 0.0026). Rotating the spectrum interpolates it and dims its
outer bands (×0.90); changing the digit gives exact spectra.
Decision: each epoch, every trusted training digit (round trip ≤ 0.02) is turned ±12°, sheared ±0.2, scaled and
stretched ±8% and bent by a 1 px elastic field, redrawn at 3× and passed through the forward model (`p1.augment`
`src_*`); untrusted images stay as they are. It replaces `rotate: 10`. Retrieval runs once on the training part with
8 starts and 800 + 100 iterations; Cell 1 repeats it (~5 min on a GPU, ~7.4 h on a CPU). The model is unchanged and
`predict_fn` never uses retrieval.
Why: 3 seeds 87.30%, +0.79 [−0.10, +1.67] over spectrum rotation, every seed up; 3-fold CV +0.76 [+0.04, +1.47],
every fold up; radial brightness within 1.5% of real spectra; digits shifted ×1.5 beyond training: 90.4% vs 84.5%.
Rejected (seed-19 pilots vs 87.47%): source rotation only 86.76%; affine without elastic 87.13%; + stroke thickness
87.24%; elastic 2 px 86.96%; ranges ×1.5 86.91%. Cheaper retrieval (4 starts, 400 iterations, ~1.3 min GPU / ~85 min
CPU, same quality) was not used in Cell 1, which must retrain the frozen model.
