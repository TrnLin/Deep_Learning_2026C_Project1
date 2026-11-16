---
status: Accepted
date: 2026-11-16
areas: [data, training]
---

# ADR — Remove junk single-line images from the training split

Context: about 10.4% of the images (3,126) are a single bright bar through the centre, and their labels
are random (EDA `notebooks/01_eda.ipynb` §6: label spread p = 0.15; junk-only models reach chance level).
Decision: drop images with junk score > 0.5 from training only. The detector (PCA-50 → k-means 30 →
label evenness ≥ 0.97 → logistic score) is fitted on the training split, and Cell 1 rebuilds it with a
fixed seed. Validation and test images are never removed; `predict_fn` returns a letter for every image.
Why: junk only teaches noise. Cleaning raised validation accuracy by 1.0–2.0 points for all 4 classical
models tested (§6.6, §9.3). The detection is stable across cluster counts and seeds (≥ 99.4% agreement).
Rejected: keep junk (adds random-label noise); remove junk from validation/test too (impossible on the
hidden test, and it would hide the real ≈ 90.7% ceiling); a per-image brightness rule (not separable, §6.1).
Confirm with the CNN ablation: with vs without junk, threshold 0.2 / 0.5 / 0.8 (§10.2).
