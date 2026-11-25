# Independent check of round 2 (fixed 100-epoch budget)

Reviewer: Claude Opus 5.5, effort high, 2026-11-25. Read-only; no training; the hold-out test part was not read.
The report below is the reviewer's, saved as returned. It was written before `a10_round2.py` switched its reference
from the mean of `base_nd` and `n_plain` to `n_plain` alone (the reviewer's own recommendation), and before the
stronger weight-averaging test `n_swa50` was run.

## Verdict

1. The new code is correct. No bug that would change a number. The SupCon loss, the two-view batches, the SWA
   averaging, the BatchNorm recompute, the frozen probe, the autocorrelation and CoordConv all pass numerical checks.
2. Every quoted number matches what was recomputed from the 90 saved probability files. No mismatches.
3. "No gain shown" is the right reading. It is, if anything, too generous to CoordConv and GELU + SWA. After
   correction for 13 tests nothing survives. A global test across the 14 non-probe configurations finds no
   difference: F = 0.95, p = 0.50.
4. The design can only detect about 0.25 points per comparison, or 0.43 with a family-wise correction. Gains of
   0.1–0.2 are not ruled out. Gains of about 0.3 or more are unlikely for every single change.
5. This round contradicts one claim in NOTES.md. The "non-deterministic runs score 0.17 below" penalty looks mostly
   like a low draw of `base_nd`, so the round-1 gains measured against `base_nd` are probably inflated by about 0.1.

## 1. Correctness of the new code

**(a) SupCon and the two-view batches: correct.**
- `supcon_loss` gives 7.188977, the same as a loop-based numpy version of Khosla's L_out, on random data.
- The self-pair is masked out of both the denominator and the positives. Positives are all other samples with the
  same label, so they include the other view.
- An anchor with no positive adds 0 but still counts in the mean. Harmless.
- `two_view_epoch`: with n = 18,777 and batch 128 it yields 18,776 samples in 147 batches, equal to
  `steps_per_epoch`. In every batch, view 1 and view 2 hold exactly the same digits (64 + 64; the last batch 44 + 44).
- The two views use different redraw seeds.
- Confound: `n_supcon` changes two things at once, the contrastive term and the sampling (half the digits per
  epoch, each drawn twice). There is no CE-only two-view control.

**(b) SWA: correct.**
- The held schedule holds the cosine value from step 75 × 147 on: 1.46e-4.
- `Average` takes 0-based epochs 75–99, 25 snapshots; all SWA JSON files record `swa_snapshots = 25`.
- It averages trainable variables only (BatchNorm gamma and beta included); the moving statistics are recomputed.
- The BatchNorm recompute works: momentum i/(i+1) in eager calls gives exactly the cumulative mean of the batch
  means and variances (checked in Keras 3.15). Momentum is set back to 0.99. Dropout comes after every BatchNorm.
- The pre-averaging score is taken before the weights are replaced.
- Nit: the recompute uses 36 × 512 = 18,432 samples, not all of them.

**(c) Autocorrelation and CoordChannels: correct.**
- Channel 0 equals the input. Zero lag lands at (16, 16), the same pixel as the DC bin. The output is point-symmetric.
- Against the true autocorrelation IFFT(|FFT(g)|²) on 1,000 validation sources: correlation 0.9994 at the median,
  0.980 at the minimum; median RMS error 0.014 (0.0002 with each image's exact log range). The true per-image log
  range is 4.60 at the median, 5–95% [3.90, 5.09]. So 4.6 is the right fixed value and costs almost nothing.
- CoordChannels: (16, 16) maps to (0, 0, 0). Rows run from −1 to 0.9375, not 1 as the docstring says (cosmetic).
- Cosmetic: `Autocorrelation` defaults to `log_range=4.5`, while the docstring and the jobs use 4.6.

**(d) Linear probe: correct.**
- `net.layers[:-1]` are frozen; only the softmax Dense layer trains. A frozen BatchNormalization uses its moving
  statistics even when called with `training=True` and leaves them unchanged (checked).
- The projection head uses the Flatten output, before dropout. During stage 1 the classifier gets no gradient.
- Minor: dropout 0.3 stays active during the probe; the probe learning rate (3e-3, 15 epochs) was not tuned.

**(e) Fairness: fair, with two caveats.**
- All runs use the same 18,777 training rows, 147 steps × 100 epochs, the same 4,500 validation images and scoring.
  Plain `flex2` is identical to `cnn_base` width 32.
- Caveat 1: the combinations were chosen after looking at the same validation set (GELU + SWA after the first
  seeds; the two "together" configurations after the single changes finished, with SiLU as the better-looking
  activation). So "GELU + SWA excludes zero" carries selection bias.
- Caveat 2: every change runs at the baseline's hyperparameters, which slightly favours the baseline.

**Hold-out.** Nothing in run.py, newmodel.py, a10_round2.py or common.py indexes `split.test`. `prepare_data()`
loads the whole npz as before, and the cached, label-free junk-detector scores of the test images, computed before
this round. `p1.runner` (official.py) has no test scoring.

**Metadata nits.** `n_c211*.json` records `cps: "2,2,1"`, an unused default (the real layout is in `stages`;
`params = 120,617` confirms it). NOTES.md "Files" does not list newmodel.py or a10_round2.py.

## 2. Recomputed numbers

All 15 tags × 6 seeds recomputed from `_probs.npy` and checked against each JSON file: 0 mismatches. base_nd 87.12,
n_plain 87.23, rerun difference +0.11 [−0.06, +0.28]. SWA pre-averaging mean 87.09.

## 3. Statistics

Differences in accuracy points. "Ref" = per-seed mean of `base_nd` and `n_plain`.

| change | vs ref | vs n_plain only | vs base_nd only | seed-t p | seeds and images bootstrap |
|---|---|---|---|---|---|
| CoordConv | +0.15 [+0.02, +0.28] | +0.09 [−0.00, +0.19] | +0.20 [+0.01, +0.40] | 0.033 | [−0.09, +0.39] |
| autocorrelation | +0.14 [−0.01, +0.29] | +0.09 [−0.02, +0.19] | +0.20 [−0.02, +0.41] | 0.057 | [−0.17, +0.45] |
| SWA | +0.07 | +0.01 | +0.13 | 0.48 | [−0.21, +0.33] |
| SupCon + CE | +0.12 | +0.07 | +0.18 | 0.14 | [−0.12, +0.38] |
| SupCon, then probe | −0.24 [−0.43, −0.06] | −0.30 [−0.46, −0.14] | −0.19 | 0.020 | [−0.58, +0.09] |
| SiLU | +0.14 | +0.09 | +0.20 | 0.12 | [−0.12, +0.40] |
| GELU | +0.09 | +0.04 | +0.15 | 0.32 | [−0.17, +0.35] |
| SE | +0.08 | +0.02 | +0.13 | 0.24 | [−0.18, +0.32] |
| GELU + SWA | +0.15 [+0.03, +0.27] | +0.10 [−0.05, +0.24] | +0.21 [+0.06, +0.36] | 0.025 | [−0.08, +0.38] |
| four architecture changes | +0.14 | +0.09 | +0.20 | 0.079 | [−0.17, +0.46] |
| all six | +0.03 | −0.03 | +0.09 | 0.75 | [−0.31, +0.35] |
| (2,1,1) | +0.06 | +0.01 | +0.12 | 0.28 | [−0.19, +0.32] |
| (2,1,1) + GELU + SWA | +0.05 | −0.00 | +0.11 [+0.03, +0.18] | 0.26 | [−0.19, +0.29] |

- **The two "significant" gains depend on the reference.** Against `n_plain` alone (same code, same batch) no
  positive interval excludes zero. `base_nd` (87.12) is the lowest of the 14 non-probe configurations (average
  87.28), so mixing it in shifts every difference up by about 0.055. Use `n_plain` as the primary reference.
- **Multiplicity.** Holm over 13 tests: smallest p 0.020 against a threshold of 0.0038; nothing survives, not even
  the SupCon-probe loss. One-way ANOVA over the 14 configurations without the probe: F = 0.95, p = 0.50. With the
  probe added, p = 0.001: the probe variant is the only real outlier, and against `n_plain` it is solid
  (p = 0.0045, 0 of 6 seeds above the reference). In a null simulation (single-run SD 0.147) the expected best of
  13 differences is +0.10 and its 95th percentile +0.19; the observed best is +0.15.
- **Seed pairing buys nothing.** Seed effect in a two-way ANOVA: F = 0.66, p = 0.65. The paired intervals are
  valid but give no variance reduction.
- **Smallest detectable effect.** SD of the per-seed differences 0.176. With 6 seeds, α = 0.05, 80% power: 0.25
  points; with Bonferroni over 13 tests 0.43. With 12 seeds 0.16; with 20 seeds 0.12.
- **Image-level analysis** (sign-flip permutation over the 4,500 images, correctness averaged over seeds):
  CoordConv p = 0.08, GELU + SWA p = 0.057, SupCon-probe p = 0.062; everything else p ≥ 0.10. The two-way bootstrap
  includes zero for every row.
- **"The changes do not add up"** suggests an interaction the data cannot show. Better: "the combinations are no
  better than the single changes, which is what one expects if none of them has an effect."

## 4. Weak tests, ranked by how likely a stronger test changes the conclusion

1. **SWA.** Holding the rate at 1.46e-4 costs about 0.15 at the end point (87.09 before averaging against 87.23
   for plain); averaging only wins that back (+0.16 [−0.05, +0.37] within the same runs). At such a low rate 25
   per-epoch snapshots sit close together. Fairer at 100 epochs: hold from 50% (lr ≈ 5e-4) or a short cyclic rate;
   average every ~20 steps; recompute BatchNorm as now.
2. **SupCon + CE.** No two-view CE-only control; temperature 0.1 and weight 0.5 not tuned; only 64 digits per
   batch; residual junk labels hurt a contrastive loss. Even tuned, the best case is probably the size of the
   current +0.07 against `n_plain`.
3. **Two-stage contrastive probe.** 85 contrastive epochs is far below what the method is usually given; at a
   fixed 100 epochs it is structurally handicapped. Its loss says little about the idea itself.
4. **SiLU and GELU** ran at ReLU's learning rate and weight decay. Unlikely to change anything.
5. **Not weak tests:** autocorrelation (the fixed range costs nothing; the channel is a fixed function of the
   input), CoordConv (the Flatten head already keeps position), SE (standard placement and reduction).

## 5. What this round contradicts in research/NOTES.md

- **The non-deterministic penalty.** NOTES says non-deterministic runs score "about 0.17 points below
  deterministic ones (87.12% against 87.29%)". Here `n_plain` (non-deterministic, same seeds) scores 87.23%, only
  0.06 below. With a single-run SD of about 0.15, the 0.17 gap looks mostly like a low `base_nd` draw.
- **Round-1 gains against `base_nd` are probably inflated by about 0.1** (for example distillation with three
  spectrum teachers +0.22, with temperature 2 +0.34).
- No contradiction: (2,1,1) ≈ (2,2,1); f/k errors (reference 59.2; SiLU's 55.8 is the lowest, inside noise);
  "three seeds cannot detect below about 0.45" (0.54 with this round's SD).
