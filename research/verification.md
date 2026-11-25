# Independent verification of the overnight search (research/NOTES.md)

CPU only. Every number below is recomputed with my own code from `out/*.json` and `out/*_probs.npy`; the folds were rebuilt with `StratifiedKFold(3, seed 19)` on train ∪ val. For all 205 runs, the argmax of the saved probabilities reproduces the stored `correct` count.

## Verdicts

| # | Claim | Verdict | Recomputed evidence |
|---|---|---|---|
| 1 | 300 > 100 epochs | **CONFIRMED** | Val 87.12 → 87.52 (+0.39), all 6 seeds higher, [+0.26, +0.52]. CV +0.30, naive [+0.14, +0.46] reproduces; fold-averaged +0.31 / +0.32 / +0.28; image + seed variance [+0.08, +0.52]; Nadeau–Bengio [−0.02, +0.62]. McNemar p < 0.001 / 0.09. CV images never used for validation: +0.29. Against deterministic `base`: +0.23 [+0.02, +0.43]. Plateau at 600 / 1,000 epochs holds (+0.02 / −0.01, ±0.3). |
| 2 | (2,1,1) = (2,2,1) at 300 epochs | **CONFIRMED WITH CAVEAT**: "not shown to differ" | CV −0.04, naive [−0.22, +0.15] reproduces; image + seed [−0.21, +0.14]; Nadeau–Bengio [−0.41, +0.33]; McNemar p 0.60 / 0.87. A 0.2-point loss is not excluded. The validation lead (87.58 vs 87.51) did not replicate. |
| 3 | w24 (2,1,1) at 300 epochs ≥ current recipe | **CONFIRMED WITH CAVEAT**: "no worse by more than ~0.15", not "at least as accurate" | CV +0.10, naive [−0.03, +0.23] reproduces; image + seed [−0.07, +0.27]; Nadeau–Bengio [−0.15, +0.35]. Reference is non-deterministic `run.py`; against deterministic `base` on val: −0.09. Against w32 at 300 epochs: **−0.20** [−0.39, −0.01]. |
| 4 | SAM / EMA / aux / distillation / augmentation / regularisation: no gain | **CONFIRMED WITH CAVEAT**: "no gain shown" | Means match. Three seeds cannot detect effects below ~0.45 points. All 7 distillation variants at 100 epochs beat `base_nd` (+0.03 to +0.34); `d_spec3_t2` +0.22 [+0.11, +0.33]. At 300 epochs: +0.08 [−0.64, +0.80]. |
| 5 | More data helps (86.68 / 87.16 / 87.40) | **CONFIRMED WITH CAVEAT** | Means match (100% = `base` seeds 19–21; all 6 seeds: 87.29). 50 → 100%: +0.72 (3/3 seeds). 75 → 100%: +0.24 [−0.44, +0.91], not significant. Confounded with step count (problem 3). |
| 6 | Image-domain CNN not better | **CONFIRMED WITH CAVEAT** | 87.04 vs 87.40 (non-junk 95.61 vs 95.98) matches; −0.36 [−0.98, +0.27]. It sees imperfect reconstructions (twin ghosts), so it is not a ceiling. |

## Checks

**A. Leakage: none found.**
- No research script reads test labels or predicts on test.
- `load_fold`: dev = train ∪ val; the junk detector is refitted on each fold's training part (17,000 / 8,500); validation-fold images are never trained on.
- All teachers (`*_fv_*`) were trained on standard-split training rows and are used only in standard-split runs.
- `--oof` / `--drop` use out-of-fold predictions on training rows only (102 of 18,785 = 0.54%, matches).
- `load()` loads the cached, label-free test junk scores, which nothing uses.

**B. Parity.** Identical: AdamW (1e-3, weight decay 1e-4, no decay on bias/gamma/beta), cosine to 0 over epochs × ceil(n/128) steps, batch 128, smoothing 0.05 (same formula as Keras), `SRC_AUG` = the final model's augmentation, dropout 0.3, redraw seeds, prediction. Differences:
- (i) 8 untrusted reconstructions dropped (18,777 vs 18,785), not kept as original spectra.
- (ii) Determinism off from wave 2.
- (iii) Distillation mixes smoothed labels with the teacher.
- (iv) Per-seed results differ from the project (3932 / 3938 / 3929 vs 3936 / 3931 / 3918).

Only (ii) can bias comparisons between research runs (problem 1).

**D. Statistics.** The naive t treats seeds that share images, and folds whose training sets overlap, as independent. Smallest effect detectable at 80% power: CV ~0.25 (naive) / ~0.3 (with image variance) / ~0.5 (Nadeau–Bengio); val ~0.5 (3 seeds) / ~0.25 (6 seeds). Claim 1 is robust; claims 2–3 are "not detectably different".

**E. Multiple comparisons.** ~60 configurations on the same 4,500 images, with 2-degree-of-freedom intervals: about 3 false "significant" results are expected, and 4 occur (`d_spec3_t2` +; `a_el15`, `a_sc125`, `h_ls10` −). Only claim 1 clearly survives, because it replicates on CV images never used for selection.

## Problems (ranked)

1. **The baseline is not the submitted recipe.** Claims 1 and 3 compare against non-deterministic `base_nd`. Deterministic `base` beats it by +0.17 [+0.03, +0.30] (6/6 seeds), though 3 of those runs come from an older `run.py`. Gains over the real model may be 0.1–0.2 smaller. Compare the `official.py` runs with the project runs 3936 / 3931 / 3918.
2. **Claim 3 framing.** At 300 epochs, the 71k model is 0.20 below w32 (CV). It "ties" only with the 100-epoch reference.
3. **Learning curve.** At fixed epochs, 50% of the data gets half the steps, and steps alone are worth ~+0.4 points (`run.py:47-49`, `:157`). "~+0.85 per e-fold" does not match the data: a least-squares fit gives 1.05.
4. **Intervals.** The naive t is anti-conservative. The `cmp.py:203,211` sign test counts each image once per seed, so its p-values are too small.
5. **The EMA test is vacuous.** With cosine decay to 0, EMA ≈ final weights (2/3 seeds identical). `run.py:185-186` duplicates the finalisation `fit()` already does (keras `trainer.py:447`). BatchNorm statistics are not averaged.
6. **Distillation "within noise"** is judged inconsistently (claim 4). SAM, EMA and aux were tested once each, at 100 epochs only.
7. **SAM** updates the BatchNorm statistics in both passes, including at the perturbed weights (`run.py:139-147`).
8. **Table errors.**
   - "Width 32 GAP" uses 2 seeds (seed 21 crashed: `logs/s_w32_gap_fv_s21.log`).
   - The width-48 row mixes pipelines and determinism settings.
   - "Baseline reproduced 87.40" should read "re-implemented" (the project gives 87.30).
9. **Reproducibility.**
   - `research/` is untracked.
   - The outputs come from at least 5 versions of `run.py`.
   - NOTES line 5 still says "(git-ignored? no: add to .gitignore)".
   - The `e1_image_domain.py` docstring says "ceiling".
