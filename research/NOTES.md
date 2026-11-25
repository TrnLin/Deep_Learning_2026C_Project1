# Overnight search for a better model (2026-11-25)

Question: is there a model approach that beats the submitted one (`cnn_base` width 32, source-domain augmentation,
100 epochs, 87.30% validation over seeds)? Everything here is **validation only**: the validation part of split
`ce1ae4ceb3b1` (4,500 images) or 3-fold cross-validation on the 25,500 development images. The hold-out test part
is never read. Summary page: `personal/pages/overnight-model-search/overnight_model_search.html`.

## Files

- `run.py`: one research run (`--domain spec | img`, `--fold`, `--epochs`, `--stages`, teachers, SAM, ...).
  Its outputs are in `out/` (git-ignored): `<tag>_f<fold or v>_s<seed>.json`, `_probs.npy`, `.keras`.
  The script grew during the night; early runs used earlier versions (same training code, fewer options).
- `official.py`: finalists through `p1.runner` (deterministic, logged in `results/runs.jsonl`, timed).
- `sched.py` (job queue), `jobs_*.txt` (what was run), `summ.py` (means), `cmp.py` (paired differences).
- `a1`–`a9`: analyses (error pictures, junk labels, rejected labels, f/k).
- Second round (fixed 100 epochs): `newmodel.py` (model `flex2`), `a10_round2.py` (summary), `jobs_round2*.txt`,
  `verification_round2.md` (independent check, Opus 5.5).
- `literature.md`: literature search (Opus 5.5). `verification.md`: independent check (Opus 5.5), written before
  the finalists were rerun in the project pipeline.

Research runs re-implement the project recipe in `run.py`. Differences from `p1.runner`: 8 untrusted
reconstructions are dropped instead of kept as original spectra; from wave 2 on TensorFlow op determinism is off
(`--det 0`, about twice as fast). Non-deterministic runs scored about 0.17 points below deterministic ones on the
same seeds (87.12% against 87.29%, 6 seeds each), so research numbers are compared with research references
(`base_nd` at 100 epochs, `base_e300` at 300), and the finalists were rerun with `official.py`.
**Correction from the second round:** a rerun of the same non-deterministic recipe (`n_plain`) scored 87.23%, only
0.06 below the deterministic runs. `base_nd` was a low draw, so the first-round differences against `base_nd`
(Result 3, the 100-epoch items) are probably about 0.1 points too high. Against `n_plain`, 300 epochs is
+0.28 [+0.15, +0.42] (it was +0.39 against `base_nd`).

## Result 1: finalists in the project pipeline (deterministic, 6 seeds unless stated)

| Model (`cnn_base`) | Trainable params | MACs | Validation | Against current, paired by seed | CPU, 4,500 images |
|---|---:|---:|---:|---|---:|
| current: width 32, convs (2,2,1), 100 epochs | 157,609 | 28.6 M | 87.30% | | 603 ms |
| width 32, convs (2,2,1), 300 epochs | 157,609 | 28.6 M | 87.50% | +0.20 [−0.05, +0.44] | 623 ms |
| **width 32, convs (2,1,1), 300 epochs** | **120,617** | 19.2 M | **87.45%** | +0.14 [+0.02, +0.27] | 504 ms |
| width 24, convs (2,1,1), 300 epochs (3 seeds) | 71,457 | 10.9 M | 87.39% | +0.09 [−1.13, +1.31] | 359 ms |

(2,1,1) against (2,2,1) at 300 epochs: −0.05 [−0.32, +0.22]. The intervals count seed-to-seed variation only;
resampling the 4,500 images as well gives [−0.05, +0.33] for the proposed model (final check, `verification_final.md`),
so on validation alone its gain is not significant. CPU timings vary by about 8% between runs. Proposed-model run for seed 19:
`20261125-135110_cnn_base_6ab9713c` (3,945 / 4,500).

## Result 2: 3-fold cross-validation (research runs, 2 seeds, 17,000 training images per fold)

| Model | Params | CV accuracy | Against current recipe (6 fold x seed pairs) |
|---|---:|---:|---|
| current recipe, 100 epochs | 157,609 | 86.93% | |
| width 32 (2,2,1), 300 epochs | 157,609 | 87.23% | +0.30 [+0.14, +0.46] |
| width 32 (2,1,1), 300 epochs | 120,617 | 87.19% | +0.26 [+0.01, +0.52] |
| width 24 (2,1,1), 300 epochs | 71,457 | 87.03% | +0.10 [−0.03, +0.23] |
| width 16 (2,2,1), 300 epochs | 44,249 | 86.75% | −0.18 [−0.35, −0.02] |
| width 16 (2,1,1), 300 epochs | 34,969 | 86.59% | −0.34 [−0.55, −0.12] |
| width 32 (2,2,1), 300 epochs, rejected labels dropped | 157,609 | 87.32% | +0.39 [+0.30, +0.48] |
| width 32 (2,1,1), 300 epochs, rejected labels dropped | 120,617 | 87.28% | +0.35 [+0.19, +0.52] |

The intervals treat the six pairs as independent (seeds share images, folds share training data), so they are too
narrow. The reviewer's stricter analyses keep the 300-epoch gain positive except the most conservative one
(Nadeau–Bengio: [−0.02, +0.62]). (2,1,1) against (2,2,1) at 300 epochs: −0.04 [−0.22, +0.15]: not shown to
differ; a loss of up to 0.2 points is not excluded. Width 24 (2,1,1) is 0.20 below width 32 at the same 300 epochs.

## Result 3: what did not help (validation part, research runs, 3 seeds unless stated)

"No gain shown" throughout: three seeds cannot detect effects below about 0.45 points.

- The same CNN on the digits recovered by phase retrieval (`timg`): 87.04% against 87.40% for the spectrum model
  in the same script (seeds 19–21). It sees imperfect reconstructions (twin-image ghosts), so it is not a
  ceiling. The two domains make different mistakes; one of each averaged gives 3,948–3,957 correct (single
  spectrum model 3,936).
- Distillation, at 100 epochs, against `base_nd`: three digit-domain teachers +0.21; three digit + three spectrum
  teachers +0.21; with temperature 2 +0.34 [−0.05, +0.73]; teacher only +0.11; warps x1.5 +0.13; digit blends
  +0.03; three spectrum teachers, temperature 2: +0.22 [+0.11, +0.33]. At 300 epochs: +0.08 [−0.64, +0.80]. Into
  the 71k and 35k models at 300 epochs: 87.15% (87.31% without) and 86.78% (86.88% without).
- SAM rho 0.05: −0.03. Auxiliary reconstruction head: −0.02. (Both at 100 epochs only. The EMA run is not a valid
  test: with cosine decay to zero the averaged weights equal the final ones.)
- At 300 epochs against `base_e300`: elastic 1.5 px −0.10; ranges x1.25 −0.19; stroke change −0.21; dropout 0.5
  −0.11; label smoothing 0.1 −0.10; learning rate 2e-3 −0.06; weight decay 5e-4 +0.07 (6 seeds); width 48 +0.04;
  600 epochs +0.01; 1,000 epochs −0.01 (no further gain shown; 3 seeds).
- GAP head instead of Flatten: −0.20 at 100 epochs (3 seeds), **−0.39 [−0.62, −0.17] at 300 epochs (6 seeds)**;
  on the (2,1,1) model at 300 epochs 87.17% against 87.55% (6 seeds each), −0.38 [−0.65, −0.11].
- Half-plane input: −0.09 at 100 epochs, −0.45 [−0.96, +0.06] at 300.
- More data, at equal training steps: 50% of the digits (600 epochs) 87.35%, 75% (400 epochs) 87.30%, 100% (300
  epochs) 87.51% (6 seeds). Training on train + validation would add about 0.15 points. (The first
  learning curve, at a fixed 100 epochs, mixed data size with step count: 86.68 / 87.16 / 87.40%.)

## Result 4: where the ceiling is

- Current model, seed 19, 564 validation errors: 400 on flagged junk (the digit 1 with random labels), 22 on thin
  1s the junk detector missed (measured), 54 on 6/9, 88 other. In the recovered digits about 25 of the "other"
  errors are further 1s (with a foot or a flag): an estimate by eye. About 60 errors are ordinary mistakes.
- Junk labels have no structure by file position or neighbour (`a3_junk.py`).
- **f/k = 6/9** (`a7_fk.py`, `a8_fk_picture.py`, `a9_fk_bias.py`): f/k errors on the 901 clean f and k images are
  57 (current recipe, deterministic; 59 non-deterministic), 54 (300 epochs), 54 (width 48), 60 (width 16, 300
  epochs), 52 (digit-domain CNN), 51 (ensemble of 21 spectrum models), 47 (plus 5 digit-domain models). 30 images are wrong for all 21 spectrum models. Shifting the f-against-k
  threshold, cross-fitted over folds: 87.23% → 87.19%. In a common orientation, the 6s called 9 have a straight
  stem like an upside-down 9, and the 9s called 6 have a curled tail (`out/fk_picture.png`).
- **Rejected training labels** (`a5_dropmask.py`): out-of-fold predictions give 102 of 18,785 cleaned training
  digits (0.54%) under 0.05 probability for their own label; almost all are 1s (`out/dropped_train.png`). Training
  without them at 300 epochs: +0.15 [−0.06, +0.37] on validation (6 seeds), +0.09 [−0.07, +0.25] in CV
  (rejection redone inside each fold). Optional; not part of the proposal.

## Result 5: second round, new approaches at a fixed 100 epochs

The user asked for approaches that do not rely on longer training. Each change was added alone to the current
model and trained with the current recipe: 100 epochs, seeds 19–24, research runs (`--det 0`), validation part.
Reference: `n_plain`, the unchanged model in the same batch (87.23%; `base_nd` on the same seeds is −0.11
[−0.28, +0.06], the size of a rerun). Differences are paired by seed, 95% t-interval over 6 pairs.

| Change | Params | Validation | Against unchanged | f/k errors |
|---|---:|---:|---|---:|
| unchanged (`n_plain`) | 157,609 | 87.23% | | 59.0 |
| CoordConv: row, column, radius channels | 158,473 | 87.33% | +0.09 [−0.00, +0.19] | 57.2 |
| autocorrelation channel, IFFT(\|F\|²) inside the model | 157,897 | 87.32% | +0.09 [−0.02, +0.19] | 59.3 |
| weight averaging (SWA), last 25 epochs | 157,609 | 87.25% | +0.01 [−0.24, +0.27] | 57.3 |
| weight averaging, last 50 epochs, every 20 steps | 157,609 | 87.25% | +0.02 [−0.15, +0.19] | 58.0 |
| contrastive loss (SupCon) added to cross-entropy | 157,609 | 87.30% | +0.07 [−0.07, +0.21] | 58.2 |
| contrastive loss only (85 epochs), then linear classifier (15) | 157,609 | 86.93% | −0.30 [−0.46, −0.14] | 60.7 |
| SiLU | 157,609 | 87.32% | +0.09 [−0.12, +0.30] | 55.8 |
| GELU | 157,609 | 87.27% | +0.04 [−0.23, +0.30] | 58.2 |
| squeeze-and-excitation, reduction 8 | 163,237 | 87.26% | +0.02 [−0.17, +0.22] | 57.2 |
| GELU + SWA | 157,609 | 87.33% | +0.10 [−0.05, +0.24] | 56.7 |
| CoordConv + autocorrelation + SiLU + SE | 164,389 | 87.32% | +0.09 [−0.07, +0.25] | 58.3 |
| all six changes together | 164,389 | 87.21% | −0.03 [−0.22, +0.17] | 59.3 |
| convs (2,1,1) at 100 epochs | 120,617 | 87.24% | +0.01 [−0.10, +0.11] | 57.7 |
| convs (2,1,1) with GELU + SWA | 120,617 | 87.23% | −0.00 [−0.18, +0.17] | 56.5 |

- **No gain shown for any new approach.** Every single change is within 0.1 points of the unchanged model, and
  the combinations are no better than the single changes, which is what one expects if none has an effect. The
  design detects about 0.25 points for one comparison and 0.43 after correcting for the comparisons made
  (`verification_round2.md`: ANOVA over all configurations except the two-stage one, p = 0.50).
- Weight averaging raises its own runs (87.09 → 87.25% for the last 25 epochs; 86.59 → 87.25% for the last 50),
  but the held learning rate costs what the averaging gains.
- The two-stage contrastive variant is worse; 85 contrastive epochs are far below what the method is normally
  given, so this says little about the idea outside a 100-epoch budget. Its temperature (0.1), the joint weight
  (0.5) and the classifier stage were not tuned; there is no two-view cross-entropy-only control.
- The autocorrelation layer is accurate (correlation 0.9994 with the true autocorrelation, fixed log range 4.6).
  It is a fixed function of the input, and the Flatten head already keeps position, which may be why neither it
  nor CoordConv adds anything.
- **Convs (2,1,1) at 100 epochs in the project pipeline** (deterministic, seeds 19–24, rows tagged
  `overnight-search`, `epochs:100`): 87.16% against 87.30% for the current model, −0.14 [−0.34, +0.06]; CPU
  530 ms against 603; seed 19 is run `20261125-183241_cnn_base_92eaf006`. Not shown to differ, but the pipeline and
  the research runs disagree on the sign.
- 300 epochs against the same reference: +0.28 [+0.15, +0.42]. Longer training stays the only change with a gain.

## Result 6: overfitting check of the four pipeline variants

`personal/pages/proposed-vs-current-model/overfit.py` (6 seeds each, saved pipeline models scored without
augmentation). "Wrong labels" = the 102 rejected training labels of Result 4; about 11% means none memorised.

| Model | Train acc | Clean val acc | Gap | Wrong labels memorised | Val loss: lowest (epoch) | Final |
|---|---:|---:|---:|---:|---|---:|
| (2,2,1), 100 epochs (current) | 98.66% | 95.85% | 2.81 | 21% | 0.6095 (91) | 0.6101 |
| (2,2,1), 300 epochs | 99.56% | 96.11% | 3.45 | 80% | 0.6099 (196) | 0.6124 |
| (2,1,1), 100 epochs | 98.27% | 95.77% | 2.50 | 9% | 0.6271 (93) | 0.6272 |
| (2,1,1), 300 epochs (proposed) | 99.25% | 96.11% | 3.14 | 57% | 0.6185 (270) | 0.6187 |

Removing the convolution lowers the gap and the memorisation at equal epochs. The 300 epochs raise both: the
models memorise most of the wrongly labelled training digits. Validation is not hurt (clean accuracy rises, the
loss of the proposed model does not turn upward), but this is memorisation of label noise, and the hold-out has
not been scored for any 300-epoch model.

## Proposal (the decision is the user's)

`cnn_base` width 32, convs per stage (2,1,1), 300 epochs, everything else as now: probably +0.1 to +0.25 points
(the same sign in the project pipeline, the research runs and CV, but not significant on validation alone), 23% fewer
parameters, 33% fewer MACs, about 16% less CPU time. Strongest argument against: the gain is about a third of the noise
of one hold-out score, so it cannot be confirmed there; if accuracy alone decides, 300 epochs with the architecture
unchanged is the best-supported change. Draft: `decision/ADR-final-model-300-epochs-fewer-convs.md`
(status Proposed). Open: whether to score the hold-out again for a new final model.

The user questioned the 300 epochs (2026-11-25) and asked for the second round. Within a 100-epoch budget the
current model stays the best-supported choice: nothing in Result 5 beats it, and convs (2,1,1) at 100 epochs
saves 23% of the parameters and about 12% of the CPU time for a loss between 0 and about 0.15 points.

Not recommended: ensembles (the only thing that lowers f/k errors, at 26x the parameters), phase retrieval at
inference, training on validation or test images, any model pretrained on a public digit set (external data).
