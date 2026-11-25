# Experiment plan

Agreed on 2026-11-16. A living plan: update it as results come in. Settled choices that shape the
pipeline are recorded as ADRs in `decision/`.

The rubric ranks accuracy on the hidden test (50 pts) and efficiency as trainable parameters and inference
time (30 pts), and rewards ablations and critical analysis (20 pts). The list below covers all three:
references to beat, a reference CNN for ablations, a size sweep for the efficiency curve, and other
families, including pretrained ones, for comparison.

Every run goes through `p1.runner.run_experiment`: the same split (fingerprint `ce1ae4ceb3b1`), the same
junk flags, the same measurement, one row in `results/runs.jsonl`. Every Keras model follows the contract
in `src/p1/models/__init__.py`.

## Tier 1: core

Tested: ✅ = run and reported, with the notebook and section (neural models: 3 seeds under the fixed protocol;
classical baselines: one deterministic run); ⬜ = not yet run.
The 2026-11-16 Status entry has the tier-1 summary.

| Tested | # | Registry name | What | ~Trainable params | Question it answers |
|---|---|---|---|---|---|
| ✅ 02 §2 | R1 | `majority` | predict the largest class | 0 | floor |
| ✅ 02 §2 | R2 | `logreg_halfplane` | logistic regression on the 514 independent pixels | 5.7k | compactness reference |
| ✅ 02 §2 | R3 | `svm_pca100` | PCA-100 + RBF-SVM, re-run on this split | (1.9M stored values) | accuracy baseline to beat |
| ✅ 02 §8 | M1 | `mlp` | Flatten → Dense 64 → 9 | 66k | does convolution help? |
| ✅ 02 §8 | C1 | `cnn_base` | stages 16-16 / 32-32 / 64, Flatten head | 44k | reference model for all ablations |
| ✅ 02 §10 | C2 | `cnn_base` width 8 / 16 / 24 / 32 | width sweep | 11k–176k | accuracy vs size curve |
| ✅ 02 §9 | C3 | `cnn_base` head = GAP | global average pooling head | 36k | does position (= frequency) matter? |
| ✅ 02 §9 | C4 | `cnn_half` | `Cropping2D` to rows 0–16 first (point symmetry) | ~40k, ~½ MACs | data-specific efficiency gain |

## Tier 2: architecture families

| Tested | # | Registry name | What | ~Params | Question |
|---|---|---|---|---|---|
| ✅ 03 §1 | C5 | `cnn_sep` | same layout with `SeparableConv2D` | 10–15k | parameter savings (Chollet & Watson ch. 9) |
| ✅ 03 §3 | C6 | `resnet_small` | 3 residual stages with BatchNorm | 100–300k | accuracy upper bound for own models |
| ✅ 03 §5 | C7 | `mini_xception` | residual + separable, scaled down (ch. 9) | 50–100k | accuracy per parameter |
| ✅ 03 §2 | C8 | `cnn_dilated` | dilated convolutions instead of late pooling | ~44k | whole-image receptive field without downsampling |
| ✅ 03 §6 | P1 | `mobilenetv3s` | ImageNet backbone, upsampled to 96, 3 channels; frozen, then fine-tuned | 0.9M | pretrained, efficiency-oriented |
| ✅ 03 §7 | P2 | `efficientnetb0` | same, frozen and fine-tuned | 4.0M | pretrained, accuracy-oriented |
| ✅ 03 §7 | P3 | `resnet50` | fine-tuned only | 23.6M | "big model" reference |

## Tier 3: optional, not yet decided

| Tested | # | What | Open point |
|---|---|---|---|
| ✅ `research/NOTES.md` Result 5 | C9 | CoordConv (row, column and radius channels) | tested 2026-11-25 as a research run only: +0.09 [−0.00, +0.19] over 6 seeds, no gain shown; it would need one registered custom layer, copied into Cell 1 and Cell 2 |
| ✅ 05 §4 | D1 | distillation from the best big model into the best small CNN | in scope? |
| ✅ 05 §1, §4 | E1 | 3-seed ensemble | accuracy upper bound only; efficiency cost rules it out for submission |
| ✅ 05 §2–3 | A1 | source-domain augmentation: rebuild each training digit by phase retrieval (`p1.phase`), transform and redraw it, take its spectrum again (`p1.augment`, the `src_*` settings) | runs logged 2026-11-20 (Status); `ADR-source-domain-augmentation`; `05_sources_and_final_model.ipynb` §2–3; Cell 1 runs the retrieval with the final settings (8 starts, 800 + 100 iterations): 5.2 min on one GPU, about 7.4 h on a 64-thread CPU |

## Training-setting ablations on `cnn_base` (EDA §10.2)

Junk removal on/off and threshold 0.2 / 0.5 / 0.8; raw vs one global standardisation; centred transpose
augmentation for `a`, `d`, `g`, `h` only; dropout and weight decay; label smoothing.
Training augmentation (`p1.augment`): small centred rotations, mixup and gamma + noise tested on 2026-11-19 (Status);
rotation ±10° adopted (`ADR-small-centred-rotation-augmentation`). Open: rotation range (±5° / ±15°) and rotation on
the smaller frontier models. Source-domain augmentation (`src_*`, 2026-11-20 Status) transforms the handwritten digit
behind each spectrum instead of the spectrum; affine + elastic is the best setting so far.

## Protocol

Since 2026-11-17 (`ADR-fixed-budget-100-epochs`): every neural configuration trains for **100 epochs** with
cosine decay and keeps its final weights, with seeds 19, 20 and 21. The log keeps two earlier protocols, never
mixed with the current one: early stopping (`schedule = "plateau_es"`, 2026-11-16) and the 60-epoch cosine budget
(`ADR-fixed-budget-cosine-training`, 2026-11-16 to 2026-11-17).
Before that date: one seed per model first; the top 3–4 get 3 seeds. Small CNNs on GPU 0, pretrained models on GPU 1 in
parallel. Models are compared on validation accuracy (all and non-junk), trainable parameters, MACs and
CPU inference time; GPU differences of a few milliseconds count as ties. The hold-out test split is scored
once, for the final model only.

Pretrained backbones (`ADR-pretrained-fine-tuning`): frozen runs use the protocol unchanged; fine-tuned runs train the
head for 20 epochs, then every layer except BatchNorm for 80 more (`ExperimentConfig.fine_tune`), within the same
100 epochs. They are compared on total as well as trainable parameters.

## Status

- 2026-11-16, tier 1 first pass, with early stopping; **superseded by the next entry**, which re-ran it under
  the fixed protocol (`notebooks/02_modelling.ipynb` §4). The SVM baseline on
  this split is 78.4%. `cnn_base` reaches 84.0% ± 0.8 (3 seeds), and the GAP head 84.4% ± 0.4 with 20% fewer
  parameters, so GAP becomes the default head. Width 8 (13.5k parameters) is within about 1 point. Wider
  models stop early on rising validation loss and are not more accurate. The half-plane input halves MACs
  and CPU time for at most a small loss. The MLP reaches 75.7%. Early stopping on non-junk validation loss
  gives the same mean, so the default (all validation images) stays.
- 2026-11-16, fixed protocol (`notebooks/02_modelling.ipynb` §6–§13): 11 configurations × 3 seeds, 60-epoch
  cosine. Accuracy rises with width (w8 83.4%, w16 84.3%, w24 84.8%, w32 85.4%), so the earlier "wider is not
  better" came from early stopping. Factor effects over 12 paired differences: GAP head +0.1 points (no
  detectable change) for 16% fewer parameters; half-plane input −0.65 points for half the CPU time; width 8
  −1.1 points for a quarter of the parameters. The smallest model (half + GAP + w8, 9.2k parameters, 63 ms)
  scores 82.7%.
- 2026-11-17, tier 2 C5 `cnn_sep` (`notebooks/03_tier2.ipynb` §1): C1 layout with separable convolutions after a
  regular first one, 3 configurations × 3 seeds. Parameters ×0.33 (14,393) and MACs ×0.17, but accuracy drops in
  every layout (separable minus regular over 9 seed pairs: −1.38 points [−1.72, −1.04]). Width 16 scores the
  same as regular width 8 (83.39% vs 83.41%, same size), and width 32 (36k parameters) reaches only 83.80%. CPU
  time *rises* ×1.2–1.3 despite 6–7× fewer MACs: at these sizes CPU time follows memory traffic, not
  arithmetic. The GAP version (5,753 parameters, 83.0%) is the smallest model so far, but every separable model
  is dominated on CPU time.
- 2026-11-17, tier 2 C8 `cnn_dilated` (`notebooks/03_tier2.ipynb` §2): C1's first stage and pooling, then
  stages 2–3 at 16×16 with dilation rates 1-2-4 instead of pooling (receptive field 34 px), 2 heads × 3 seeds.
  Same parameters as its pooled twins, small gain: +0.36 points (Flatten, 84.66%) and +0.18 (GAP, 84.82%),
  pooled +0.27 [−0.02, +0.56]. Dilated GAP matches width 24 with 39% of its parameters and has the lowest
  validation loss so far; `k` recall +1.5 points. But CPU time is ×3.6 (1,033 ms), because TensorFlow wraps
  each dilated layer in SpaceToBatch / BatchToSpace, so it is off the CPU-time frontier.
- 2026-11-17, tier 2 C6 `resnet_small` (`notebooks/03_tier2.ipynb` §3): CIFAR-style ResNet (stem at 32×32, three
  stages of basic residual blocks, GAP head), ResNet-14 (175k parameters) and ResNet-20 (272k), 3 seeds each.
  Neither beats plain width 32 (85.36%): ResNet-14 84.55% (−0.81 [−2.03, +0.41], similar size, CPU ×1.2),
  ResNet-20 84.68% (−0.67 [−1.41, +0.06], CPU ×1.7); depth 20 vs 14 +0.13 [−1.31, +1.58]. Both reach 100%
  training accuracy with the highest validation loss, and match 36k-parameter models. Frontiers unchanged.
  Every own CNN from 35k to 270k parameters lands within about one point (84.3–85.4%).
- 2026-11-17, **protocol switched to 100 epochs** (`ADR-fixed-budget-100-epochs`); all 18 neural configurations of
  tiers 1–2 re-run with 3 seeds (52 new runs, 2 reused pilot runs). The entries above give the 60-epoch numbers.
  - 60 → 100 epochs changes nothing: tier 1 −0.00 points [−0.12, +0.12] over 33 pairs (rank correlation 0.99,
    `notebooks/02_modelling.ipynb` §13), tier 2 +0.03 [−0.09, +0.15] over 21 pairs (`03_tier2.ipynb` §4).
  - Tier 1 at 100 epochs: width 8 / 16 / 24 / 32 → 83.41 / 84.55 / 84.94 / 85.32%; GAP head +0.21 [−0.01, +0.43];
    half-plane input −0.75 [−1.01, −0.50] for CPU ×0.49; width 8 −1.09 [−1.32, −0.86]; MLP 75.56%.
  - C5 separable: unchanged conclusion, −1.35 [−1.66, −1.04] over 9 pairs; `cnn_sep` GAP (5,753 parameters, 83.26%)
    and `cnn_sep` (14,393, 83.55%) are on the parameter frontier, dominated on CPU time.
  - **C8 dilated: the 60-epoch gain vanishes**, −0.00 [−0.16, +0.16] over 6 pairs; still CPU ×3.6. A dead end.
  - C6 residual: unchanged, ResNet-14 84.59% and ResNet-20 84.68%, both below width 32.
  - Every own CNN from 35k to 270k parameters lands within 0.8 points (84.53–85.32%); width 32 stays the best.
- 2026-11-18, tier 2 C7 `mini_xception` (`notebooks/03_tier2.ipynb` §5), 100-epoch protocol only: Chollet & Watson's
  ch. 9 mini-Xception scaled to 32×32 (regular 3×3 stem, then 3 pre-activation blocks of two separable convolutions,
  3×3/2 max pooling and a strided 1×1 shortcut, GAP head), width 32 (49,353 parameters, the plan's 50k less 1.3%;
  same block widths as `cnn_sep` width 32) and width 16 (13,673), 3 seeds each.
  - Below the separable models it extends: width 32 83.44% vs `cnn_sep` width 32 83.76% (−0.31 [−0.79, +0.17]),
    width 16 82.70% vs `cnn_sep` 83.55% (−0.84 [−1.01, −0.68]); pooled −0.58 [−0.91, −0.24] over 6 pairs.
  - Below the regular models of its size: −1.10 [−2.52, +0.32] vs C1, −1.30 [−2.65, +0.06] vs `cnn_base` GAP, −0.71
    [−1.38, −0.04] for width 16 vs regular width 8; all 12 pairs negative.
  - Width 32 reaches 100% training accuracy with the highest validation loss so far (1.46), and is the slowest own CNN
    on CPU (1,053 ms, ×3.6 C1 at the same MACs; the 32-channel stage at 32×32 costs most). On neither frontier.
  - Combining separable and residual blocks does not change the tier-2 picture.
- 2026-11-18, tier 2 P1 `mobilenetv3s` (`notebooks/03_tier2.ipynb` §6): ImageNet MobileNetV3-Small, input resized to
  96, grey repeated to 3 channels; 944,313 parameters, 10.5 M MACs. Frozen and fine-tuned (`ADR-pretrained-fine-tuning`),
  3 seeds each.
  - Frozen: 62.92%, below the MLP on raw pixels (−12.64 [−13.44, −11.85]) and the SVM (78.4%); the head under-fits
    (training accuracy 67%). ImageNet features do not separate these spectra.
  - Fine-tuned: 81.33%, +18.41 [+17.39, +19.43] over frozen, but below every own CNN: −3.99 [−4.81, −3.17] vs width 32,
    −2.09 [−2.81, −1.37] vs width 8 (13.5k parameters). Over-fits (100% training accuracy, validation loss 0.63 → 1.54).
  - CPU 2,282 ms (×7.9 C1), GPU 145 ms (×6.6). Dominated on both frontiers.
  - P2 and P3 are larger and slower; they would need +4 points over P1 just to match width 32.
- 2026-11-18, tier 2 P2 `efficientnetb0` (frozen and fine-tuned) and P3 `resnet50` (fine-tuned) (`notebooks/03_tier2.ipynb`
  §7), same adaptation and recipe as P1, 3 seeds each.
  - Frozen EfficientNet-B0 66.28%: +3.36 over frozen P1, still below the MLP. Fine-tuning +18.31 [+18.11, +18.51], as for P1.
  - Fine-tuned accuracy rises with backbone size: P1 81.33% → P2 84.59% → P3 85.59%; P3 − P2 +0.99 [+0.11, +1.88].
  - **ResNet50 ties plain width 32** (+0.27 [−0.40, +0.94], 3 of 3 seeds positive; the highest mean so far), EfficientNet-B0
    stays below it (−0.73 [−1.15, −0.30]). Both over-fit as P1 did (validation loss lowest at epoch 25).
  - Cost: ResNet50 23.6 M parameters (×149 width 32), CPU 12.3 s for 4,500 images (×20.5); EfficientNet-B0 4.1 M, CPU 11.6 s
    (as slow as ResNet50 for 10× fewer MACs). No efficiency case; width 32 stays the best trade-off.
  - Open: a randomly initialised ResNet50 would show whether the ImageNet weights or the capacity give its accuracy.
- 2026-11-18, refinements on the best models (`notebooks/04_refinements.ipynb` §1–§5), 100-epoch protocol:
  - Label smoothing ε = 0.05 (§1), 3 seeds on six models: own CNNs gain a little, pooled +0.33 [+0.09, +0.56] over 12
    pairs (width 24 84.94 → 85.27%, width 32 85.32 → 85.63%, width 40 85.31 → 85.58%, `cnn_center` 85.28 → 85.68%); the
    fine-tuned backbones do not, +0.03 [−0.34, +0.40] over 6 pairs. Kept for the own CNNs.
  - Width 40 (§2): no gain over width 32, −0.01 [−0.90, +0.89] (ε = 0) and −0.05 [−1.20, +1.10] (ε = 0.05), for ×1.52
    parameters and ×1.26 CPU time. Width 32 is the top of the curve.
  - `cnn_center` (a 16 × 16 centre-patch branch) and `cnn_rings` (the 23 ring means appended) (§3): no gain over width 32
    (−0.04 to +0.05, every interval spanning about ±0.7) and no fewer `f`↔`k` errors. Dropped.
  - ResNet50 fine-tuned at 224 px (§4), seed 19: 86.27% with and without smoothing, +0.58 over 96 px, at ×5.4 MACs, ×5.7
    CPU time and 77 min of training.
  - SupCon (§5), 80 contrastive + 20 linear epochs, seed 19: −0.31 against cross-entropy with either ε; the encoder
    memorises the training set too. Dropped.
- 2026-11-19, training augmentation (`p1.augment`, `ADR-small-centred-rotation-augmentation`,
  `notebooks/04_refinements.ipynb` §6), `cnn_base` width 32 with label smoothing 0.05 unless stated, 100-epoch protocol.
  Transforms run in the tf.data pipeline, not the model, so parameters and inference time are unchanged. Each keeps
  the DC term at (16, 16), [0, 1] min-max scaling and point symmetry (`scripts/augmentation_check.py`,
  `data_preview/augmentation_grid.png`); rotation uses cubic interpolation (bilinear kept only ×0.54 of the fine detail
  near the centre at 10°, cubic ×0.72).
  - Seed-19 pilot (baseline 85.29%): gamma 0.15 + noise 0.02 85.64%, mixup α 0.2 85.91%, rotate ±10° 86.44%, rotate +
    mixup 86.62%, all four together 86.42%. Gamma + noise only matches the baseline 3-seed mean (85.63%): dropped.
  - 3 seeds, paired with the baseline: **rotate ±10° 86.51%, +0.88 [+0.02, +1.75]**, 3 of 3 seeds up (non-junk 95.05%);
    mixup 85.96%, +0.33 [−0.48, +1.15]; rotate + mixup 86.38%, +0.75 [−0.51, +2.01]. As a 2×2 over 6 pairs each:
    rotation +0.65 [+0.23, +1.06], mixup +0.10 [−0.33, +0.53]; mixup adds nothing on top of rotation.
  - Every model still scores ~100% on the clean training images; the gain is on validation. Clean training minus
    non-junk validation accuracy: 5.81 → 4.95 points with rotation. Largest recall gains on `f` and `k`.
  - ResNet50 fine-tuned with ±10° (no label smoothing, as its baselines): 96 px 85.81%, +0.23 [−0.44, +0.90] over 3
    seeds, but validation loss falls on every seed (0.48–0.51 → 0.43); 224 px 86.43% over 3 seeds, +0.27 on seed 19,
    the only seed with a 224 px baseline. ImageNet features leave less over-fitting for augmentation to fix.
  - `cnn_base` width 32 + rotation (157,609 parameters, ~4 min training) ties 224 px ResNet50 + rotation (23.5 M,
    ~90 min): the new final-model candidate.
- 2026-11-20, **what the images are, and source-domain augmentation** (`p1.phase`, `p1.augment` `src_*`; not yet in a
  notebook or an ADR). `cnn_base` width 32, label smoothing 0.05, 100-epoch protocol.
  - Phase retrieval (hybrid input-output with a 22 × 22 support box and non-negativity, 8 random starts; Fienup, 1982)
    rebuilds the source image of every training spectrum, up to a shift and a 180° turn. Pushed through the forward
    model `minmax(log1p(|fftshift(fft2(s))|))` again, it reproduces the given spectrum with a median RMS error of
    0.0026 (99th percentile 0.0102; two images of one class differ by 0.13); 99.94% of 21,000 are within 0.02.
    The one free parameter, the log range removed by the min-max step, is searched per image. 5 min on one RTX A6000,
    cached; no label is used. `scripts/show_sources.py`, `data_preview/sources_by_class.png`.
  - **The sources are handwritten digits**: `a` = 0, `b` = 2, `c` = 3, `d` = 4, `e` = 5, `f` = 6, `g` = 7, `h` = 8,
    `k` = 9, and the junk bars are the digit 1.
  - **`f`/`k` is 6 against 9.** A 180° turn leaves a Fourier magnitude unchanged, so a 6 and a 9 differ only in
    handwriting style. This is the hardest pair for an information reason, which explains why the f/k specialist and
    the hard-example weighting gained so little.
  - **The junk detector misses some 1s.** 105 training images that pass it (0.56%) have a source that is a single
    stroke (thin-axis standard deviation < 1.3 px), with labels spread over all nine classes; 23 such images sit in
    the 4,031 "non-junk" validation images, and every model gets about 22 of them wrong. Junk share with them: 11.0%
    (training) and 10.9% (validation), so the ceiling on this validation split is about 90.3%, not 90.7%.
  - Augmentation: each epoch, every training digit is turned ±12°, slanted ±0.2, resized ±8%, stretched ±8% and bent by
    a smooth random field (RMS 0 to 1 px, Simard et al., 2003), redrawn at 3× resolution, and transformed to a spectrum
    by the forward model. The result is the exact spectrum of a new digit, not an interpolated spectrum: mean
    brightness by radius stays within 1.5% of real spectra, against ×0.92 and ×0.90 in the two outer bands for the
    spectrum-domain rotation (`scripts/source_augmentation_check.py`, `data_preview/source_augmentation_grid.png`).
    It runs on the GPU once per epoch (0.3 s); the model, its parameters and its inference time are unchanged.
  - Seed-19 pilots (baseline 85.29%, spectrum rotation ±10° 86.44%): source rotation ±10° 86.76%, affine 87.13%,
    **affine + elastic 1 px 87.47%**, the same plus a stroke-thickness change 87.24%, elastic 2 px 86.96%, all ranges
    ×1.5 with elastic 2 px 86.91%.
  - 3 seeds, affine + elastic 1 px: **87.30% (87.47 / 87.36 / 87.07; non-junk 95.87%)**, +1.67 [+0.56, +2.77] over no
    augmentation and +0.79 [−0.10, +1.67] over spectrum rotation (3 of 3 seeds up; non-junk +0.81 [+0.21, +1.41]).
    Validation loss 0.693 → 0.607. Every single model is at or above the three-seed rotation ensemble (87.02%).
  - Errors of the seed-19 models on the 4,031 "non-junk" validation images: 251 without augmentation (22 hidden 1s,
    71 six/nine, 158 other), 199 with spectrum rotation (21, 58, 120), 164 with source augmentation (22, 54, 88).
    The gain is in the errors a model can fix.
  - Three-seed average of the source-augmented models: 87.56% (3,940 / 4,500; non-junk 96.08%), against 87.02% for the
    rotation ensemble and 87.16% with the f/k specialist.
  - Width and epochs with the same augmentation, seed 19 only: width 48 87.40% (340k parameters) and 200 epochs 87.62%
    add nothing clear over width 32 at 100 epochs (87.47%). **Width 16 reaches 86.62% (44,249 parameters, CPU 288 ms)**,
    level with width 32 + spectrum rotation (86.51%, 157,609 parameters, 593 ms); width 8 reaches 85.20% (13,489
    parameters, 149 ms), +1.8 over its un-augmented mean (83.41%). To confirm on 3 seeds.
  - Checks that the finding is right and not specific to one split (2026-11-20):
    - Controls (`scripts/check_phase_retrieval_controls.py`, `results/phase-retrieval-controls.json`, 1,024 images): the
      retrieval fits real spectra to a median round-trip error of 0.0026, but not look-alikes that are no spectrum of a
      small image: the mean of two spectra 0.0169, values shuffled inside each ring 0.0523. The 0.02 tolerance alone
      does not separate the blends (84% pass); the distributions do (real 90th percentile 0.0054, blend 10th 0.0135).
      Moving the log range by ±0.2 raises the error to 0.011 / 0.007; a recovered digit uses a median of 151 pixels
      for 514 independent spectrum values.
    - 3-fold cross-validation on the 25,500 development images (`scripts/evaluate_source_augmentation_cv.py`,
      `results/source-augmentation-cv.jsonl`; junk detector and CNN refitted per fold, 8,500 validation images each,
      seed 19): none 85.02%, spectrum rotation 86.26%, source 87.02% pooled. Source − rotation +0.76 [+0.04, +1.47]
      (non-junk +0.95 [+0.41, +1.48]), every fold up; source − none +2.00 [+1.56, +2.44].
    - Shifted validation digits (`scripts/evaluate_shift_robustness.py`, `results/shift-robustness-validation.json`;
      4,029 non-junk digits rebuilt, changed, transformed again; 3 seeds per regime): with every range of the training
      transform ×1.5 the source models keep 90.4%, rotation 84.5%, none 81.9% (×2: 83.5 / 75.2 / 71.3). Source stays
      ahead for thicker or thinner strokes and brighter or fainter ink; with heavy pixel noise on the digit (σ 0.05)
      rotation is ahead (94.2% against 93.5%).
  - Cost of the retrieval for Cell 1: 4 starts and 400 iterations give the same quality (99.85% within 0.02) in
    1.3 min on the GPU; the same settings on the CPU take about 85 min for the 18,785 training images. Cell 1 keeps
    the final model's settings (8 starts, 800 + 100 iterations) so it retrains the frozen model: 5.2 min on one GPU,
    about 7.4 h on a 64-thread CPU, for all 21,000 training images.
- 2026-11-25, **overnight search for a better model** (`research/NOTES.md`; page
  `personal/pages/overnight-model-search`; about 300 runs; validation and 3-fold CV only, the hold-out was not read;
  not yet in a notebook; `decision/ADR-final-model-300-epochs-fewer-convs.md` is a draft with status Proposed).
  - No approach breaks the ceiling. No gain shown (3 seeds cannot see effects below about 0.45 points) for: the same CNN on the
    recovered digits (87.04%), teachers from the digit domain and the spectrum domain, SAM, an auxiliary
    reconstruction head, stronger augmentation, dropout 0.5, label smoothing 0.1, weight decay 5e-4, width 48, and more
    data at equal training steps. GAP head at 300 epochs: −0.39 [−0.62, −0.17] (6 seeds). f/k (6/9) errors stay at 52
    to 60 of 901 for single models and at 47 for the largest ensemble.
  - **300 epochs instead of 100**: project pipeline, 6 seeds, 87.50% against 87.30% (+0.20 [−0.05, +0.44]); 3-fold CV
    +0.30 [+0.14, +0.46]; 600 and 1,000 epochs show no further gain.
  - **Convolutions per stage (2, 1, 1) instead of (2, 2, 1)** at 300 epochs: 120,617 trainable parameters (−23%),
    19.2 M MACs, CPU 504 ms against 603; 87.45% over 6 seeds (+0.14 [+0.02, +0.27] against the current recipe); CV
    −0.04 [−0.22, +0.15] against the full model at 300 epochs. Width 24 (2, 1, 1): 71,457 parameters, 87.39% (3 seeds),
    CPU 359 ms, 0.20 below the full width-32 model in CV.
  - Out-of-fold predictions reject the labels of 102 cleaned training digits (0.54%), almost all 1s the junk detector
    missed; training without them: +0.15 on validation (6 seeds), +0.09 in CV, neither interval excludes zero.
  - Independent check by Claude Opus 5.5 (`research/verification.md`): no leakage, numbers reproduced, only the
    300-epoch gain confirmed without a caveat.
- 2026-11-25, **second round: new approaches at a fixed 100 epochs** (`research/NOTES.md` Result 5; 96 runs;
  validation only; asked for because gains through longer training were not wanted).
  - Each change alone on the current model, 6 seeds, against the unchanged model in the same batch (87.23%):
    CoordConv +0.09, autocorrelation channel +0.09, weight averaging (SWA) +0.01 and +0.02, supervised contrastive
    loss added to cross-entropy +0.07, SiLU +0.09, GELU +0.04, squeeze-and-excitation +0.02; no interval excludes
    zero. Contrastive training alone, then a linear classifier: −0.30 [−0.46, −0.14]. All six changes together:
    −0.03 [−0.22, +0.17]. **No gain shown for any new approach**; the design detects about 0.25 points.
  - Convolutions per stage (2, 1, 1) at 100 epochs in the project pipeline, 6 seeds: 87.16% against 87.30%
    (−0.14 [−0.34, +0.06]), CPU 530 ms against 603; in the research runs +0.01 [−0.10, +0.11].
  - 300 epochs against the same reference: +0.28 [+0.15, +0.42]. The first round's 100-epoch reference was a low
    draw, so its 100-epoch differences are about 0.1 points too high.
  - Independent check by Claude Opus 5.5 (`research/verification_round2.md`): no bug in the new code, numbers
    reproduced, "no gain shown" confirmed.
- Next: a notebook section and an ADR for source-domain augmentation, then Cell 1; rotation range and the remaining
  training-setting ablations.
