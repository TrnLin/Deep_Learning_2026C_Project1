# Project 1 journey: notes for the report

These notes cover the experiments through 2026-11-29. Sections follow the report requirements in
`docs/instructions/project1_instructions.md` §4. Accuracy figures use the original validation split
(`ce1ae4ceb3b1`, 21,000 training / 4,500 validation / 4,500 hold-out) unless otherwise labelled.
Two final-model candidates have a hold-out score: the width-32 CNN, **3,918 / 4,500 (87.07%)**
([result](../results/final-model-holdout-result.json)), and NeuroHIO B2, the final model since 2026-12-01,
**3,946 / 4,500 (87.69%)** ([result](../results/b2-holdout-result.json)). The test part was later read twice more for experiments
that were not submitted (`decision/ADR-later-holdout-reads.md`), four reads in all. Sections 0 to 10 were written while the
CNN was the final model; §6a records the change.
Day-by-day detail is in the Status list of `docs/experiment_plan.md`; decisions are in `decision/ADR-*.md`.

## 0. The story in one paragraph

We started from a plain CNN on 32×32 images that looked like diffraction patterns. Exploratory analysis showed they
are centred, log-scaled Fourier magnitudes with ~10% junk images carrying random labels. A broad architecture search
(own CNNs, separable, dilated, residual, mini-Xception, three ImageNet backbones) put every model between 84.5% and
86.4%: the data, not the architecture, was the limit. Small rotations about the DC term gave the first clear gain
(86.51%). Ensembles and f/k specialists added a few tenths. Then phase retrieval revealed that every image is the
spectrum of a **handwritten digit**, which explained the hardest class pair (f/k = 6/9, identical under a 180° turn)
and a few junk images the detector missed. Transforming the digits themselves and recomputing their spectra
(source-domain augmentation) lifted a single small CNN to **87.30% (3 seeds)**, above every ensemble built before,
with no change to the model. That model, `cnn_base` width 32 (157,609 trainable parameters, ~0.6 s on a CPU for
4,500 images), is the submission candidate.

## 1. Objective and approach

- Task: 9-class classification of 32×32 single-channel images in [0, 1], labels a b c d e f g h k. Keras 3 on the
  TensorFlow backend. The model is scored on a private `instructor_dataset.npz` of the same format.
- Rubric (`docs/assessment_rubric.md`): accuracy 50 pts and efficiency 30 pts (trainable parameters and inference
  time) are both **ranked against the class**; reasoning and communication 20 pts. Hence the constant
  accuracy-against-cost framing.
- Approach: universal workflow of Chollet & Watson (2025, ch. 6): understand the data, set a common-sense baseline,
  one fixed protocol for every model, ablations, then refine the best model.

## 2. Dataset inspection (notebook `01_eda.ipynb`)

| Finding | Evidence |
|---|---|
| 30,000 images, float32 in [0, 1], each min-max scaled on its own (min exactly 0, max exactly 1) | §1.2 |
| Mild class imbalance: `e` 3,066 to `g` 3,492 (ratio 1.14); majority baseline 11.6% | §1.3 |
| Each image is a centred, log-scaled DFT magnitude: brightest pixel at (16, 16) in every image, exact point symmetry `x[i,j] = x[-i%32, -j%32]`, a log-type compression | §2.1–2.4 |
| Pixel position means frequency; shifting the source changes nothing; Keras `RandomFlip`/`RandomRotation` pivot on (15.5, 15.5) and move the DC term | §2.5 |
| Orientation and spiral direction are class cues; mirrors, transposes and 90° turns break them | §5.2–5.6 |
| **~10.4% junk**: a single bright bar, labels random (label spread p = 0.15; junk-only models at chance) | §6 |
| No other label noise worth handling (< 0.5%); no exact, near or mirrored duplicates | §7.4, §8 |
| Hardest pairs: f–k by far, then c–e, b–e, b–c, d–g | §7.1–7.2, §9.5 |
| Classical baselines: PCA-100 + RBF-SVM 79.2% (EDA split), 78.38% on our split; half-plane logistic 71.2% with 5.7k values | §9, R2–R3 |
| Ceiling from junk alone: 1 − 0.104 × 8/9 ≈ 90.7% | §6.7 |

Figures worth reusing: class gallery (§3.1), point symmetry (§2.2), transform effects (§5.4), junk gallery and
random-label tests (§6.1, §6.4), confusion pairs (§7.2), baseline ladder (§9.2), `data_preview/overview.png`.

## 3. Validation and preprocessing

- **Split** (`ADR-split-70-15-15-holdout`, `ADR-stratified-split-and-seeds`): stratified 70/15/15, seed 19,
  fingerprint `ce1ae4ceb3b1`. The frozen CNN was scored once on the reserved hold-out (four reads in all, see the top of this file).
- **Junk cleaning** (`ADR-junk-training-cleaning`): PCA-50 → k-means 30 → clusters with label evenness ≥ 0.97 →
  logistic junk score; training images with score > 0.5 are dropped (2,215 of 21,000). Fitted on the training split
  only; validation and test images are never removed, `predict_fn` answers for every image.
- **Inputs** (`ADR-input-preprocessing`): the given [0, 1] values; no per-image standardisation (brightness and
  contrast carry class information: intensity statistics alone reach 41.9%).
- **Reporting** (`ADR-validation-reporting`): accuracy on all validation images and on non-junk ones; three seeds
  (19, 20, 21) for every compared configuration; paired differences with 95% t-intervals.
- **Leakage controls**: every fitted step (junk detector, phase-retrieval cache) is built from the training split;
  reconstruction uses no labels; 3-fold cross-validation refits the junk detector per fold.

## 4. Protocol and training methodology

- **Fixed budget** (`ADR-fixed-budget-100-epochs`, which superseded early stopping and then a 60-epoch budget): 100
  epochs, cosine decay from 1e-3 to 0, final weights kept, batch 128, AdamW with weight decay 1e-4 (not on biases or
  normalisation parameters). Validation only feeds the curves. 60 → 100 epochs changed nothing (−0.00 points over 33
  pairs), so the comparisons are stable.
- Activations ReLU, softmax output, (sparse) categorical cross-entropy; label smoothing 0.05 kept for own CNNs
  (+0.33 [+0.09, +0.56] over 12 pairs, nothing for backbones); dropout 0.3 before the head; BatchNorm after each
  convolution.
- Determinism: TensorFlow op determinism on; the same seed in two processes on two GPUs gave bit-identical weights.
- Measurement (`src/p1/measure.py`): trainable parameters, analytic MACs, `predict_fn` time for 4,500 images on one
  RTX A6000 and on the CPU (AMD Threadripper 3970X, separate process, no GPU), median of repeated calls after warm-up.
- The common training runner writes to `results/runs.jsonl`. The [experiment dashboard](../personal/pages/experiments/experiments.html) also indexes standalone training runs, ensembles and inference measurements from their individual result files.

## 5. Experiments and results, in order

### 5.1 Tier 1: baselines and the reference CNN (`02_modelling.ipynb`)

| Model | Val all | Trainable params |
|---|---|---|
| majority | 11.64% | 0 |
| half-plane logistic regression | 71.22% | 5.7k values |
| MLP (Flatten → Dense 64) | 75.6% | 66k |
| PCA-100 + RBF-SVM | 78.38% | 1.9M stored values |
| `cnn_base` width 8 / 16 / 24 / 32 | 83.41 / 84.55 / 84.94 / 85.32% | 13.5k / 44k / 92k / 158k |

Ablations: GAP head +0.21 [−0.01, +0.43] (−16% parameters); half-plane input −0.75 [−1.01, −0.50] for ×0.49 CPU time;
width 8 −1.09 points for a quarter of the parameters.

### 5.2 Tier 2: architecture families (`03_tier2.ipynb`)

- Separable (C5): −1.35 [−1.66, −1.04]; ×0.33 parameters but CPU time *rises* ×1.2–1.3 (memory-bound at this size).
- Dilated (C8): no gain at 100 epochs; CPU ×3.6 (SpaceToBatch wrapping). Residual ResNet-14/20 (C6): 84.6–84.7%,
  below width 32. Mini-Xception (C7): below the plain models of its size.
- Pretrained (P1–P3, ImageNet, input resized, grey → 3 channels; `ADR-pretrained-fine-tuning`): frozen backbones
  63–66% (below the MLP: ImageNet features do not fit spectra); fine-tuned MobileNetV3-S 81.3%, EfficientNet-B0 84.6%,
  ResNet50 85.6% (ties width 32 with ×149 parameters and ×20 CPU time).
- Conclusion: every own CNN from 35k to 270k parameters lands within 0.8 points. Architecture is not the bottleneck.

### 5.3 Refinements (`04_refinements.ipynb`)

- Label smoothing 0.05: kept for own CNNs (above). Width 40: no gain (−0.01). `cnn_center`, `cnn_rings`: no gain.
- ResNet50 at 224 px: 86.27% (seed 19), ×5.4 MACs, 77 min training. SupCon: −0.31, dropped.
- Augmentation (`ADR-small-centred-rotation-augmentation`): rotation ±10° about the DC term (cubic, periodic):
  **86.51%, +0.88 [+0.02, +1.75]**; mixup +0.33 (nothing on top of rotation); gamma + noise no gain.

### 5.4 Ensembles and specialists (`05_sources_and_final_model.ipynb` §1)

| System | Correct of 4,500 | Val all |
|---|---|---|
| width 32 + rotation, seed 21 alone | 3,901 | 86.69% |
| three-seed probability average (`hybrid_cnn`) | 3,916 | 87.02% |
| + f/k specialist (seed 21; other seeds 3,913 and 3,916) | 3,922 | 87.16% |
| ±5° test-time views on the ensemble | 3,918 | 87.07% |
| forest judge / ResNet50 judge / frozen feature fusion | 3,889–3,898 | below the ensemble |
| hard-example weighting for the specialist | 3,911–3,919 | no gain |

Lesson: at most a few tenths, seed-dependent, for ×3 cost. The f/k pair resisted every targeted fix (§6 explains why).

### 5.5 The key finding: the images are spectra of handwritten digits (2026-11-20, notebook 05 §2)

- Phase retrieval: Fienup's hybrid input-output algorithm (1982) with a 22×22 support box and non-negativity, 8
  random starts, 800 HIO + 100 error-reduction iterations, the log range (removed by min-max) searched per image.
  No labels. `src/p1/phase.py`, 5 min on one GPU for 21,000 images.
- Round trip `minmax(log1p(|fftshift(fft2(s))|))`: median RMS error **0.0026** (99th percentile 0.0102), against
  0.13 between two images of one class; 99.94% within 0.02. Validation the same. (`scripts/show_sources.py`,
  `data_preview/sources_by_class.png`)
- Classes: **a = 0, b = 2, c = 3, d = 4, e = 5, f = 6, g = 7, h = 8, k = 9; junk = 1.**
- Controls (`scripts/check_phase_retrieval_controls.py`, `results/phase-retrieval-controls.json`): the same
  retrieval on look-alikes that are no spectrum of a small image fails: mean of two spectra median 0.0169, values
  shuffled within rings 0.0523. The error has a sharp minimum in the log range; a recovered digit uses ~151 ink
  pixels to explain 514 independent values.
- Consequences: f/k = 6/9, the same spectrum under a 180° turn, separable only by handwriting style; 105 training
  and 23 validation images pass the junk detector but are single strokes (1s) with random labels, so the real
  validation ceiling is ≈ 90.3%, not 90.7%.

### 5.6 Source-domain augmentation (notebook 05 §3, `ADR-source-domain-augmentation`)

- Each epoch every training digit is turned ±12°, sheared ±0.2, resized ±8%, stretched ±8% in aspect and bent by a
  smooth random field (σ 4 px, up to 1 px RMS; Simard et al., 2003), redrawn at 3× resolution, and pushed through the
  forward model. Exact spectra of new digits, not interpolated spectra: brightness by radius within 1.5% of real
  images, against ×0.90 in the outer band for spectrum rotation (`scripts/source_augmentation_check.py`,
  `data_preview/source_augmentation_grid.png`). GPU, 0.3 s per epoch; the model is unchanged.
- Seed-19 pilots: source rotation only 86.76%, affine 87.13%, **affine + elastic 1 px 87.47%**, + stroke 87.24%,
  elastic 2 px 86.96%, all ranges ×1.5 86.91%.

| `cnn_base` width 32, LS 0.05, 100 epochs | Seeds 19 / 20 / 21 | Mean all | Mean non-junk |
|---|---|---|---|
| no augmentation | 85.29 / 85.91 / 85.69 | 85.63% | 94.19% |
| spectrum rotation ±10° | 86.44 / 86.40 / 86.69 | 86.51% | 95.05% |
| **source affine + elastic** | **87.47 / 87.36 / 87.07** | **87.30%** | **95.87%** |

- Paired: source − none +1.67 [+0.56, +2.77]; source − rotation +0.79 [−0.10, +1.67], non-junk +0.81 [+0.21, +1.41].
- **3-fold cross-validation** on the 25,500 development images, junk detector and CNN refitted per fold, 8,500
  validation images per fold (`scripts/evaluate_source_augmentation_cv.py`, `results/source-augmentation-cv.jsonl`):
  pooled none 85.02%, rotation 86.26%, source 87.02%; source − rotation **+0.76 [+0.04, +1.47], every fold up**;
  source − none +2.00 [+1.56, +2.44].
- Errors of seed 19 on the 4,031 non-junk validation images: 251 → 199 → 164 (none → rotation → source); the
  "fixable" part (not hidden 1s, not 6/9) 158 → 120 → 88.
- Size: width 16 three seeds 86.70% (−0.60 [−1.18, −0.02] vs width 32, every seed lower) at 44,249 parameters and
  ~290 ms CPU; width 8 85.20% (seed 19); width 48 87.40% (seed 19, ×2.2 parameters). 200 epochs: one seed only, not
  adopted.

### 5.7 Hybrids on the new base (all validation, notebook 05 §4)

| System | Correct | Val all |
|---|---|---|
| **three source-augmented CNNs averaged (best hybrid)** | 3,940 | **87.56%** |
| + f/k expert trained with source aug (mean of 3, fixed in advance) | 3,938 | 87.51% |
| + rotation-trained f/k experts | 3,938 | 87.51% |
| ±5° test-time views | 3,930 | 87.33% |
| one CNN distilled from the ensemble (width 32 / 16, seed 19) | 3,924 / 3,905 | 87.20% / 86.78% |

The specialist no longer helps (the remaining 6/9 cases are an information limit), interpolated views hurt models
trained on exact spectra, and distillation stayed within seed noise. The ensemble's +0.26 over one model costs ×3
parameters and about ×2 CPU time.

### 5.8 Follow-up experiments on the frozen submission

The submission is the five-convolution width-32 **spectrum CNN**. It uses reconstructed digits for training augmentation and classifies the supplied spectrum directly at inference. The **source CNNs** also reconstruct digits at inference. That step accounts for nearly all their end-to-end time. [GPU and CPU benchmark](../results/source-inference-benchmark.html)

| Predictor | Stored parameters | Seed 19 validation | Three-seed validation mean | Warm GPU time for 4,500 spectra |
|---|---:|---:|---:|---:|
| Submitted spectrum CNN | 158,249 | 87.47% | 87.30% | 49.4 ms |
| Width-16 source CNN, three views, folded | 44,089 | 87.67% | 88.07% | 205.8 s |
| Width-32 source CNN, three views, folded | 157,289 | 88.33% | 88.36% | 206.0 s |

The table uses the original validation split. The spectrum mean comes from the training log for seeds 19–21. Re-scoring those checkpoints on the GPU gave 87.27%. Timings cover raw spectra to labels on an RTX A6000 in separate benchmark sessions. The source rows use full three-view inference. [Accuracy and model size](../results/accuracy-and-model-size.html) · [Spectrum timing](../results/textbook-ch8-validation.html) · [Source timing](../results/source-inference-benchmark.html)

- **Faster reconstruction.** Computing the third view only for unresolved images took 147.36 s for width 32 and reproduced all 4,500 original validation labels in one warm run. Shortening the reconstruction took 51.00 s and changed 26 labels, leaving three fewer correct. [Packed third view](../results/packed-third-view.html) · [Short reconstruction](../results/short-hio-inference.html)
- **Selective reconstruction.** The cascade scores every spectrum directly and reconstructs only uncertain cases. It reached 88.18% in about 11.7 s on the original split, with 314,578 stored parameters across both models. The same routing rule scored 87.53% on the alternate split. The cap applies to each call, so how the caller batches a larger input affects routing. [Latency and accuracy](../results/accuracy-with-latency-budget.html) · [Routing check](../results/cascade-check.json)
- **Other direct classifiers.** The two Chapter 8 adaptations averaged 84.93% (dogs/cats) and 82.30% (MNIST). Training with extra filters that merge into the deployed CNN gave 87.27%. Recomputing the existing CNN’s BatchNorm statistics gave mixed results across seeds. [Chapter 8 comparison](../results/textbook-ch8-validation.html) · [Extra-filter experiment](../results/acb-reparam-validation.html) · [BatchNorm calibration](../results/bn-recalibration-validation.html)
- **Strength of the evidence.** The alternate split repartitions the same 25,500 development images. The audit found disjoint split indices and zero byte-identical spectra across splits. Repeated model selection on the original validation images and earlier exploration of the full dataset limit how confidently these gains transfer to new data. [Alternate split](../results/alternate-split-validation.html) · [Generalization audit](../results/source-generalization-audit.html)

## 6. Final model (notebook 05 §6)

`cnn_base` width 32: Conv-BN-ReLU stages 32-32 / 64-64 / 128 with max pooling, Flatten head, dropout 0.3, Dense 9
softmax. 157,609 trainable parameters, 29 M MACs, ~0.6 s CPU and ~45 ms GPU for 4,500 images. Training: junk-cleaned
training split, source-domain affine + elastic augmentation, label smoothing 0.05, 100-epoch cosine, seed 19 (the
project's fixed seed, not picked on validation): **87.47% validation (95.93% non-junk)**; configuration mean 87.30%.
Run `20261120-172448_cnn_base_7abc102c`.

Why not the alternatives: the ensemble +0.26 for ×3 cost; width 16 −0.60 for ×0.28 parameters (accuracy weighs 50
points vs 30); pretrained backbones are no more accurate at 100× the size.

## 6a. Change of final model: NeuroHIO B2 (2026-12-01)

After the CNN was frozen, research built a model that rebuilds the digit inside the network. The lecturer agreed
that it may be submitted, and `decision/ADR-final-model-neurohio-b2.md` makes it the final model.

- **Model.** Guesser (CNN, 51,582 weights: spectrum → first drawing and log range) → Fixer (HIO + error reduction
  as a layer with no weights, 1,290 iterations) → Reader (CNN, 107,727 weights: refined drawing + spectrum + fit
  error → nine classes). 159,309 trainable parameters, 1.1% more than the CNN's 157,609.
- **Training.** Guesser 100 epochs; Reader 100 epochs on targets that mix the smoothed label (0.55) with two teacher
  networks (0.45); then a 12-epoch Reader fine-tune on real Fixer output. AdamW, warm-up + cosine, weight averaging.
- **Validation.** 88.01% over seeds 19–21 against 87.30% for the CNN: +0.72 points [+0.21, +1.23]. Seed 19, the
  submitted file: 3,963 / 4,500 (88.07%) on GPU at batch 1,024, 3,959 on CPU.
- **Hold-out, scored once** (`decision/ADR-b2-holdout-protocol.md`): 3,946 / 4,500 = 87.69% [86.70%, 88.62%] on GPU;
  3,965 (88.11%) on CPU. Against the CNN on the same images: +0.62 points [+0.05, +1.19].
- **Cost and weak spots.** 0.83 s for 4,500 images on GPU and about 20 s on CPU (CNN: 0.05 s and 0.6 s). Labels
  change with device and batch size, so batch 1,024 is fixed. Under strong pixel noise (σ 0.05) B2 gets 85.3% against
  93.3% for the CNN. The file needs one custom layer, defined inline in Cells 1 and 2 of the reduced notebook.
- **Reduced notebook.** Cell 1 now trains B2 from `student_dataset.npz` alone: junk detector, phase retrieval, two
  teachers, Guesser, Reader, fine-tune. It takes 27 min on one RTX A6000 (retrieval 5.4 min, teachers 11.4 min) and
  needs a GPU in practice. The run from a fresh kernel scored 3,959 / 4,500 on validation (87.98%), against 3,963
  for the submitted file; two later retrains scored 3,948 and 3,947. Cell 2 → Cell 3 gives 3,963 on GPU and 3,959 on CPU
  (`results/b2-reduced-notebook-check.json`).
- **Training recipe.** B2 is an exception to the one-recipe rule of ADR-fixed-budget-100-epochs: 212 epochs for the
  submitted weights, two teachers at 160 epochs, warm-up, weight averaging, no op determinism
  (`decision/ADR-b2-training-recipe.md`). Controls show these extras do not lift a spectrum CNN; no run removes them
  from B2 itself.
- **Run logs.** B2 and its controls were trained by research scripts, not the common runner, so they are not among
  the 283 rows of `results/runs.jsonl`. Their logs are `results/research_100ep_fair.jsonl` (33 runs),
  `results/research_learnable_phys.jsonl` (6) and `results/b2-measured-reader-validation.json` (3 fine-tunes).
  `scripts/research/audit_b2_run_logs.py` re-scored the saved validation predictions of all 42 on split
  `ce1ae4ceb3b1`: every count matches its log (`results/b2-run-log-audit.json`).
- **Evidence.** `exports/second_proposal_model/README.md` (export and its verification),
  `results/b2-finetune-options.json`, `results/research_100ep_fair_summary.json`, and the pages
  `personal/pages/neurohio-b2-explained/` and `personal/pages/b2-finetune-decision/`.

## 7. Robustness: what if the private set differs? (notebook 05 §5)

- The submitted model’s `predict_fn` classifies the given spectrum directly. A wrong theory could only make the
  augmentation useless, and the gain is measured on real, untouched images.
- Junk share: accuracy = (1 − j) × non-junk + j × junk; the regimes never cross for any j.
- Handwriting shift (validation digits rebuilt, distorted, re-imaged; 3 seeds each): with every training range ×1.5
  source keeps 90.4% against 84.5% (rotation) and 81.9% (none); ×2: 83.5 / 75.2 / 71.3%. Source also leads for
  stroke and ink changes; with heavy pixel noise (σ 0.05) rotation leads (94.2% vs 93.5%).
- If the private images were not digit spectra at all, every model trained on the student file would fail alike.

## 8. Error analysis and efficiency (material)

- Confusion is dominated by f↔k (6/9): 34 + 23 errors (f→k + k→f, non-junk) for the rotation ensemble, 29 + 23 for the source ensemble.
- Hidden 1s: every model gets ~22 of the 23 wrong (random labels).
- Junk: accuracy ~13% on junk images (chance 11.1%).
- Efficiency curve: accuracy against trainable parameters and CPU time for every family (experiment page);
  separable convolutions show that fewer MACs need not mean faster on a CPU.
- Hardware for every timing: NVIDIA RTX A6000; AMD Ryzen Threadripper 3970X (64 threads); Python 3.12.15,
  TensorFlow 2.21.0, Keras 3.15.1 (`docs/ENVIRONMENT.md`). Ensemble benchmarks used batch 128, runner timings batch
  1,024; say which when quoting.

## 9. Reflection: limitations and open points

- The augmentation setting was picked on the validation part from six pilots; cross-validation (87.02% pooled,
  smaller training sets) is the cautious figure. The hold-out reads are listed at the top of this file and in §6a.
- Cell 1 must rebuild the junk detector and the digits. With the final model's retrieval settings (8 starts,
  800 + 100 iterations) that is ~5.2 min on one GPU and ~7.4 h on a 64-thread CPU, and Cell 1 takes ~10 min on a GPU
  and ~9 h on that CPU in all. Cheaper settings (4 starts, 400 iterations) would take ~1.3 min / ~85 min, but they
  were kept out of Cell 1 so it retrains the frozen model.
- Not tried: removing the hidden 1s from training; keeping a share of original spectra (`src_keep`); training on
  train + validation.
- No external data: the digits resemble a public handwritten-digit set, but the rules forbid external datasets.

## 10. Still to do

Done: notebook 05 (ensembles, phase retrieval, source-domain augmentation, hybrids, robustness, final model);
`ADR-source-domain-augmentation`; the reduced notebook, both paths run from a fresh kernel; the export
(`exports/final_model.json`); the CNN's hold-out score (3,918 / 4,500 = 87.07%).

1. Write the report: one notebook, at most 30 A4 pages as a PDF, built from notebooks 01–05 and these notes.

## 11. Sources to cite (check each before the reference list)

- Chollet, F., & Watson, M. (2025). *Deep learning with Python* (3rd ed.). Manning.
- Fienup, J. R. (1982). Phase retrieval algorithms: A comparison. *Applied Optics, 21*(15), 2758–2769.
- Simard, P. Y., Steinkraus, D., & Platt, J. C. (2003). Best practices for convolutional neural networks applied to
  visual document analysis. *ICDAR 2003*, 958–962.
- Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). mixup: Beyond empirical risk minimization. *ICLR*.
- Beyer, L., et al. (2022). Knowledge distillation: A good teacher is patient and consistent. *CVPR*.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*. (AdamW)
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *ICLR*. (cosine decay)
- Szegedy, C., et al. (2016). Rethinking the Inception architecture for computer vision. *CVPR*. (label smoothing)
- Ioffe, S., & Szegedy, C. (2015). Batch normalization. *ICML*.
- He, K., et al. (2016). Deep residual learning for image recognition. *CVPR*. (ResNet50, `resnet_small`)
- Howard, A., et al. (2019). Searching for MobileNetV3. *ICCV*. Tan, M., & Le, Q. (2019). EfficientNet. *ICML*.
- Khosla, P., et al. (2020). Supervised contrastive learning. *NeurIPS*.
- AI use: Claude (Anthropic) was used for code, experiments and drafting; disclose as the course requires.
