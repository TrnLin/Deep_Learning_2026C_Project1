# Report layout: `s4043097_project1_report.pdf`

> **Historical planning document (24 Nov 2026).** The report has since been written and B2 replaced the CNN as
> the final model; the report notebook is the current source. Kept as a record of the plan.

Planned layout of the report notebook (`report/s4043097_project1_report.ipynb`), exported to at most **30 A4 pages**
(the honesty statement, AI disclosure and environment versions included). Sections follow brief §4 in its order.
Prose is drafted in the Claude Doc "s4043097 Project 1 report draft"
(https://claude.ai/artifact/8cs8vvY7pHBnM6LVwU9ESJ), one heading per section below; when a section is final it moves into the notebook's
Markdown cells and the notebook becomes its master copy. Raw material: `docs/report_journey.md`.

**Self-contained rule (lecturer, 26 Nov 2026):** submission requirements stay exactly as specified, so the report must
carry its own evidence. Every claim's number, figure or table goes in the report; the repo is pointed to only where
the detail truly cannot fit (full run logs, code). ADR names in tables are labels, never a substitute for the reason.

Written 2026-11-24. Nothing in the notebook exists yet.

## Legend

| Block | Meaning | Input in the PDF |
|---|---|---|
| **MD** | Markdown prose, drafted in the Google Doc | — |
| **EV** | Evidence code cell: short, reads `results/*.json`, the `.keras` file or the split | visible |
| **FIG** | Figure from a one-line call `rf.<name>()` (`src/p1/report_figures.py`) | hidden (`remove-input`) |
| **IMG** | Saved PNG embedded in Markdown | — |
| **DIA** | Diagram to draw as SVG (`report/figures/`), embedded in Markdown | — |
| **TAB** | Table built from results files | hidden or visible, as marked |

Status of each item: *exists* (use as is), *port* (re-plot a notebook figure in the module), *new* (new function or
data), *draw* (diagram), *write* (prose with no draft yet).

## Page budget

| § | Section | Pages |
|---|---|---|
| 0 | Front matter | 1 |
| 1 | Objective and approach | 1.5 |
| 2 | Dataset inspection | 4 |
| 3 | Validation and preprocessing | 2.5 |
| 4 | Model architecture | 2 |
| 5 | Training methodology | 2 |
| 6 | Experiments and results (incl. 0.75 p for §6.9, added 2026-11-29) | 8.75 |
| 7 | Evaluation and error analysis | 3.5 |
| 8 | Reflection and reproducibility | 2 |
| 9 | Sources and acknowledgements | 1.5 |
| | Buffer | 1.25 |
| | **Total** | **30** |

Prose target about 7,000–8,000 words in all. Notebook §s below refer to `notebooks/0N_*.ipynb`.

---

## 0. Front matter (1 p)

| Block | Content | Source | Status |
|---|---|---|---|
| MD | Title: COSC3007 Deep Learning, Project 1 report, s4043097, date | — | write |
| MD | Academic honesty statement, verbatim from brief §6 | reduced notebook cell 0 | exists |
| MD | Summary box: task; final model `cnn_base` width 32 with source-domain augmentation; 157,609 trainable parameters; validation 87.47% (3-seed mean 87.30%); hold-out 3,918 / 4,500 = 87.07% [86.05, 88.02]; GPU time for 4,500 images, 49.4 ms (in the doc); one sentence on the source CNN (0.8–1.1 points higher, ~4,000× slower, §6.9; suggested 2026-11-29) | ADR-final-model, `final-model-holdout-result.json`, `final_model.json` | write |
| MD | Repo line: "Code and full experiment log: `github.com/TrnLin/Deep_Learning_2026C_Project1` (private, access on request)" | — | write |
| MD | Short contents list | — | write |
| code | Setup: imports, paths, `rf.setup()` style | — | new, hidden |

## 1. Objective and approach (1.5 p)

| Block | Content | Source | Status |
|---|---|---|---|
| MD | 1.1 Task: 9 classes `a b c d e f g h k`, 32×32 float32 in [0, 1], scored on a private set of the same format; rubric ranks accuracy (50) and efficiency (30), hence the accuracy-against-cost framing | brief §1, rubric; journey §1 | write |
| MD | 1.2 Approach: universal workflow (Chollet & Watson, 2025, ch. 6): inspect data, baselines, one fixed protocol, ablations (283 logged runs), refine the best model, then check it against alternatives found later without the hold-out (§6.9) | journey §0–1; `runs.jsonl` | drafted; 2026-11-29 suggestions in doc |
| DIA | **D1 Pipeline.** Training path: split → junk detector → phase retrieval → source-domain augmentation → forward model → CNN. Prediction path: image → CNN → letter (no phase retrieval at prediction) | journey §5.5–5.6, §7 | draw |
| MD | 1.3 Outcome in three sentences, pointing to §6 and §7 | journey §0 | write |

## 2. Dataset inspection (4 p)

| Block | Content | Source | Status |
|---|---|---|---|
| EV | 2.1 Format and integrity: **T2.1 Dataset facts** (shape, dtype, value range, per-image min 0 / max 1, no NaNs) | 01 §1.2, §1.5 | new (short cell) |
| IMG / FIG | **F2.1 Values and classes** (a) images per class, (b) pixel-value histogram; `e` 3,066 to `g` 3,492, ratio 1.14, majority baseline 11.6% | 01 §1.3, §1.5; `report_figures.values_and_classes` | done (`report/figures/F2.1_values_and_classes.png`) |
| FIG | **F2.2 Class gallery**, 8 random images per class, junk (score > 0.5) outlined | 01 §3.1, §6.3; `report_figures.class_gallery` | done (`report/figures/F2.2_class_gallery.png`) |
| MD | 2.2 What the images are: centred, log-scaled DFT magnitudes (DC at (16, 16), exact point symmetry, log compression); position means frequency | 01 §2.1–2.4 | write |
| FIG | **F2.3 Point symmetry and DC term** (one panel each) | 01 §2.1–2.2 | done (`report_figures.dc_and_symmetry`, `report/figures/F2.3_dc_and_symmetry.png`) |
| MD | 2.3 Consequences for augmentation: flips, transposes and 90° turns break class cues; Keras `RandomRotation` pivots off the DC term | 01 §2.5, §5.2–5.6 | write |
| MD | 2.4 Junk images: ~10.4% single bright bars with random labels (spread p = 0.15); ceiling ≈ 90.7% | 01 §6 | write |
| FIG | **F2.4 Junk evidence** (a) label evenness of 30 clusters, (b) PCA-50 logistic accuracy on all / not flagged / flagged (examples are outlined in F2.2) | 01 §6.1, §6.4; `report_figures.junk_evidence` | done (`report/figures/F2.4_junk_evidence.png`) |
| MD | 2.5 Label noise, duplicates and leakage checks: < 0.5% other label noise, no exact / near / mirrored duplicates | 01 §7.4, §8 | write |
| MD | 2.6 Hardest pairs: f–k, then c–e, b–e, b–c, d–g (forward pointer to §6.5 and §7.4) | 01 §7.1–7.2, §9.5 | write |
| TAB | **T2.2 Findings → decisions** (finding, report section, decision; no ADR column, per the self-contained rule) | 01 §10.1 | drafted in the doc (10 rows) |

Decided 2026-11-29: the handwritten-digit finding (05 §2) stays in §6.5, in the order it was found (open decision 4).

## 3. Validation and preprocessing (2.5 p)

| Block | Content | Source | Status |
|---|---|---|---|
| MD | 3.1 Split: stratified 70/15/15, seed 19, fingerprint `ce1ae4ceb3b1`; why a hold-out scored once. Validation optimism with numbers: all 283 runs scored on the same 4,500 validation images; alternate split (same 25,500 development images, seed 19, one run) 86.89% (3,910) vs 87.47%; hold-out 87.07%; each gap within about one SE | ADR-split-70-15-15-holdout, ADR-stratified-split-and-seeds; `alternate-split-validation.json`, `source-generalization-audit.json` | drafted; 2026-11-29 suggestions in doc |
| EV | **T3.1 Split sizes**: one row per part; columns Images, smallest–largest class, largest class-share deviation, flagged junk (n, %), use. Train 21,000 (`e` 2,146 – `g` 2,444, 0.004 pts, 2,215 = 10.5% out of fold); val 4,500 (`e` 460 – `g` 524, 0.01 pts, 469 = 10.4%); test 4,500 (same, 445 = 9.9%) | `p1.data`, junk cache `ce1ae4ceb3b1_s19` | in doc as a table; notebook cell later |
| MD | 3.2 Seeds and repeats: 19, 20, 21 for every compared configuration; paired differences with 95% t-intervals; op determinism (evidence: fresh Cell 1 re-run reproduced 3,936 / 4,500, history equal to 4 decimals; three width-24 runs repeated four days later gave identical accuracies 86.93 / 87.13 / 87.18%, which is why 283 rows hold 280 distinct runs; the "bit-identical across GPUs" note has no record) | ADR-validation-reporting; journey §3–4; `runs.jsonl` (`ablation:width` vs `ablation:size`, width 24) | drafted; 2026-11-29 suggestion in doc |
| MD | 3.3 Input preprocessing: the given [0, 1] values, no per-image standardisation (intensity statistics alone reach 41.9%) | ADR-input-preprocessing; 01 §4.3 | write |
| MD | 3.4 Junk cleaning of the training part only: PCA-50 → k-means 30 → label evenness ≥ 0.97 → logistic score > 0.5; 2,215 of 21,000 dropped; validation and test never filtered. Threshold 0.5 in 280 runs; 3 runs (25 Nov, after the freeze) train the final recipe with junk kept on 21,000 images: 87.14% vs 87.30%, −0.16 [−1.56, +1.25], non-junk 95.87% both ways, so no detectable effect on the CNN | ADR-junk-training-cleaning; `runs.jsonl` (`ablation:leave-one-out`, `junk_threshold` null) | drafted; 2026-11-29 suggestions in doc |
| MD | 3.5 Leakage controls: every fitted step uses the training part; retrieval uses no labels; CV refits the detector per fold; hold-out plan pinned by sha256 | journey §3; ADR-final-model-holdout-protocol | write |
| — | ~~D4 Split and fitting map~~: dropped 2026-11-28 (D1 covers the paths; §3.5 says what is fitted where in four bullets) | — | dropped |

## 4. Model architecture (2 p)

| Block | Content | Source | Status |
|---|---|---|---|
| DIA | **D3 Architecture**: Conv-BN-ReLU stages 32-32 / 64-64 / 128 with max pooling, Flatten, dropout 0.3, Dense 9 softmax; structure and map sizes only (numbers are in T4.1) | `src/p1/models/cnn.py`; 05 §6 summary | done (`report/figures/D3_architecture.drawio`, `D3_architecture.png`) |
| EV | **T4.1 Layer table and parameter count**: load the submitted `.keras`, check sha256 against `final_model.json`, print one row per Conv-BN-ReLU block / pool / head (output shape, trainable, non-trainable, MACs; layout from `personal/pages/cnn-w32-explained`), totals 157,609 / 640 / 158,249 and 28,624,896 MACs | 05 §6 cell; `report_figures.architecture_table` | done (code) |
| MD | 4.1 Why a plain CNN: local, translation-equivariant filters suit a spectrum whose position means frequency; BatchNorm for stable training; pooling to grow the receptive field. 5×5 kernels tested: width 16 no augmentation −0.34 [−0.74, +0.06] (105,945 vs 44,249 parameters); width 32 + rotation −0.39 [−1.40, +0.63] (403,881) | 02 §3; theory; `runs.jsonl` (`ablation:kernel`, no notebook write-up) | drafted; 2026-11-29 suggestion in doc |
| MD | 4.2 Why this size: width curve with source augmentation, 3 seeds each (16 / 20 / 24 / 32 / 48: 86.70 / 86.96 / 87.08 / 87.30 / 87.57%), plus 64-filter stage 3 (111,401, 87.24%); near-ties at width 24 and 64-filter stated plainly (decided 2026-11-29, below); limit "no other family" to spectrum classifiers and point to §6.9 for the source CNN | 02 §10, 05 §4, ADR-final-model; `runs.jsonl` (`ablation:width`, `ablation:size`) | drafted; 2026-11-29 suggestions in doc |

Decided 2026-11-28 (user): §4.2 keeps Flatten and cites both GAP results: 02 §9 (widths 8 / 16, no augmentation)
+0.21 [−0.01, +0.43]; PR #29 research runs (width 32, source augmentation, 100 epochs, non-deterministic, seeds 19–21)
86.97% vs 87.16%, −0.20 [−0.94, +0.54]. At width 32 GAP saves 17,280 parameters (11%), not 16%. §4.1 cites
Simonyan & Zisserman (2015) for stacked 3×3 convolutions (add to §9).

Decided 2026-11-29 (user, audit of PRs #30–#32):
- Width 24 (92,289 parameters, −0.21 [−1.02, +0.59]) and the 64-filter third stage (111,401, −0.06 [−0.36, +0.24])
  match width 32 within seed noise. §4.2 says so plainly: a parameter-first ranking would prefer them; they finished
  only as the model was frozen (width 24, 21 Nov ~18:15–18:50 UTC; freeze commit 18:24 UTC) or after the hold-out was
  scored (64-filter, 25 Nov), so they were not part of the decision; width 32 is ahead on every point estimate,
  validation overstates both alike, so the gap should persist on new data, and accuracy carries 50 points against
  30. Width 48 now has three seeds: 87.57%, +0.27 [−0.61, +1.16]. §8.2 lists the smaller variants.
- The source CNNs are not submitted for two reasons, in this order: (a) inference time, about ×4,000 on the GPU
  (206 s vs 49.4 ms for 4,500 images) and an estimated 5.4 h on a 16-thread CPU; (b) they came after the hold-out
  was scored (22 Nov), so adopting one would leave the submission without an untouched test estimate. Do not argue
  alternate-split shrinkage (the source CNN's lead grew there) or a timeout (the brief sets no time limit).

## 5. Training methodology (2 p)

| Block | Content | Source | Status |
|---|---|---|---|
| TAB | **T5.1 Training settings**, 3 columns (Setting · Final model · How it was set; untested values marked "Standard value, not varied"): loss, optimiser, weight decay, schedule, batch, epochs, dropout, augmentation, training data and seed | `final_model.json`, the run's row in `results/runs.jsonl` (lr, wd, batch), `cnn_base` default (dropout) | drafted in doc; code not written |
| MD | 5.1 Activations, output and loss (merged): ReLU, softmax, categorical cross-entropy (Chollet & Watson, 2025); label smoothing 0.05 (Szegedy et al., 2016); +0.33 [+0.09, +0.56] over 12 pairs for own CNNs, +0.03 for backbones; not re-tested with augmentation | 04 §1 | drafted |
| MD | 5.2 Optimiser and schedule: AdamW 1e-3, weight decay 1e-4 not on biases or BN (Loshchilov & Hutter, 2019); cosine decay to 0 (Loshchilov & Hutter, 2017); batch 128 | ADR-fixed-budget-cosine-training | drafted |
| MD | 5.3 Regularisation: BatchNorm, dropout 0.3, weight decay, label smoothing, junk removal, augmentation (§6.6) | journey §4; 05 finding 5 | drafted |
| MD | 5.4 Fixed 100-epoch budget instead of early stopping, final weights kept; validation feeds only the curves; 60 → 100 epochs changed nothing (−0.00 over 33 pairs) | ADR-fixed-budget-100-epochs; 02 §5–6, §13; final run history.json | drafted |
| FIG | *Dropped; insert only if room is left at the end* **F5.1 Epoch pilot**: fix the title (no code names) and the 70% y-axis cut; caption the settling as the learning rate reaches 0 | 02 §6 | dropped (2026-11-29) |

§5 issues from the 2026-11-29 audit (for the thread drafting §5; not edited by the audit). All are paired by seed,
three seeds, 95% t-intervals, from `results/runs.jsonl`:
- T5.1 "Weight decay: standard value, not varied" and §5.2 "No run varied … the weight decay" are wrong. On the rotation
  recipe (04 §6.7): 1e-2 −0.16 [−0.62, +0.30], 5e-2 −0.27 [−0.64, +0.09]. On the final recipe without weight decay:
  87.30%, −0.00 [−0.72, +0.72].
- T5.1 "Dropout: standard value, not varied" is wrong. Dropout 0.5 on the rotation recipe: −0.32 [−0.49, −0.15], every
  seed down (04 §6.7). No dropout on the final recipe: 87.47%, +0.18 [−0.46, +0.81].
- §5.1 "tested without augmentation and kept": label smoothing was also removed from the final recipe, −0.07
  [−0.85, +0.71] (87.23%).
- §5.1 ReLU is argued only: ELU −0.00 [−0.34, +0.34] (87.30%), SELU −0.16 [−0.70, +0.37] (87.13%); self-normalising
  SELU nets without BatchNorm 87.02% (AlphaDropout 0.1) and 87.14% (0.3).
- §5.3: on the final recipe, removing dropout, weight decay, label smoothing or junk cleaning each makes no detectable
  difference: source augmentation is the regulariser that counts.
- §5.4: add one sentence (decided 2026-11-29): 200 epochs on the final recipe gave +0.21 [−0.51, +0.94] (87.51%; seed 19
  pilot 20 Nov, seeds 20–21 on 25 Nov), "no detectable gain for twice the training time". Frame it as a check that 100
  is enough, never as a possible gain.
- The leave-one-out, activation and budget runs (25 Nov) came after the hold-out was scored; say so where cited.

## 6. Experiments and results (8 p)

| Block | Content | Source | Status |
|---|---|---|---|
| MD | 6.0 Protocol recap: one runner, one row per run in `results/runs.jsonl`, same budget, 3 seeds | journey §4; 05 finding 5 | drafted |
| EV | **T6.1 Baselines and reference CNNs**: majority, half-plane logistic, MLP, PCA-100 + RBF-SVM, `cnn_base` width 8 / 16 / 24 / 32 (val acc, params, CPU ms) | `runs.jsonl`; 02 §2, §8 | new (short cell) |
| MD | 6.1 Baselines: what a CNN adds over classical models | 02 §2, §14 | write |
| FIG | **F6.1 Accuracy against trainable parameters and against CPU time**, every family (own CNNs, separable, dilated, residual, mini-Xception, three ImageNet backbones, the two chapter-8 CNNs; source CNNs marked "needs reconstruction at prediction") | `runs.jsonl`; 02 §11, 03 §3/§5/§7; `accuracy-size-paired.json` | new |
| MD | 6.2 Architecture families: all own CNNs 35k–270k parameters within 0.8 points; separable slower on CPU; frozen ImageNet features 63–66%; ResNet50 ties width 32 at ×149 parameters; Chollet & Watson ch. 8 CNNs on the spectrum, 3 seeds: dogs/cats structure 84.93% (154,849), MNIST convnet 82.30% (371,977) | 03 findings; `textbook-ch8-validation.json` | write |
| FIG | **F6.2 Ablations, paired by seed** (forest plot, 95% intervals), two panels. (a) Without source augmentation: GAP head, half-plane input, width, label smoothing, 60 vs 100 epochs, 5×5 kernels, rotation, mixup, gamma + noise, SupCon, regularisation on top of rotation (±15°, dropout 0.5, weight decay 1e-2 / 5e-2). (b) On the final recipe (mark "after the freeze"): no junk cleaning, no label smoothing, no weight decay, no dropout, ELU, SELU, 200 epochs; plus source vs rotation, source vs none | `runs.jsonl`; 02 §9, 04 (§6.7), 05 §3.2; `ablation:*` rows (most without a notebook write-up) | new |
| MD | 6.3 Refinements: label smoothing, width 40, spectrum-specific CNNs, ResNet50 at 224 px, SupCon; nothing on top of rotation helps (04 §6.7); on the final recipe no single regulariser is detectable once source augmentation is on | 04 §1–5, §6.7; `runs.jsonl` | write |
| IMG | **F6.3 Spectrum rotation ±10° about the DC term** | `data_preview/augmentation_grid.png` | exists |
| MD | 6.4 Augmentation in spectrum space: rotation 86.51%, +0.88 [+0.02, +1.75]; mixup and gamma + noise no gain | 04 §6; ADR-small-centred-rotation-augmentation | write |
| DIA | **D2 Phase retrieval and source-domain augmentation**: spectrum → HIO retrieval (support 22×22, non-negativity) → digit → distort (affine + elastic) → redraw at 3× → forward model → new spectrum | `src/p1/phase.py`, `src/p1/augment.py` | draw |
| IMG | **F6.4 Recovered digits by class** (a = 0, b = 2 … k = 9; junk = 1) | `data_preview/sources_by_class.png` | exists |
| MD | 6.5 The images are spectra of handwritten digits: round-trip RMS 0.0026 median vs 0.13 between images; controls fail (0.0169, 0.0523); f/k = 6/9; hidden 1s | 05 §2; `phase-retrieval-controls.json` | write |
| IMG | **F6.5 Source-domain augmentation examples** | `data_preview/source_augmentation_grid.png` | exists |
| TAB | **T6.2 Source-augmentation pilots** (seed 19, six settings) | 05 §3.1 | port, hidden |
| EV | **T6.3 Three regimes × three seeds** (none / rotation / source), all and non-junk, plus paired differences | `runs.jsonl`; 05 §3.2 | port (short cell) |
| FIG | **F6.6 Learning curves**, mean of three seeds per regime: training accuracy, validation accuracy, validation loss | `results/report/history/*.json` (snapshot, 2026-11-29) | port |
| MD | 6.6 Source-domain augmentation: 87.30% (3 seeds), +0.79 [−0.10, +1.67] over rotation (interval includes zero: say so); 3-fold CV source − rotation +0.76 [+0.04, +1.47], every fold up (the only interval that clears seed noise; it confirmed, not made, the choice); non-junk errors 251 → 199 → 164 | 05 §3; `source-augmentation-cv.jsonl` | write |
| TAB | **T6.4 Ensembles, specialists, distillation, test-time views** on both bases (correct, acc, params, CPU ms with its procedure) | 05 §1, §4; results JSONs | port, hidden |
| MD | 6.7 Combining models: at most a few tenths for ×3 cost; specialist no longer helps on the new base | 05 §1, §4 findings | write |
| FIG | **F6.7 Width with source augmentation**, 3 seeds each: 16 / 20 / 24 / 32 / 48 (86.70 / 86.96 / 87.08 / 87.30 / 87.57%; 44,249 / 66,109 / 92,289 / 157,609 / 340,089 parameters) plus the 64-filter third stage (111,401, 87.24%); mark points finished after the freeze | 05 §4; `runs.jsonl` (`ablation:width`, `ablation:size`) | port + new points |
| MD | 6.8 Final selection: why width 32, one model, seed 19 (fixed, not picked); rejected alternatives; the width-24 / 64-filter near-ties as decided under §4 | ADR-final-model-source-aug-cnn-w32 | write |
| TAB | **T6.5 Spectrum CNN against source CNNs**: trainable parameters as trained (157,609 / 44,249 / 157,609; not the BN-folded 157,289 / 44,089), validation seed 19 and 3-seed mean (87.47 / 87.30; 87.67 / 88.07; 88.33 / 88.36), paired difference vs the re-scored 87.27% (+0.79 [+0.36, +1.22], +1.09 [+0.67, +1.50]; image bootstrap conditional on the seeds: label it), alternate split seed 19 (86.89 / 87.38 / 87.91%), warm GPU time for 4,500 images (49.4 ms / 205.8 s / 206.0 s) | `accuracy-size-paired.json`, `alternate-split-validation.json`, `source-inference-benchmark.json`, `textbook-ch8-validation.json` | new |
| MD | 6.9 Checks after the model was frozen (new, 2026-11-29, about 0.75 p): what a source CNN is; T6.5; the two reasons it is not submitted (decided under §4: time first, then the hold-out order); one line for the cascade (88.18%, seed 19, 11.7 s; 314,578 = two BN-folded width-32 models, i.e. 2 × 157,609 trainable as trained); one line for faster reconstruction (packed third view 147 s, same labels; short reconstruction 51 s, 3 fewer correct); one line together for ACB (87.27%), BatchNorm recalibration (mixed), bottleneck (95,081, 87.04%), autocorrelation input (201,849, 87.48%) and low-rank source CNN; none read the hold-out | journey §5.8; PR #30; results files above, `cascade-check.json`, `packed-third-view.json`, `short-hio-inference.html`, `acb-reparam-validation.json`, `bn-recalibration-validation.json`, `compact-bottleneck.json`, `source-cnn-lowrank-validation.json` | write |

## 7. Evaluation and error analysis (3.5 p)

| Block | Content | Source | Status |
|---|---|---|---|
| EV | **T7.1 Validation results of the final model**: all 87.47%, non-junk 95.93%, junk 14.7%, ceiling; 3-seed mean | `final_model.json`, `runs.jsonl` | new (short cell) |
| EV | **T7.2 Hold-out test, scored once**: 3,918 / 4,500 = 87.07%, Wilson [86.05, 88.02]; non-junk 95.39%; read from the result file only | `final-model-holdout-result.json`; 05 §6 | port |
| MD | 7.1 Protocol: plan registered and hashed before scoring; report-only | ADR-final-model-holdout-protocol | write |
| FIG | **F7.1 Confusion matrix (non-junk) and per-class recall**, validation and test side by side | 05 §6; hold-out JSON | port |
| FIG | **F7.2 Misclassified examples**: f↔k (6/9) pairs with their recovered digits, hidden 1s, other errors | `results/report/final_val_nonjunk_errors.npz`, `final_val_pred.npy` (snapshot, 2026-11-29) | new |
| MD | 7.2 Error budget: 164 non-junk errors; f→k 31, k→f 24; hidden 1s 22 of 23; what remains fixable | 05 §6; journey §5.6 | write |
| FIG | **F7.3 Robustness to handwriting shift** | 05 §5 | port |
| MD | 7.3 Robustness: junk share, handwriting shift, pixel noise | 05 §5 findings | write |
| EV | **T7.3 Inference time**: hardware, threads, batch size, warm-up, repeats for each row. GPU (RTX A6000), the headline (open decision 6): 49.4 ms for 4,500 images (Cell 2 `predict_fn`, batches of 128, 10 warm-up calls, 60 rounds, median); one batch of 128: 1.40 ms. CPU (Threadripper 3970X, 64 threads, batches of 1,024, runner protocol): 607 ms. Contrast: source CNN 206 s on the same GPU. The 2026-11-24 measurements (12 threads, 1 thread, one image) have no file and are dropped | `textbook-ch8-validation.json` `timing_gpu`; `exports/final_model.json` / `runs.jsonl` `timing_cpu`; `source-inference-benchmark.json`; `src/p1/measure.py` docstring | new |
| MD | 7.4 Efficiency: 157,609 parameters, 28.6 M MACs, 0.71 MB; fewer MACs need not mean faster on CPU (separable); training cost of Cell 1 (573.5 s on one GPU, about 9 h on CPU) | `final_model.json`; 03 §1; 05 §6 note | write |

## 8. Reflection and reproducibility (2 p)

| Block | Content | Source | Status |
|---|---|---|---|
| MD | 8.1 Limitations: augmentation setting picked on validation from six pilots (CV is the cautious figure); one split, and all 283 runs scored on the same 4,500 validation images (alternate split, one seed: 86.89% vs 87.47%); source-CNN gains measured on validation only; junk and hidden-1 ceiling; 6/9 is an information limit; Cell 1 is slow on CPU; training commit recorded dirty, covered by the Cell 1 equivalence check | journey §5.8, §9; `final_model.json`; `alternate-split-validation.json`, `source-generalization-audit.json` | write |
| MD | 8.2 Possible improvements: under a parameter-first ranking, width 24 or a 64-filter third stage (§4.2); a source CNN where inference time allows (§6.9); drop hidden 1s from training; keep a share of original spectra; train on train + validation; [GAP head with source augmentation] | journey §9; §4.2, §6.9 | write |
| MD | 8.3 Key insights: data before architecture; augment in the domain that made the data (it made the other regularisers redundant, §6.3); measure cost the way it is ranked | journey §0 | write |
| TAB | **T8.1 Reproduction record**: seeds, split fingerprint, run id, model sha256, junk and retrieval settings, reduced-notebook check (3,936 reproduced) | `final_model.json`, 05 §6 note | new, visible |
| EV | **T8.2 Environment versions**, printed live: Python, TensorFlow, Keras, NumPy, pandas, scikit-learn, Matplotlib, CUDA / cuDNN, GPU, CPU, OS | `docs/ENVIRONMENT.md` | new (short cell) |

## 9. Sources and acknowledgements (1.5 p)

| Block | Content | Source | Status |
|---|---|---|---|
| MD | 9.1 References, APA 7: Chollet & Watson; Fienup; Gonzalez & Woods (2018, 4th ed., ch. 4: DFT symmetry, checked); Simard et al.; Zhang et al. (mixup); Loshchilov & Hutter ×2; Szegedy et al.; Ioffe & Szegedy; He et al.; Howard et al.; Tan & Le; Khosla et al.; Beyer et al.; Keras and TensorFlow | journey §11 (each to be checked) | write |
| MD | 9.2 External code and pretrained models: ImageNet weights via `keras.applications`, used in experiments only, not in the final model; HIO written from the paper | 03 §6–7; `src/p1/phase.py` | write |
| MD | 9.3 Course materials and dataset | — | write |
| MD | 9.4 AI-use disclosure, in the course's required form | course rules (needed) | write |

---

## Figure, table and diagram register

| ID | Title | Kind | Status |
|---|---|---|---|
| D1 | Pipeline: training and prediction paths | DIA | draw |
| D2 | Phase retrieval and source-domain augmentation | DIA | draw |
| D3 | `cnn_base` width 32 architecture | DIA | draw |
| D4 | Split and fitting map | DIA | dropped (2026-11-28) |
| F2.1 | Values and classes | FIG | done |
| F2.2 | Class gallery (junk outlined) | FIG | done |
| F2.3 | DC term and point symmetry | FIG | done |
| F2.4 | Junk evidence | FIG | done |
| F5.1 | Epoch pilot | FIG | dropped; insert if room |
| F6.1 | Accuracy against parameters and CPU time | FIG | new |
| F6.2 | Ablation forest plot, two panels (without / with source augmentation) | FIG | new |
| F6.3 | Spectrum rotation grid | IMG | exists |
| F6.4 | Recovered digits by class | IMG | exists |
| F6.5 | Source-domain augmentation grid | IMG | exists |
| F6.6 | Learning curves, three regimes | FIG | port |
| F6.7 | Width curve with source augmentation (16 / 20 / 24 / 32 / 48 + 64-filter stage 3) | FIG | port + new points |
| F7.1 | Confusion and recall, validation and test | FIG | port |
| F7.2 | Misclassified examples | FIG | new |
| F7.3 | Robustness to handwriting shift | FIG | port |
| T2.1 | Dataset facts | EV | new |
| T2.2 | Findings → decisions | TAB | port |
| T3.1 | Split sizes | EV | in doc (table); notebook cell later |
| T4.1 | Layer table and parameter count | EV | port |
| T5.1 | Training settings | TAB | new |
| T6.1 | Baselines and reference CNNs | EV | new |
| T6.2 | Source-augmentation pilots | TAB | port |
| T6.3 | Three regimes × three seeds | EV | port |
| T6.4 | Ensembles and specialists | TAB | port |
| T6.5 | Spectrum CNN against source CNNs (§6.9) | TAB | new (2026-11-29) |
| T7.1 | Final model on validation | EV | new |
| T7.2 | Hold-out test | EV | port |
| T7.3 | Inference time | EV | new |
| T8.1 | Reproduction record | TAB | new |
| T8.2 | Environment versions | EV | new |

## Data the report notebook needs outside git

`runs/` and `cache/` are git-ignored and exist only in the main checkout. Done 2026-11-29 (open decision 3):
`results/report/` holds the `history.json` of the nine three-regime runs (F6.6), `final_val_pred.npy` of the final
run, and `final_val_nonjunk_errors.npz` (the 164 non-junk validation errors with their recovered digits, F7.2; built
by `scripts/snapshot_report_errors.py`); provenance in `results/report/README.md`. The 2026-11-24 timings were not
found in any file and are dropped: T7.3 uses the 49.4 ms GPU benchmark and the runner's logged CPU time. Uncommitted
until the user asks.

## Open decisions

1. ~~Run the junk-cleaning ablation on the CNN (and dropout / weight decay)?~~ Closed 2026-11-29: both exist on main.
   Junk kept, final recipe: −0.16 [−1.56, +1.25] (§3.4). Dropout and weight decay: rotation recipe (04 §6.7) and
   final-recipe leave-one-out (§5 issues list, F6.2).
2. Course wording for the AI-use disclosure (§9.4).
3. ~~Snapshot the git-ignored run files into `results/report/`?~~ Decided and done 2026-11-29 (user): the small set
   (about 240 KB), see "Data the report notebook needs outside git".
4. ~~Phase-retrieval finding in §6.5 (order found) or §2.7 (data section)?~~ Decided 2026-11-29 (user): §6.5, in the
   order found. §2 stays Final with its three forward pointers (§2.2, §2.4, §2.6); the abstract and §1.3 state the
   conclusion up front; §6.5 tells the loop back to the data (modelling plateau → phase retrieval → controls → §6.6).
   The doc's §6.5 "Open question" line and its comment thread are left for whoever drafts §6.5 to resolve.
5. GAP head vs Flatten: explain, or test with source augmentation?
6. ~~One timing procedure to quote throughout~~ Decided 2026-11-29 (user): GPU for the final model, CPU to compare
   architectures, each labelled with its purpose. Headline 49.4 ms for 4,500 images (RTX A6000, Cell 2 `predict_fn`,
   batches of 128, 10 warm-ups, 60 rounds, median); quoted in the abstract, §1.1, §6.9 and §7.5. F6.1 and the §6
   tables keep the runner's CPU times (runner GPU times vary 37–52 ms for one model, too noisy to rank models). T7.3
   shows both for the final model. Abstract and §1.1 updated in the doc.
7. ~~Run count wording~~ Decided 2026-11-29: "283 logged runs"; §3.2 explains the three repeated width-24 runs
   (280 distinct).
8. ~~Where post-freeze work goes~~ Decided 2026-11-29: new §6.9 for the new predictors; post-freeze ablations stay in
   F6.2 / F6.7, marked "after the freeze".

## Numbers to keep consistent

- 87.07% is both the hold-out score and the validation score of the rotation ensemble with ±5° views (3,918 each).
  Label every use.
- CPU time for 4,500 images: 607 ms (64 threads, batch 1,024, manifest; the one quoted) vs 534 ms (12 threads,
  batch 128, 2026-11-24, no file: do not quote).
- GPU time for 4,500 images: 49.4 ms (Cell 2 `predict_fn`, batches of 128, 10 warm-ups, 60 rounds, median;
  `textbook-ch8-validation.json`) vs 37.1 ms (manifest, batch 1,024) vs 30–37 ms (2026-11-24); runner logs for the
  same model range 37–52 ms; journey §6 says ~45 ms (no source).
- Three-seed mean of the final recipe: 87.30% (training log, 3,936 / 3,931 / 3,918) vs 87.27% (checkpoints
  re-scored, 3,936 / 3,930 / 3,916). Source-CNN comparisons use 87.27%.
- Source CNN parameters: 44,249 (width 16) and 157,609 (width 32) trainable as trained, vs 44,089 / 157,289 after
  BatchNorm folding (exports). Folded, the spectrum CNN is also 157,289; PR #30's table lists it that way, and journey
  §5.8 compares its total 158,249 with folded source counts. Quote trainable-as-trained everywhere.
- Source CNN accuracy: seed 19 87.67% / 88.33% vs three-seed 88.07% / 88.36% (three views). Their intervals are image
  bootstraps conditional on the seeds, not the seed t-intervals of §3.2: label them.
- Source CNN time for 4,500 images: 205.8 s / 206.0 s warm GPU (measured); about 19,400 s on 16 CPU threads
  (extrapolated from 256 images, not measured).
- Chapter-8 CNNs: seed 19 84.76% / 82.42% (PR #30) vs three-seed 84.93% / 82.30%.
- Run count: 283 rows, 280 distinct (three width-24 repeats), 210 before PRs #30–#32. Junk threshold 0.5 in 280
  rows, none in 3.
- Width 48: 87.40% on seed 19 (ADR) vs 87.57% three-seed mean.
- Junk-kept final recipe: non-junk 95.87% (95.865) both with and without cleaning.
- Ensemble CPU cost: ~×2 (source ensemble, ADR) vs ×2.8 (rotation ensemble, 05 §1).
- Junk accuracy: 14.7% (final model, validation), 11.2% (hold-out); journey says ~13%.
- Ceiling: 90.7% (validation), ≈ 90.3% (with hidden 1s), 91.2% (hold-out, junk share 9.9%).
- Notebook 05 §1 and §4: the column "CPU ms (batch 128)" is the time for all 4,500 images. Fix later.
