# Report layout: `s4043097_project1_report.pdf`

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
| 6 | Experiments and results | 8 |
| 7 | Evaluation and error analysis | 3.5 |
| 8 | Reflection and reproducibility | 2 |
| 9 | Sources and acknowledgements | 1.5 |
| | Buffer | 2 |
| | **Total** | **30** |

Prose target about 7,000–8,000 words in all. Notebook §s below refer to `notebooks/0N_*.ipynb`.

---

## 0. Front matter (1 p)

| Block | Content | Source | Status |
|---|---|---|---|
| MD | Title: COSC3007 Deep Learning, Project 1 report, s4043097, date | — | write |
| MD | Academic honesty statement, verbatim from brief §6 | reduced notebook cell 0 | exists |
| MD | Summary box: task; final model `cnn_base` width 32 with source-domain augmentation; 157,609 trainable parameters; validation 87.47% (3-seed mean 87.30%); hold-out 3,918 / 4,500 = 87.07% [86.05, 88.02]; CPU time for 4,500 images | ADR-final-model, `final-model-holdout-result.json`, `final_model.json` | write |
| MD | Repo line: "Code and full experiment log: `github.com/TrnLin/Deep_Learning_2026C_Project1` (private, access on request)" | — | write |
| MD | Short contents list | — | write |
| code | Setup: imports, paths, `rf.setup()` style | — | new, hidden |

## 1. Objective and approach (1.5 p)

| Block | Content | Source | Status |
|---|---|---|---|
| MD | 1.1 Task: 9 classes `a b c d e f g h k`, 32×32 float32 in [0, 1], scored on a private set of the same format; rubric ranks accuracy (50) and efficiency (30), hence the accuracy-against-cost framing | brief §1, rubric; journey §1 | write |
| MD | 1.2 Approach: universal workflow (Chollet & Watson, 2025, ch. 6): inspect data, baselines, one fixed protocol, ablations, refine the best model | journey §0–1 | write |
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

Open: the handwritten-digit finding (05 §2) is placed in §6.5, in the order it was found. Alternative: a §2.7.

## 3. Validation and preprocessing (2.5 p)

| Block | Content | Source | Status |
|---|---|---|---|
| MD | 3.1 Split: stratified 70/15/15, seed 19, fingerprint `ce1ae4ceb3b1`; why a hold-out scored once | ADR-split-70-15-15-holdout, ADR-stratified-split-and-seeds | write |
| EV | **T3.1 Split sizes**: one row per part; columns Images, smallest–largest class, largest class-share deviation, flagged junk (n, %), use. Train 21,000 (`e` 2,146 – `g` 2,444, 0.004 pts, 2,215 = 10.5% out of fold); val 4,500 (`e` 460 – `g` 524, 0.01 pts, 469 = 10.4%); test 4,500 (same, 445 = 9.9%) | `p1.data`, junk cache `ce1ae4ceb3b1_s19` | in doc as a table; notebook cell later |
| MD | 3.2 Seeds and repeats: 19, 20, 21 for every compared configuration; paired differences with 95% t-intervals; op determinism (evidence: fresh Cell 1 re-run reproduced 3,936 / 4,500, history equal to 4 decimals; the "bit-identical across GPUs" note has no record) | ADR-validation-reporting; journey §3–4 | write |
| MD | 3.3 Input preprocessing: the given [0, 1] values, no per-image standardisation (intensity statistics alone reach 41.9%) | ADR-input-preprocessing; 01 §4.3 | write |
| MD | 3.4 Junk cleaning of the training part only: PCA-50 → k-means 30 → label evenness ≥ 0.97 → logistic score > 0.5; 2,215 of 21,000 dropped; validation and test never filtered | ADR-junk-training-cleaning | write |
| MD | 3.5 Leakage controls: every fitted step uses the training part; retrieval uses no labels; CV refits the detector per fold; hold-out plan pinned by sha256 | journey §3; ADR-final-model-holdout-protocol | write |
| — | ~~D4 Split and fitting map~~: dropped 2026-11-28 (D1 covers the paths; §3.5 says what is fitted where in four bullets) | — | dropped |

## 4. Model architecture (2 p)

| Block | Content | Source | Status |
|---|---|---|---|
| DIA | **D3 Architecture**: Conv-BN-ReLU stages 32-32 / 64-64 / 128 with max pooling, Flatten, dropout 0.3, Dense 9 softmax; output shape and parameters per block | `src/p1/models/cnn.py`; 05 §6 summary | draw |
| EV | **T4.1 Layer table and parameter count**: load the submitted `.keras`, check sha256 against `final_model.json`, print trainable 157,609 / total 158,249 and MACs 28.6 M | 05 §6 cell | port (shorter) |
| MD | 4.1 Why a plain CNN: local, translation-equivariant filters suit a spectrum whose position means frequency; BatchNorm for stable training; pooling to grow the receptive field | 02 §3; theory | write |
| MD | 4.2 Why this size: width 32 against 8 / 16 / 40 / 48 (forward pointer to F6.7, Section 6.8); why not separable, dilated, residual or pretrained (forward pointer to §6.2) | 02 §10, 05 §4, ADR-final-model | write |

Open: 02 found the GAP head +0.21 [−0.01, +0.43] with 16% fewer parameters, but the final model uses Flatten. The
report must explain why (or say it is untested with source augmentation).

## 5. Training methodology (2 p)

| Block | Content | Source | Status |
|---|---|---|---|
| TAB | **T5.1 Training settings**: loss, label smoothing, optimiser, learning rate, schedule, weight decay, batch, epochs, dropout, seed | `final_model.json`, `p1.train` | new, visible |
| MD | 5.1 Activations and output: ReLU, softmax | — | write |
| MD | 5.2 Loss: categorical cross-entropy with label smoothing 0.05 (Szegedy et al., 2016); +0.33 [+0.09, +0.56] over 12 pairs for own CNNs | 04 §1 | write |
| MD | 5.3 Optimiser and schedule: AdamW 1e-3, weight decay 1e-4 not on biases or BN (Loshchilov & Hutter, 2019); cosine decay to 0 (Loshchilov & Hutter, 2017); batch 128 | ADR-fixed-budget-cosine-training | write |
| MD | 5.4 Regularisation: BatchNorm, dropout 0.3, weight decay, label smoothing, junk removal, augmentation (§6.6) | journey §4 | write |
| MD | 5.5 Fixed 100-epoch budget instead of early stopping, final weights kept; validation feeds only the curves; 60 → 100 epochs changed nothing (−0.00 over 33 pairs) | ADR-fixed-budget-100-epochs; 02 §5–6, §13 | write |
| FIG | *Optional* **F5.1 Epoch pilot** | 02 §6 | port |

## 6. Experiments and results (8 p)

| Block | Content | Source | Status |
|---|---|---|---|
| MD | 6.0 Protocol recap: one runner, one row per run in `results/runs.jsonl`, same budget, 3 seeds | journey §4 | write |
| EV | **T6.1 Baselines and reference CNNs**: majority, half-plane logistic, MLP, PCA-100 + RBF-SVM, `cnn_base` width 8 / 16 / 24 / 32 (val acc, params, CPU ms) | `runs.jsonl`; 02 §2, §8 | new (short cell) |
| MD | 6.1 Baselines: what a CNN adds over classical models | 02 §2, §14 | write |
| FIG | **F6.1 Accuracy against trainable parameters and against CPU time**, every family (own CNNs, separable, dilated, residual, mini-Xception, three ImageNet backbones) | `runs.jsonl`; 02 §11, 03 §3/§5/§7 | new |
| MD | 6.2 Architecture families: all own CNNs 35k–270k parameters within 0.8 points; separable slower on CPU; frozen ImageNet features 63–66%; ResNet50 ties width 32 at ×149 parameters | 03 findings | write |
| FIG | **F6.2 Ablations, paired by seed** (forest plot, 95% intervals): GAP head, half-plane input, width, label smoothing, 60 vs 100 epochs, rotation, mixup, gamma + noise, SupCon, source vs rotation, source vs none, [junk cleaning, if run] | `runs.jsonl`; 02 §9, 04, 05 §3.2 | new |
| MD | 6.3 Refinements: label smoothing, width 40, spectrum-specific CNNs, ResNet50 at 224 px, SupCon | 04 §1–5 | write |
| IMG | **F6.3 Spectrum rotation ±10° about the DC term** | `data_preview/augmentation_grid.png` | exists |
| MD | 6.4 Augmentation in spectrum space: rotation 86.51%, +0.88 [+0.02, +1.75]; mixup and gamma + noise no gain | 04 §6; ADR-small-centred-rotation-augmentation | write |
| DIA | **D2 Phase retrieval and source-domain augmentation**: spectrum → HIO retrieval (support 22×22, non-negativity) → digit → distort (affine + elastic) → redraw at 3× → forward model → new spectrum | `src/p1/phase.py`, `src/p1/augment.py` | draw |
| IMG | **F6.4 Recovered digits by class** (a = 0, b = 2 … k = 9; junk = 1) | `data_preview/sources_by_class.png` | exists |
| MD | 6.5 The images are spectra of handwritten digits: round-trip RMS 0.0026 median vs 0.13 between images; controls fail (0.0169, 0.0523); f/k = 6/9; hidden 1s | 05 §2; `phase-retrieval-controls.json` | write |
| IMG | **F6.5 Source-domain augmentation examples** | `data_preview/source_augmentation_grid.png` | exists |
| TAB | **T6.2 Source-augmentation pilots** (seed 19, six settings) | 05 §3.1 | port, hidden |
| EV | **T6.3 Three regimes × three seeds** (none / rotation / source), all and non-junk, plus paired differences | `runs.jsonl`; 05 §3.2 | port (short cell) |
| FIG | **F6.6 Learning curves**, mean of three seeds per regime: training accuracy, validation accuracy, validation loss | `runs/*/history.json` (needs a snapshot) | port |
| MD | 6.6 Source-domain augmentation: 87.30% (3 seeds), +0.79 [−0.10, +1.67] over rotation (interval includes zero: say so); 3-fold CV source − rotation +0.76 [+0.04, +1.47], every fold up (the only interval that clears seed noise; it confirmed, not made, the choice); non-junk errors 251 → 199 → 164 | 05 §3; `source-augmentation-cv.jsonl` | write |
| TAB | **T6.4 Ensembles, specialists, distillation, test-time views** on both bases (correct, acc, params, CPU ms with its procedure) | 05 §1, §4; results JSONs | port, hidden |
| MD | 6.7 Combining models: at most a few tenths for ×3 cost; specialist no longer helps on the new base | 05 §1, §4 findings | write |
| FIG | **F6.7 Width with source augmentation** (8 / 16 / 32 / 48) | 05 §4 | port |
| MD | 6.8 Final selection: why width 32, one model, seed 19 (fixed, not picked); rejected alternatives | ADR-final-model-source-aug-cnn-w32 | write |

## 7. Evaluation and error analysis (3.5 p)

| Block | Content | Source | Status |
|---|---|---|---|
| EV | **T7.1 Validation results of the final model**: all 87.47%, non-junk 95.93%, junk 14.7%, ceiling; 3-seed mean | `final_model.json`, `runs.jsonl` | new (short cell) |
| EV | **T7.2 Hold-out test, scored once**: 3,918 / 4,500 = 87.07%, Wilson [86.05, 88.02]; non-junk 95.39%; read from the result file only | `final-model-holdout-result.json`; 05 §6 | port |
| MD | 7.1 Protocol: plan registered and hashed before scoring; report-only | ADR-final-model-holdout-protocol | write |
| FIG | **F7.1 Confusion matrix (non-junk) and per-class recall**, validation and test side by side | 05 §6; hold-out JSON | port |
| FIG | **F7.2 Misclassified examples**: f↔k (6/9) pairs with their recovered digits, hidden 1s, other errors | `runs/<final>/val_pred.npy`, `cache/` sources (needs a snapshot) | new |
| MD | 7.2 Error budget: 164 non-junk errors; f→k 31, k→f 24; hidden 1s 22 of 23; what remains fixable | 05 §6; journey §5.6 | write |
| FIG | **F7.3 Robustness to handwriting shift** | 05 §5 | port |
| MD | 7.3 Robustness: junk share, handwriting shift, pixel noise | 05 §5 findings | write |
| EV | **T7.3 Inference time**: hardware, threads, batch size, warm-up, repeats; one image, batch 128, all 4,500 images; GPU (RTX A6000), CPU 12 threads, CPU 1 thread | `src/p1/measure.py` docstring; 2026-11-24 measurements (need saving to a results JSON) | new |
| MD | 7.4 Efficiency: 157,609 parameters, 28.6 M MACs, 0.71 MB; fewer MACs need not mean faster on CPU (separable); training cost of Cell 1 (573.5 s on one GPU, about 9 h on CPU) | `final_model.json`; 03 §1; 05 §6 note | write |

## 8. Reflection and reproducibility (2 p)

| Block | Content | Source | Status |
|---|---|---|---|
| MD | 8.1 Limitations: augmentation setting picked on validation from six pilots (CV is the cautious figure); one split; junk and hidden-1 ceiling; 6/9 is an information limit; Cell 1 is slow on CPU; training commit recorded dirty, covered by the Cell 1 equivalence check | journey §9; `final_model.json` | write |
| MD | 8.2 Possible improvements: drop hidden 1s from training; keep a share of original spectra; train on train + validation; [GAP head with source augmentation] | journey §9 | write |
| MD | 8.3 Key insights: data before architecture; augment in the domain that made the data; measure cost the way it is ranked | journey §0 | write |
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
| F5.1 | Epoch pilot | FIG | port (optional) |
| F6.1 | Accuracy against parameters and CPU time | FIG | new |
| F6.2 | Ablation forest plot | FIG | new |
| F6.3 | Spectrum rotation grid | IMG | exists |
| F6.4 | Recovered digits by class | IMG | exists |
| F6.5 | Source-domain augmentation grid | IMG | exists |
| F6.6 | Learning curves, three regimes | FIG | port |
| F6.7 | Width curve with source augmentation | FIG | port |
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
| T7.1 | Final model on validation | EV | new |
| T7.2 | Hold-out test | EV | port |
| T7.3 | Inference time | EV | new |
| T8.1 | Reproduction record | TAB | new |
| T8.2 | Environment versions | EV | new |

## Data the report notebook needs outside git

`runs/` and `cache/` are git-ignored and exist only in the main checkout. Proposed snapshot into `results/report/`:
the `history.json` of the nine three-regime runs (F6.6), `val_pred.npy` of the final run (F7.2), the recovered digits
of the validation images shown in F7.2, and the 2026-11-24 timing measurements (T7.3).

## Open decisions

1. Run the junk-cleaning ablation on the CNN (and dropout / weight decay)? The rubric names it; all 210 runs use
   threshold 0.5.
2. Course wording for the AI-use disclosure (§9.4).
3. Snapshot the git-ignored run files into `results/report/`?
4. Phase-retrieval finding in §6.5 (order found) or §2.7 (data section)?
5. GAP head vs Flatten: explain, or test with source augmentation?
6. One timing procedure to quote throughout (batch, threads), with the others labelled.

## Numbers to keep consistent

- 87.07% is both the hold-out score and the validation score of the rotation ensemble with ±5° views (3,918 each).
  Label every use.
- CPU time for 4,500 images: 607 ms (64 threads, batch 1,024, manifest) vs 534 ms (12 threads, batch 128).
- GPU time: 37 ms (manifest) vs 30–37 ms (2026-11-24); journey §6 says ~45 ms.
- Ensemble CPU cost: ~×2 (source ensemble, ADR) vs ×2.8 (rotation ensemble, 05 §1).
- Junk accuracy: 14.7% (final model, validation), 11.2% (hold-out); journey says ~13%.
- Ceiling: 90.7% (validation), ≈ 90.3% (with hidden 1s), 91.2% (hold-out, junk share 9.9%).
- Notebook 05 §1 and §4: the column "CPU ms (batch 128)" is the time for all 4,500 images. Fix later.
