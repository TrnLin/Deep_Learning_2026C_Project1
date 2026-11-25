# Literature search: classifying digits from Fourier magnitude (phase lost)

Scope: 9-class, 32×32 `minmax(log1p|fftshift(fft2(s))|)` inputs, Keras/TF, efficiency counts at inference.
"Verified" means I found the paper's own page (arXiv/CVF/PMLR/NeurIPS) and its title. Numbers come from the abstract, the poster or the indexed text. I did **not** read full PDFs. Anything I could not confirm is marked *unverified*.

---

## 1. Classification directly from Fourier magnitude / phaseless data

**Ben-Shaul & Dekel (2021), "Sparsity-Probe: Analysis tool for Deep Learning Models", arXiv:2105.06849.** A case study trains on MNIST *Fourier magnitudes*. They report that a standard CNN "completely fails", while a fully connected net learns non-spatial features and works. I could not extract the accuracy numbers (Fig. 8), so those are *unverified*.
*What to try:* nothing to copy, because our CNN already works. Their failure probably came from unshifted, unlogged spectra. Take it as a warning against giving up fftshift, the log or the centring. It also gives some support for a small dense layer on the low-|k| centre crop.

**Agarwal et al. (2025), "Direct Image Classification from Fourier Ptychographic Microscopy Measurements without Reconstruction", arXiv:2505.05054.** ResNet18 on stacked raw Fourier-space measurements of MNIST/CIFAR10/Imagenette. It beats one band-limited image by up to 12%. A proper reconstruction still scores *slightly higher* than direct classification.
*What to try:* confirms the "reconstruction is an upper bound" intuition. That is the motivation to *transfer* reconstruction knowledge at training time (§2, §3) rather than run reconstruction at test time.

**Borhani, Kakkava, Moser & Psaltis (2018), "Learning to see through multimode fibers", Optica 5(8):960, DOI 10.1364/OPTICA.5.000960 (also arXiv:1805.05614).** Classifies MNIST-type digits from speckle intensity (phase lost). Press coverage and the search snippet say accuracy *improved when the net was trained to reconstruct first, then classify*. I did not see the exact numbers: *unverified*.
*What to try:* direct evidence for "reconstruction as an auxiliary or intermediate task". We get it at zero inference cost by dropping the decoder (§3).

**Zimmermann et al. (2019), "Deep neural networks for classifying complex features in diffraction images", Phys. Rev. E 99:063309, arXiv:1903.02779.** A ResNet on coherent-diffraction patterns, with a *logarithmic activation* to handle the dynamic range. It clearly beats earlier hand-crafted methods.
*What to try:* we already apply log1p. A learnable log/gamma on the input (one parameter) is a trivial ablation.

**Liu et al. (2018), "An Intriguing Failing of CNNs and the CoordConv Solution", NeurIPS, arXiv:1807.03247.** Adding (i, j) coordinate channels fixes CNNs' poor handling of absolute position.
*What to try:* in a spectrum, *position means spatial frequency*, so absolute position carries meaning there. Add 2–3 constant channels: kx, ky and |k|. That adds only about 9·C₁ parameters and almost no time.

**Esteves et al. (2018), "Polar Transformer Networks", ICLR, arXiv:1709.01889**, and **CyCNN (2020), arXiv:2007.10588.** Log-polar resampling turns rotation and scale into translations. State of the art on rotated MNIST.
*What to try:* low priority. The spectrum's centre is fixed (DC), so a polar resample is easy. But we *don't* want rotation invariance (6/9, and 2/5/7 orientation). It might only help as an extra input channel.

**Autocorrelation input (no paper found).** I found no paper that classifies from the autocorrelation IFFT(|F|²). The nearest is Li, Xue & Tian (2018), "Deep speckle correlation", Optica, arXiv:1806.04139, which reconstructs, not classifies. Caveat: min-max scaling loses the absolute scale of log1p|F|, so we can only approximately invert it to |F|²: assume min ≈ 0, and the max is the DC term = log1p(Σs). After that the autocorrelation is a spatial-domain map of all pairwise pixel offsets.
*What to try:* a parameter-free second input channel, with one FFT at inference (about µs). Cheap to test.

## 2. Learning using privileged information / cross-modal distillation

**Lopez-Paz, Bottou, Schölkopf & Vapnik (2016), "Unifying distillation and privileged information", ICLR, arXiv:1511.03643.** Generalized distillation has three steps. (1) Train a teacher on the privileged features x*. (2) Compute soft labels σ(f_t(x*)/T). (3) Train the student on x with λ·CE(y) + (1−λ)·CE(soft). The paper shows that it helps most when the teacher's modality is much "easier".
*What to try:* train the teacher on the recovered upright digit (a small CNN, about 99% on clean digits). Train the student on the spectrum of *the same augmented digit*. Grid T ∈ {2, 4}, λ ∈ {0.3, 0.5}.

**Gupta, Hoffman & Malik (2016), "Cross Modal Distillation for Supervision Transfer", CVPR, arXiv:1507.00448.** Paired images. The student in a new modality (depth, flow) regresses the *mid-level features* of an RGB teacher.
**Hoffman, Gupta & Darrell (2016), "Learning with Side Information through Modality Hallucination", CVPR.** A "hallucination" branch on RGB learns to mimic depth-net features (L2 on a mid layer). It is used at test time, with RGB only.
**Romero et al. (2015), "FitNets: Hints for Thin Deep Nets", ICLR, arXiv:1412.6550.** Adds a regressor so a student layer can predict a teacher hidden layer.
*What to try:* spatial maps don't correspond between the digit and spectrum domains. So match the **pooled penultimate embedding**: student GAP features → 1×1/Dense adapter → MSE or cosine to the teacher embedding. The adapter is dropped at inference, so it costs nothing.

**Beyer et al. (2022), "Knowledge distillation: A good teacher is patient and consistent", CVPR, arXiv:2106.05237.** "Function matching": teacher and student must see the *same* augmented view, with aggressive augmentation and very long schedules. Precomputed (fixed) teacher outputs generalize clearly worse.
*What to try:* compute the teacher logits on the fly, on the *same* random warp whose spectrum the student sees. Train 3–5× longer than the baseline. This is the key difference from our failed self-distillation, which used the same modality and probably fixed targets.

**Lambert, Sener & Savarese (2018), "Deep Learning under Privileged Information Using Heteroscedastic Dropout", CVPR, arXiv:1805.11614.** The privileged input sets the dropout variance. The gains are mainly in sample efficiency when data is small.
*What to try:* optional and more complex. Only if distillation helps.

**Furlanello et al. (2018), "Born-Again Neural Networks", ICML, arXiv:1805.04770.** A same-architecture student beats its teacher (CIFAR-10 3.5% error).
*What to try:* we already saw about 0 gain from self-distillation. Skip, unless it is combined with the cross-modal teacher.

## 3. Learned (one-shot) phase retrieval and reconstruction-as-auxiliary

**Uelwer, Hoffmann & Harmeling (2021), "Non-Iterative Phase Retrieval With Cascaded Neural Networks", ICANN, arXiv:2106.10195.** Cascaded MLPs map MNIST Fourier magnitude to an image in one shot. Poster numbers on MNIST: MSE about 0.0126 and SSIM 0.87 (CPR-FS), against HIO at MSE 0.044 and SSIM 0.57.
**Uelwer, Oberstraß & Harmeling (2020), "Phase Retrieval using Conditional GANs", ICPR, arXiv:1912.04981.** Poster, MNIST: PRCGAN* MSE 0.0010 / SSIM 0.99 with test-time optimisation; plain PRCGAN SSIM 0.84. Follow-up: Uelwer et al. (2023), JMLR 24, "Learning Conditional Generative Models for Phase Retrieval".
**Metzler et al. (2018), "prDeep: Robust Phase Retrieval with a Flexible Deep Network", ICML, arXiv:1803.00212.** A CNN denoiser inside RED is robust to noise but iterative, so it is too slow at inference for us.
**Tayal et al. (2020), "Inverse Problems, Deep Learning, and Symmetry Breaking", arXiv:2003.09077**, and **Zhang, Wan, Zhuang & Sun (2024), "What is Wrong with End-to-End Learning for Phase Retrieval?", arXiv:2403.15448.** Fourier magnitude is unchanged by translation and by conjugate flip (180° rotation). Regressing the raw target makes the net average the twins into blur. The fix is to break the symmetry in the targets: canonicalise them, or use a twin-invariant loss.
*What to try:* these show that a small network *can* one-shot invert 28×28 MNIST magnitudes well. No paper I found compared "reconstruct, then classify" against "classify directly" on Fourier-magnitude MNIST, so that is an open question. Our cheapest form is an **auxiliary decoder** from the CNN's bottleneck to the *centroid-centred* digit, with loss min(‖ŝ−s‖², ‖ŝ−rot180(s)‖²). It is trained jointly and dropped at inference. **Zhang, Lee & Lee (2016), "Augmenting Supervised Neural Networks with Unsupervised Objectives", ICML, arXiv:1606.06582**, and **"Supervised autoencoders" (NeurIPS 2018; authors Le, Patterson & White from memory)** report that an added reconstruction loss never hurt and sometimes helped.

## 4. 6-vs-9 under 180° ambiguity

None of the papers I found reports a number for "upright vs. upside-down digit". What exists: **CyCNN (arXiv:2007.10588)** merges 6 and 9 into one class. **Zhou et al. (2017), "Oriented Response Networks", arXiv:1701.01833** notes that CNN features are 180°-symmetric and "can barely tell" an upside-down 6 from a 9. A rotated-MNIST evaluation tool, **NERO (arXiv:2305.19889)**, shows a 6/9 swap at about 170°. Together these say the 6/9 split must come from *asymmetric stroke details* (loop thickness, tail curvature, slant). Only the conditional distribution p(upright | shape) can resolve it.
*What to try:* (a) the teacher/decoder signals above force the student to encode orientation-dependent shape cues. (b) Check that our augmentation doesn't create the twin: rotations kept within ±~30°, no flips. (c) **TTA can't help**: the spectrum of rot180(s) equals that of s, and flips or transposes don't preserve the label.

## 5. Cheap training-only tricks (noisy labels, small data)

**Foret et al. (2021), "Sharpness-Aware Minimization", ICLR, arXiv:2010.01412.** On CIFAR-10 with 20% / 40% label noise, SAM (+bootstrap) gets 95.4 / 94.2% clean test accuracy. It beats most noise-specific methods; GCE in the same table gets 89.7 / 87.6. The default ρ is 0.05–0.1.
*What to try:* a SAM wrapper around Adam/SGD in a custom `train_step`. It costs 2× training time and nothing at inference.

**Izmailov et al. (2018), "Averaging Weights Leads to Wider Optima", UAI, arXiv:1803.05407.** SWA gives flatter minima at about zero cost. *What to try:* in Keras 3, `keras.optimizers.*(use_ema=True)`, or SWA over the last 25% of epochs, then recompute BatchNorm statistics.

**Zhang & Sabuncu (2018), "Generalized Cross Entropy", NeurIPS, arXiv:1805.07836. Han et al. (2018), "Co-teaching", NeurIPS, arXiv:1804.06872** (small-loss selection). Wang et al. (2019), "Symmetric Cross Entropy" — I could not confirm the venue: *unverified*.
*What to try:* our noise is about 10% random labels confined to the digit "1", and we can detect it. Simply **dropping the detected junk from the loss**, or giving those samples a uniform soft target, is cleaner than a robust loss. Use GCE (q = 0.7) only if detection is imperfect. On test, junk items are about 1/9 correct whatever we do.

---

## Ranked cheap-at-inference ideas

1. **Cross-modal generalized distillation with function matching** (Lopez-Paz 2016; Beyer 2022; Gupta 2016). The teacher is a CNN on the recovered digit. The student sees the *same augmented sample's* spectrum. On-the-fly teacher logits, T ≈ 2–4, plus embedding-matching through a throw-away adapter. It is the only "new information" lever we haven't used: the teacher sees phase. Zero inference cost.
2. **Auxiliary twin-invariant reconstruction decoder** (Uelwer 2021 shows feasibility; Tayal/Zhang show the twin-min loss is needed; Borhani reports reconstruct-then-classify beats direct). Decoder dropped at inference, so zero inference cost. It can be combined with idea 1.
3. **SAM (+EMA/SWA)** (Foret 2021; Izmailov 2018). Strong evidence on noisy-label small data. Zero inference cost, about 2× training cost.
4. **Exclude or soften the detected junk labels**, and only fall back to GCE or co-teaching if detection is imperfect. It cleans the gradient signal for free.
5. **Coordinate / |k| channels (CoordConv)**: position equals frequency in a spectrum. Costs tens of parameters.
6. **Exploit Hermitian symmetry for efficiency** (my inference, not from a paper): |F(k)| = |F(−k)|, so a 32×17 half-plane crop holds all the information. That cuts conv FLOPs and latency by about 45% at no accuracy cost in theory. Verify empirically.
7. **Autocorrelation as a second input channel**: parameter-free, with one FFT. It is speculative because no paper backs it, and the min-max inversion is only approximate.
8. **Longer training with teacher-consistent heavy warps** (Beyer 2022): already part of idea 1. Don't spend time on TTA (it gives nothing here) or log-polar/rotation-equivariant nets (they hurt 6/9).
