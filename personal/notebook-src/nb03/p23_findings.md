Validation accuracy on all images, mean ± sd over seeds 19–21 at the 100-epoch protocol; paired differences in
points with 95% t-intervals. Same recipe as P1 (`ADR-pretrained-fine-tuning`); one recipe, no augmentation.

| # | Finding | Evidence | Implication |
|---|---|---|---|
| 1 | **Frozen features stay poor with a larger backbone** | EfficientNet-B0 frozen 66.28% ± 0.03: +3.36 [+3.13, +3.59] over frozen MobileNetV3-S, but still below the MLP on pixels (75.56%) and the SVM (78.4%). Training accuracy 68.2% | The ImageNet features do not separate these spectra whatever the backbone size; the gains below all come from fine-tuning |
| 2 | **Fine-tuning gains the same ~18 points as for P1** | EfficientNet-B0 fine-tuned minus frozen: +18.31 [+18.11, +18.51], against +18.41 for MobileNetV3-S | Unfreezing is what makes a pretrained backbone usable here |
| 3 | **Fine-tuned accuracy rises with backbone size** | MobileNetV3-S 81.33% → EfficientNet-B0 84.59% ± 0.11 (+3.27 [+2.58, +3.96]) → ResNet50 85.59% ± 0.41 (+4.26 [+2.79, +5.73] over P1; +0.99 [+0.11, +1.88] over EfficientNet-B0). All 9 seed pairs positive | P1's shortfall (§6) was the backbone, not the recipe or the input adaptation |
| 4 | **ResNet50 ties the best own CNN; EfficientNet-B0 stays just below** | ResNet50 minus plain width 32: +0.27 [−0.40, +0.94], positive for all 3 seeds (+0.11, +0.58, +0.11) but the interval includes 0. EfficientNet-B0: −0.73 [−1.15, −0.30], all 3 seeds negative. ResNet50 has the highest mean accuracy of any model so far (85.59% vs 85.32%), non-junk 94.27% vs 93.79%; non-junk recall higher than width 32's in 8 of 9 classes (not `b`); 231 non-junk errors vs 250, `f`↔`k` 67 vs 73 | First model to match width 32, but no detectable gain over it: 3 seeds cannot separate a difference of this size |
| 5 | **The same over-fitting as P1** | Training accuracy 100% (ResNet50) and 99.95% (EfficientNet-B0); validation loss lowest at epoch 25 (0.509 and 0.542, against 0.674 for width 32 at its best) and 1.529 / 1.216 at the end, while validation accuracy still creeps up | Their best validation loss is lower than width 32's, so there may be accuracy left with stronger regularisation; untested here |
| 6 | **Cost: 20× width 32's CPU time, up to 149× its parameters** | ResNet50: 23,606,153 parameters (×149 width 32), 708 M MACs (×25), CPU 12,308 ms for 4,500 images (×20.5 width 32, ×42.6 C1), GPU 808 ms (×21). EfficientNet-B0: 4,061,100 parameters (×26), 71 M MACs, CPU 11,613 ms (×19.4) | EfficientNet-B0 is almost as slow on CPU as ResNet50 for 10× fewer MACs: depthwise and squeeze-excitation layers are memory-bound, as in §1. Neither model has an efficiency case |

**Conclusion.** Transfer from ImageNet works on these spectra only with fine-tuning and only with a large backbone:
fine-tuned accuracy climbs with backbone size (81.3% → 84.6% → 85.6%), and ResNet50 is the first model to match plain
width 32 (+0.27 [−0.40, +0.94]). It does so at 149× the parameters and 20× the CPU time, so on the rubric's efficiency
criteria plain width 32 stays the better model. Untested: whether ResNet50's accuracy comes from the ImageNet weights
or from its capacity (a randomly initialised ResNet50 under the same budget would separate the two), and whether
stronger regularisation turns its low early validation loss into accuracy.
