Validation accuracy on all images, mean ± sd over seeds 19–21 at the 100-epoch protocol; paired differences in
points with 95% t-intervals. One fine-tuning recipe was tested (20 frozen epochs, then all layers but BatchNorm
from 1e-4, no augmentation); other recipes could do better, so the fine-tuned numbers are a measured point, not
the limit of the approach.

| # | Finding | Evidence | Implication |
|---|---|---|---|
| 1 | **Frozen ImageNet features are poor for these spectra** | 62.92% ± 0.08, far below every own model, the MLP on raw pixels (75.56%; paired −12.64 [−13.44, −11.85]) and the SVM baseline (78.4%). The head under-fits: training accuracy 66.9% after 100 epochs, 66.0% already at epoch 20. Recall of `e` 53%, `f` 59%, `b` 62% | Features tuned to edges and textures of photographs do not separate log-magnitude spectra linearly. Feature extraction alone is not an option |
| 2 | **Fine-tuning recovers most of it** | 81.33% ± 0.33: +18.41 [+17.39, +19.43] over frozen, all 3 seeds +18.0 to +18.8. Validation accuracy jumps from 61.2% to 70.4% in the first epoch after unfreezing | The backbone's structure is usable once its weights adapt; it is the features that do not transfer |
| 3 | **…but stays below every own CNN** | −3.99 [−4.81, −3.17] vs plain width 32 (85.32%), −3.22 [−3.99, −2.46] vs C1, −2.09 [−2.81, −1.37] vs plain width 8 (13.5k parameters). Non-junk recall lower than C1's in all 9 classes; 419 non-junk errors per run vs 291 for C1, `f`↔`k` 91 vs 81 | The pretrained model loses to a 13.5k-parameter CNN trained from scratch. A small ImageNet backbone does not pay off here (larger ones: §7) |
| 4 | **It over-fits the most** | Training accuracy 99.99%; validation loss lowest at epoch 29 (0.630) and 1.543 at the end, while validation accuracy still rises slowly (81.4%). Plain width 32 ends at validation loss 0.995 | 920k trainable parameters against 18,785 training images: capacity goes into memorising. Fine-tuning would need the regularisation planned in the training-setting ablations (augmentation is restricted here, `ADR-no-geometric-augmentation`) |
| 5 | **It is the most expensive model by far** | 944,313 parameters stored (×21 C1, ×6 width 32), 10.5 M MACs (×1.45 C1), CPU 2,282 ms for 4,500 images (×7.9 C1, ×3.8 width 32), GPU 145 ms vs 22 ms for C1. Training: 5.4 s per fine-tuning epoch vs 1.5 s frozen | On both frontiers it is dominated by every plain CNN. The frozen model's 5,193 *trainable* parameters do not make it small: it stores and runs the full backbone |
| 6 | **Untested reasons** | The input is a 32×32 grey spectrum upsampled ×3 (no new information) into a network built for 224×224 colour photographs; BatchNorm keeps ImageNet statistics on a very different input distribution; one learning rate and one unfreezing point were tried | Candidates if pretraining is revisited: BatchNorm statistics re-estimated on spectra, a lower fine-tuning rate, a randomly initialised MobileNetV3 as the control that isolates the value of the ImageNet weights |

**Conclusion.** MobileNetV3-Small's ImageNet features do not transfer to these spectra: frozen they are worse than
raw pixels, and full fine-tuning, at 21× C1's size and 8× its CPU time, ends 2–4 points below the own CNNs.
P2 (EfficientNet-B0, 4.0 M) and P3 (ResNet50, 23.6 M) are larger and slower, so they would have to gain about 4 points
on P1 to match plain width 32; §7 shows that ResNet50 does.
