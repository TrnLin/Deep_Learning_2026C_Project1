Validation accuracy on all images, mean ± sd over seeds 19–21 at the 100-epoch protocol; paired differences in
points with 95% t-intervals.

| # | Finding | Evidence | Implication |
|---|---|---|---|
| 1 | **Keeping the resolution gives no accuracy gain** | Dilated minus pooled, same parameters: −0.01 [−0.46, +0.43] with the Flatten head (84.53% ± 0.33 vs 84.55%), +0.01 [−0.38, +0.40] with GAP (84.75% ± 0.05 vs 84.74%); pooled −0.00 [−0.16, +0.16], 3 of 6 pairs positive. At the earlier 60-epoch budget the pooled difference was +0.27 [−0.02, +0.56]; with 100 epochs the pooled twins gained (+0.25, +0.10) and the dilated models did not (−0.13, −0.07) | The 60-epoch hint of a gain was not robust. Pooling after each stage does not lose information this data needs |
| 2 | **Dilated GAP ties with its pooled twin** | 84.75% vs 84.74% for `cnn_base` GAP with the same 35,609 parameters; −0.19 [−1.18, +0.80] against width 24 (92k). It sits on the parameter frontier by 0.01 points only | No reason to prefer it over the pooled GAP model, which is 3.6× faster on CPU |
| 3 | **No consistent effect on `f` and `k`** | Recall of `f` +0.8 (Flatten) and +0.5 (GAP) points, `k` −0.2 and +0.7; `f`↔`k` confusions per run 75–86 dilated vs 75–84 pooled. The +1.5-point `k` gain seen at 60 epochs does not repeat | Finer position information does not separate the hardest pair |
| 4 | **Lower validation loss without higher accuracy** | Last-epoch training accuracy 99.9% (Flatten) and 98.2% (GAP) vs 99.97% and 99.8% for the pooled twins; validation loss 0.826 vs 0.911 and 0.545 vs 0.775 | Dilated models end less over-confident on the images they get wrong, but they get the same share wrong |
| 5 | **On CPU it is 3.6× slower than C1, far beyond its ×1.49 MACs** | 1,041 ms for 4,500 images vs 289 ms, slower than width 32 (600 ms). One layer with the same MACs: rate 2 and 4 take 3.1–4.0× the time of rate 1 (varies between executions). On GPU the cost is ×1.5 (33 vs 22 ms) | TensorFlow computes each dilated layer by rearranging the input into sub-images and back (`SpaceToBatchND` / `BatchToSpaceND`), two extra memory passes that the memory-bound CPU pays for most. With no accuracy gain to offset it, `cnn_dilated` is dominated |

**Conclusion.** Dilation is a dead end for this task under our protocol: no accuracy gain at 100 epochs, and a large
CPU cost from how TensorFlow implements it. A cheaper implementation is not worth pursuing.
