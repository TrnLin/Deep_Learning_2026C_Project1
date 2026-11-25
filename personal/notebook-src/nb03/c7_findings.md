Validation accuracy on all images, mean ± sd over seeds 19–21 at the 100-epoch protocol; paired differences in
points with 95% t-intervals. Same recipe as every other model (AdamW, cosine decay, dropout 0.3, no augmentation);
the book trains its mini-Xception with augmentation, so these results are for our protocol.

| # | Finding | Evidence | Implication |
|---|---|---|---|
| 1 | **The mini-Xception is less accurate than the separable models it extends** | Width 32: 83.44% ± 0.42 vs `cnn_sep` width 32 83.76% (same widths 32/64/128): −0.31 [−0.79, +0.17], all 3 seeds negative, for ×1.35 the parameters. Width 16: 82.70% ± 0.16 vs `cnn_sep` 83.55%: −0.84 [−1.01, −0.68]. Pooled over both widths: −0.58 [−0.91, −0.24] (6 pairs) | Residual blocks do not win back what separable convolutions lost in §1; at these sizes they lose a little more |
| 2 | **It is below the regular models of its size** | Width 32 vs C1 (44k): −1.10 [−2.52, +0.32]; vs `cnn_base` GAP (35.6k): −1.30 [−2.65, +0.06]; vs width 32 (158k): −1.87 [−3.58, −0.17]. Width 16 vs regular width 8 (13.5k): −0.71 [−1.38, −0.04]. All 12 seed pairs negative; pooled against the closest regular model (GAP, width 8): −1.00 [−1.53, −0.48] | On accuracy per parameter, the plan's question for C7, it is worse than plain convolutions at both sizes |
| 3 | **Width 32 memorises the training set most of all models so far** | 100% training accuracy, training loss 0.000, final validation loss 1.462 against 0.90 for `cnn_sep` width 32, 0.91 for C1 and 1.05 for ResNet-14: the highest of any model so far (MLP 1.36). Width 16 fits about as much as regular width 8 (97.7% training accuracy for both, validation loss 0.741 vs 0.676) but generalises worse | As in §3: the extra separable convolution per stage and the shortcuts buy capacity that goes into fitting, not into accuracy |
| 4 | **More errors, including on `f` and `k`** | Non-junk errors per run: 332 (width 32) vs 320 for `cnn_sep` width 32 and 291 for C1; 366 (width 16) vs 335 for `cnn_sep` and 336 for width 8. `f`↔`k` confusions 90–91 per run, the most in the §5 tables (73–88 for the others) | No help on the hardest pair |
| 5 | **It is the slowest own CNN on CPU** | 1,053 ms for 4,500 images at width 32 (C1 289, ×3.64; width 32 600) with C1's MACs (6.98 M vs 7.23 M); width 16 533 ms against 148 ms for regular width 8 (×3.59). Stage 1 alone takes 190–215 ms per 1,024 images against about 50 ms for C1 and 105–115 ms for `cnn_sep` width 32 (cut timings, ranges over executions): the 32-channel separable convolutions, BatchNorm/ReLU passes, the 3×3 pooling and the shortcut all work at 32×32. GPU: 58 vs 22 ms | Same lesson as §1: at these sizes CPU time follows the number of full-resolution passes over memory, not MACs |
| 6 | **On neither frontier** | Dominated by parameters (width 32 by `cnn_sep` width 32 and `cnn_base` GAP, width 16 by `cnn_sep` GAP and regular width 8) and by CPU time (width 16 by `cnn_half` GAP width 8, 83.13% in 66 ms; width 32 by `cnn_half`, 83.68% in 147 ms). The frontiers of §3 are unchanged | Not a submission candidate |

**Conclusion.** The §3 expectation holds: combining separable and residual blocks, the book's reference design,
does not change the picture. C7 scores below `cnn_sep` and below the regular models of the same size, overfits the most at
width 32, and is the slowest own CNN on CPU. Untested here: the book's other differences (augmentation, dropout 0.5,
5×5 stem); augmentation in particular belongs to the planned training-setting ablations, not to an architecture
comparison under the shared protocol. Tier 2's own-CNN result stands: plain convolutions give the best accuracy and the best accuracy per
millisecond; separable ones hold only the smallest end of the parameter frontier (`cnn_sep`, `cnn_sep` GAP), and C7
does not join them there.
