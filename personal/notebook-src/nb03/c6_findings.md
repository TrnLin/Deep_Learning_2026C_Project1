Validation accuracy on all images, mean ± sd over seeds 19–21 at the 100-epoch protocol; paired differences in
points with 95% t-intervals. All models use the same recipe (AdamW, cosine decay, dropout 0.3, no augmentation);
He et al. trained their CIFAR ResNets with SGD and augmentation, so these results are for our protocol, not
ResNets in general.

| # | Finding | Evidence | Implication |
|---|---|---|---|
| 1 | **The residual networks do not beat plain width 32** | ResNet-14 84.59% ± 0.35 vs width 32 85.32% ± 0.28 at similar size (175k vs 158k parameters, 26.4 vs 28.6 M MACs): −0.73 [−2.28, +0.82]. ResNet-20 84.68% ± 0.17: −0.64 [−0.96, −0.32]. All 6 pairs are negative | C6 is not the accuracy upper bound the plan expected; width 32 stays the most accurate own model |
| 2 | **More depth does not pay** | ResNet-20 minus ResNet-14: +0.10 [−1.20, +1.39] (+0.67, −0.02, −0.36 by seed) for 56% more parameters and 42% more CPU time | On this data, depth beyond 14 layers buys nothing measurable |
| 3 | **They fit the training set completely** | 100% training accuracy on the last epoch; final validation loss 1.047 (ResNet-14) and 1.024 (ResNet-20), among the highest with width 24 (1.029) and width 32 (0.995) | Extra capacity goes into memorising. If residual networks are revisited, it should be with stronger regularisation (the planned ablations), not more depth |
| 4 | **Same accuracy as models many times smaller** | ResNet-14 against C1-layout GAP (35.6k): −0.16 [−1.29, +0.98] with 4.9× the parameters and 2.5× the CPU time; against dilated GAP: −0.16 [−0.92, +0.59] | Neither residual network reaches a frontier; see the plot |
| 5 | **No help on `f` and `k`** | Recall of `f` 85.0–85.7% and `k` 85.7–87.6%, against 87.5% and 87.3% for width 32; 79–82 `f`↔`k` confusions per run vs 73 | Depth does not separate the hardest pair either |

**Where tier 2 stands.** Every own CNN between 35k and 270k parameters lands within 0.8 points (84.53–85.32%),
whatever the architecture: the remaining errors look like a property of the data (junk ceiling 90.7%, the
`f`↔`k` pair) more than of the network. Separable (§1), dilated (§2) and residual (§3) designs all failed to beat
plain convolutions. C7 (`mini_xception`) combines separable and residual blocks, so it is unlikely to change the
picture, but it is the book's reference design and cheap to run.
