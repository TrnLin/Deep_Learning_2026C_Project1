**Finding.** For the tier-2 models the longer budget changes nothing either: +0.03 points [−0.09, +0.15] over the 21
pairs, from −0.13 (dilated Flatten) to +0.28 (separable GAP), each within its seed spread. With tier 1 (notebook 02
§13: −0.00 [−0.12, +0.12] over 33 pairs), the 54 pairs say that 60 epochs already gave every model its accuracy.
One conclusion changed with the switch: C8's small 60-epoch gain (+0.27, likely but unproven) is gone at 100 epochs
(−0.00), so it was noise. C5 and C6 conclude the same at both budgets. A longer budget raises the validation loss
of the larger models (width 32: 0.83 → 1.00) without changing their accuracy: they become more over-confident on
the images they already get wrong.
