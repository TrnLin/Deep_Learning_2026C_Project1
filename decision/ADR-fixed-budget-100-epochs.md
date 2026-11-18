---
status: Accepted
date: 2026-11-17
areas: [training, evaluation]
---

# ADR — Every neural model trains for a fixed 100-epoch cosine budget, 3 seeds each

Context: the 60-epoch budget rested on a one-seed pilot of two models, where 100 epochs gained +0.42 (C1)
and +0.18 points (width 32): within seed noise, but too thin to rule out that 60 epochs under-trains some.
Decision: every neural experiment and the final model train for exactly 100 epochs, the learning rate
decaying from 1e-3 to 0 along a cosine, keeping the final weights (`p1.runner.PROTOCOL`). Validation only
measures; seeds 19, 20, 21; mean ± sd, compared paired by seed. All tier-1 and tier-2 configurations are
re-run; the 60-epoch runs stay in the log as the previous protocol and are not mixed with the new ones.
Why: the longest budget tested removes the under-training doubt for every model at once, for about 65% more
training time (about 2 h for the 54 runs on two GPUs), and measures the 60 → 100 change with 3 seeds.
Rejected: keeping 60 (one-seed evidence only); 100 for finalists only (screening and final training would
use different budgets); more than 100 (no evidence it is needed, and the cost doubles again).
