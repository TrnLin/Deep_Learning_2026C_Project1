---
status: Accepted
date: 2026-11-16
areas: [data, evaluation]
---

# ADR — Stratified, shuffled split with recorded seeds

Context: classes are mildly unequal (`e` 3,066 to `g` 3,492; ratio 1.14). There are no exact, near,
mirrored or rotated duplicates, and no order effects in the file (EDA §1.3, §1.4, §8).
Decision: split with a stratified, shuffled split and a recorded seed. Keep a final hold-out split
untouched until the end, or use k-fold for the main comparisons. Record every seed (split, weight
initialisation, shuffling, dropout).
Why: stratification keeps class proportions in every part. With no duplicates there is nothing to keep
together, so a group-aware split is unnecessary. A hold-out split stops repeated tuning from fitting one
validation split (Chollet & Watson, 2025, ch. 5).
Rejected: a contiguous block split (needless risk, even though the file is shuffled); a group split (no
groups exist).
