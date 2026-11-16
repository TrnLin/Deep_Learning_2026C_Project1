---
status: Accepted
date: 2026-11-16
areas: [data]
---

# ADR — No label cleaning beyond the junk images

Context: after removing junk, 170 non-junk images (0.63%) sit among neighbours of another class (EDA §7.4).
Decision: keep them, and apply no further relabelling or removal.
Why: where ≥ 90% of neighbours agree, only 0.48% of labels disagree (0.08% where all 15 agree), so random
label noise outside the junk is below about 0.5%. The suspects fall mostly within confusable pairs
(`g` among `d`, `f` among `k`; 74% within an orientation group), which marks hard examples, not mislabels
(§7.5). Removing them would remove the cases that define the class boundaries.
Rejected: confident-learning style removal of low-agreement images (removes hard examples, and the PCA
distances it relies on are a weak proxy for what a CNN learns).
