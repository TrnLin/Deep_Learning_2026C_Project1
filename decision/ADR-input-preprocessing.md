---
status: Accepted
date: 2026-11-16
areas: [data, model]
---

# ADR — Use the given [0, 1] pixel values; no per-image standardisation

Context: every image is a centred log-magnitude spectrum already min-max scaled to exactly [0, 1]
(EDA §1.2, §2.4).
Decision: feed the values as they are. No extra log transform, no per-image standardisation, no cropping
(row 0 and column 0 are a normal part of the spectrum, §2.3). One global standardisation fitted on the
training split is allowed only as an ablation.
Why: a log scaling is already applied. Per-image brightness and contrast carry class information
(intensity statistics alone reach 41.9% vs an 11.6% floor, §4.3), and per-image standardisation would
erase it.
Rejected: per-image standardisation (removes a real cue); another log transform (double compression);
cropping the edges (removes valid frequencies).
