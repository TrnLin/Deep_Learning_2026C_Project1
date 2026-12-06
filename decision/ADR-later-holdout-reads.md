---
status: Accepted
date: 2026-12-01
areas: [evaluation]
---

# ADR — Two later reads of the hold-out part, reported but not submitted

Context: after B2's score (87.69%, ADR-b2-holdout-protocol) the test part had been read twice. On 2026-12-01 the user
explicitly asked for two more reads, for experiments built on B2 that were never meant to change the submitted file.
Decision: allow exactly two report-only reads. (3) The frozen grid reader, 08:11 UTC: 3,996 / 4,500 = 88.80%
(`results/grid-reader-holdout.json`, no separate plan). (4) B2 seed 19 + the grid reader's f/k orientation step,
10:21 UTC, under a plan that pins every input by sha256 and a write-once result
(`results/b2-grid-orientation-holdout-plan.json`, `-result.json`, `scripts/research/score_b2_grid_orientation_holdout.py`):
3,971 / 4,500 = 88.24%, +25 images over B2 in the same pass. The test part has now been read four times.
Why: both were asked for as reported evidence only. B2 was read before them and the submitted file did not change,
so its 87.69% stays unbiased; the report discloses all four reads (Sections 7.2, 8.1, 8.2).
Rejected: submitting the step (19,698 fitted values: 18,673 template + 1,025 junk gate; 179,007 in total; NumPy/SciPy at prediction); leaving
the two reads out of the report (the hold-out history must be complete).
