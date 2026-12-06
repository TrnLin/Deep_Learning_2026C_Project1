---
status: Superseded by ADR-hand-written-cell1-custom-layer # B2 needs a custom layer; Cell 1 is now hand-written and checked
date: 2026-11-16
areas: [model, training, evaluation]
---

# ADR — Shared `src/p1` package; notebooks call it; Cell 1 is exported from it

Context: many experiments are planned (CNN variants, pretrained backbones, classical baselines,
ablations), but the reduced notebook may only use code pasted into its cells.
Decision: data, junk detection, models (a registry), training, measurement and the runner live in
`src/p1/`. Notebooks import it; each run appends one row to a JSONL results log. Every model takes
(N, 32, 32) float32 in [0, 1] and outputs 9 probabilities in `CLASSES` order, with any input adaptation
inside the model and built-in Keras layers only. Final-path code avoids notebook globals and is inlined
into Cell 1 by an export step; the report notebook shows the key code itself.
Why: every run then shares one split, one set of junk flags and one measurement method, so comparisons
are fair and repeatable, and one `predict_fn` serves every model.
Rejected: code only in notebook cells (copy-paste drift across dozens of runs); MLflow or similar
trackers (an extra install for what a JSONL file does).
