---
status: Accepted
date: 2026-12-01
areas: [model, training, evaluation]
---

# ADR — Final model: NeuroHIO B2 (Guesser, Fixer, Reader), Reader fine-tuned, seed 19

Context: after the width-32 CNN was frozen, research found a model that rebuilds the digit inside the network.
It needs one custom layer, so the author asked the lecturer, who agreed that it may be submitted.
Decision: submit `exports/second_proposal_model/second_proposal_model.keras` as `s4043097_project1_model.keras`:
Guesser (51,582 weights), 0-weight HIO + ER Fixer, Reader (107,727), 159,309 trainable in total, seed 19. Trained in
100 + 100 epochs with soft labels from two teacher networks, then a 12-epoch Reader fine-tune on Fixer output.
Cells 1 and 2 of the reduced notebook define the custom layer inline; Cell 1 trains this configuration (27 min).
Why: 88.01% validation over seeds 19–21 against 87.30% for the CNN (+0.72 [+0.21, +1.23]) with 1.1% more
parameters, and efficiency is ranked mainly by parameters. Hold-out: 87.69% against 87.07% (ADR-b2-holdout-protocol).
Cost accepted: 0.83 s against 0.05 s for 4,500 images on GPU, about 20 s on CPU; labels change with device and
batch size (batch 1,024 is fixed); it is weaker than the CNN under strong noise (85.3% against 93.3% at σ 0.05).
Rejected: the CNN (lower accuracy at the same size); the width-32 source CNN (+1.07, but 206 s for 4,500 images);
B2 before the fine-tune (same accuracy, less robust); the 224,853-weight B2 (no gain); a 3-seed ensemble (3× weights).
