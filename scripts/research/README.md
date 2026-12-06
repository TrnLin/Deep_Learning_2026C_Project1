# Research scripts

Scripts from the B2 research phase (26 November to 1 December 2026), kept as they were run. They trained the
submitted model's stages 1 and 2 and the controls in report Table T6.3. The reduced notebook's Cell 1 is the clean
re-implementation of the final recipe; these files are the record of what actually produced the logged runs.

Run them from the repository root with `PYTHONPATH=src:scripts/research`. They read the git-ignored `cache/` folder
(the offline phase-retrieval digits, `cache/privileged_teachers/` and `cache/fast_init/`), which the scripts below
rebuild from `student_dataset.npz`. None of them reads the hold-out test part, except the scorer named last.

## What produced the submitted model

| Step | Script | Output |
|---|---|---|
| Two teachers (`oracle_cnn_swish_s19`, `oracle_seresnet_s20`), 160 epochs, training part only | `phase1_oracle_and_data.py` | `cache/privileged_teachers/` |
| Guesser 100 epochs, then Reader 100 epochs (`b2_nhio_153k_100ep`, seeds 19 to 21), and the other rows of Table T6.3 | `eval_100ep_fair.py` (uses `architectures.py`, `neuro_physics_hio.py`, `phase4_neural_pr.py`, `phase4b_fast_init.py`, `phase1_recipe_ablations.py`) | `runs/research/fair100_*`, `results/research_100ep_fair.jsonl` |
| Paired summary with 95% intervals | `summarize_100ep_fair.py` | `results/research_100ep_fair_summary.json` |
| Rebuild without the Reader's reshape round trip | `clean_b2_reshape.py` | weights unchanged |
| 12-epoch Reader fine-tune | `train_b2_measured_reader.py` | `exports/second_proposal_model/` |

## Other experiments

| Script | Output |
|---|---|
| `eval_3fold_cv_research.py` | `results/research_3fold_cv.jsonl` |
| `eval_learnable_phys.py` | `results/research_learnable_phys.jsonl` |
| `eval_shift_robustness_research.py`, `train_noise_robust.py` | shift-robustness checks of research models |
| `phase4c_compact_init_and_raar.py`, `phase4d_dedicated_init.py` | Guesser variants and HIO/RAAR speed tests |
| `phase5_lupi_distill.py` | distillation from the teachers (LUPI) |
| `run_arch_suite.py`, `compile_summary_and_charts.py` | architecture sweep and its summary |
| `b2_finetune_options.py`, `eval_b2_finetune_options.py`, `summarize_b2_finetune_options.py`, `probe_b2_*.py` | the nine fine-tune options (`results/b2-finetune-options.json`) |
| `audit_b2_run_logs.py` | re-scores the logged B2 runs (`results/b2-run-log-audit.json`) |
| `b2_grid_orientation.py` | f/k orientation step on validation (`results/b2-grid-orientation.json`) |
| `score_b2_grid_orientation_holdout.py` | the one pre-registered hold-out read of that step (`decision/ADR-later-holdout-reads.md`) |

`b2_grid_orientation.py` and `score_b2_grid_orientation_holdout.py` import the grid reader (`exports/grid_reader`,
`exports/boundary_reader`, `grid_reference_fit`, `train_grid_reader`) from a separate research worktree that is not in this repository, so they
are kept as a record and do not run from a clone; their results and the hold-out plan's sha256 pins are committed.

Some result files named in the docstrings (for example `research_phase4_pr.jsonl` or `research_arch_sweep.jsonl`)
were exploratory and are not in `results/`.
