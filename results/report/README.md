# Report snapshot of git-ignored run files

`runs/` and `cache/` are git-ignored. These copies let the report notebook draw F6.6 and F7.2 from files on
`main` (self-contained rule). Copied 2026-11-29 (open decision 3 in `docs/report_layout.md`). Validation part only;
the hold-out part was not read.

| File | What it is | Source |
|---|---|---|
| `history/<run_id>.json` (9) | Per-epoch `accuracy`, `loss`, `val_accuracy`, `val_loss`, `learning_rate` of the three regimes × seeds 19–21 (width 32, label smoothing 0.05, 100-epoch cosine) for F6.6 | `runs/<run_id>/history.json` |
| `final_val_pred.npy` | Predicted class index (int32, order of `p1.data.CLASSES`) for the 4,500 validation images, final run | `runs/20261120-172448_cnn_base_7abc102c/val_pred.npy`, byte-identical |
| `final_val_nonjunk_errors.npz` | The final model's 164 errors on non-junk validation images (junk score ≤ 0.5), for F7.2 | `scripts/snapshot_report_errors.py` |

Runs in `history/`:

| Regime | Seed 19 | Seed 20 | Seed 21 | Mean (`runs.jsonl`) |
|---|---|---|---|---|
| None | `20261118-102329_cnn_base_1a1719fc` | `20261118-103119_cnn_base_27329ef1` | `20261118-103911_cnn_base_30a29d1c` | 85.63% |
| Rotation ±10° | `20261119-075715_cnn_base_24742d0d` | `20261119-100421_cnn_base_94c91c2b` | `20261119-100421_cnn_base_1d863d35` | 86.51% |
| Source-domain | `20261120-172448_cnn_base_7abc102c` | `20261120-172956_cnn_base_7921e7e5` | `20261120-172956_cnn_base_3b2c2f83` | 87.30% |

The other seed-19 "none" run (`20261118-185532_cnn_base_d7885bfd`) is a SupCon run and is not used. The two source
runs for seeds 20 and 21 are not in the main checkout's `runs/`; they were copied from the `runs/` of worktree
`t3-4eb92277-7608000d24e01a35` (identical in `t3-0e61e697-b8768b80bbc62fe9`). The last `val_accuracy` of seed 21 reads
87.04% against 87.07% in `runs.jsonl` (one image): the history holds Keras' epoch-end metric, `runs.jsonl` the
runner's final evaluation. Quote `runs.jsonl` for accuracies; use the histories for curves only.

`final_val_nonjunk_errors.npz` arrays (one row per error, in validation order): `val_position` (row in the
validation part), `dataset_index` (row in `student_dataset.npz`), `true`, `pred` (class indices), `junk_score`,
`source` (recovered digit, 32 × 32, float16; values 0 to about 3.2), `roundtrip_rms` (phase-retrieval round-trip
error), `classes`. Built from `student_dataset.npz`, `p1.data.make_split` (seed 19, split `ce1ae4ceb3b1`), the
validation junk scores in `cache/junk_ce1ae4ceb3b1_s19_50_30_0.97_5.npz` and the validation sources in
`cache/sources_val_ce1ae4ceb3b1_22_8_800_100_0.9_(3.8,5.2,0.2)_(0.1,0.05).npz` (the final model's retrieval
settings). Check: 3,936 of 4,500 correct, 4,031 non-junk, 3,867 non-junk correct, 164 non-junk errors.
