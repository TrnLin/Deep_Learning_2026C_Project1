# Report snapshot of git-ignored run histories

`runs/` is git-ignored. These copies let `scripts/make_section6_figures.py` draw F5.1 and F6.6 from files in the
repo (self-contained rule). Validation part only; the hold-out part was not read.

`history/<run_id>.json` holds the per-epoch `accuracy`, `loss`, `val_accuracy`, `val_loss` and `learning_rate`
of a run, copied from `runs/<run_id>/history.json`.

| Figure | Runs | Setting |
|---|---|---|
| F5.1 epoch pilot | `20261116-150117_cnn_base_6d2228b3` (w16, 60), `20261116-145814_cnn_base_f9fd0f13` (w16, 100), `20261116-150154_cnn_base_b0f5410e` (w32, 60), `20261116-145814_cnn_base_88ccac96` (w32, 100) | seed 19, no augmentation, no label smoothing, cosine schedule |
| F6.6, none | `20261118-102329_cnn_base_1a1719fc`, `20261118-103119_cnn_base_27329ef1`, `20261118-103911_cnn_base_30a29d1c` | width 32, label smoothing 0.05, seeds 19–21, 100 epochs |
| F6.6, rotation ±10° | `20261119-075715_cnn_base_24742d0d`, `20261119-100421_cnn_base_94c91c2b`, `20261119-100421_cnn_base_1d863d35` | as above |
| F6.6, source-domain | `20261120-172448_cnn_base_7abc102c`, `20261120-172956_cnn_base_7921e7e5`, `20261120-172956_cnn_base_3b2c2f83` | as above |

The histories hold Keras' epoch-end metric, `results/runs.jsonl` the runner's final evaluation; they can differ by
an image. Quote `runs.jsonl` for accuracies and use the histories for curves only.
