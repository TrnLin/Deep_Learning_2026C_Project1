"""BatchNorm statistics recalibration of the incumbent on ordinary (unaugmented) training spectra.

One pre-specified, gradient-free inference edit, no sweep:

* Models (read only, never replaced): the current proposed model, cnn_base width 32 on the raw spectrum with its
  original source-domain augmentation, trained seeds 19, 20, 21 on the 70/15/15 split ce1ae4ceb3b1
  (runs/<INCUMBENT_RUNS>/model.keras); and, as a secondary check, the alternate-split seed-19 incumbent
  (runs/alternate_split/incumbent/<run>/model.keras, split 734e79c58d00).
* Hypothesis: the five BatchNormalization layers' moving means/variances were accumulated on augmented training
  batches and may not match ordinary spectra.
* Edit: for each BN layer in graph order, feed ALL junk-cleaned, unaugmented training rows of that model's own
  split through the network up to the BN input (inference mode; earlier BN layers already carry their
  recomputed statistics), and set moving_mean / moving_variance to the exact population mean and variance
  (ddof = 0, over images and spatial positions, float64 accumulation). Kernels, gamma/beta, the dense
  classifier, the input path and every other weight are copied unchanged. No alpha blend, no other edit, no
  training. Parameter and operation counts are identical by construction.
* Training rows: split.train filtered by the cached out-of-fold TRAIN junk scores (<= 0.5); the counts are
  asserted against the logged n_train. Only the "train" and "val" arrays of the junk caches are read; test
  scores are not read or computed and test images are never touched.
* Validation, once per model: the 4,500 validation images of that split. All / non-junk / junk accuracy,
  f->k and k->f confusions, paired fixes and losses with an exact McNemar p-value, number of changed
  predictions. The original model is also re-scored to check the logged baseline is reproduced.
* "Moved substantially" is described, not used to choose anything: per channel, mean shift in units of the
  stored SD, and the new/stored variance ratio.

CPU only with a few threads (the GPUs are left to other runs):

    PY=/localhome/local-lintran/Coding/Deep_Learning_2026C_Project1/.venv/bin/python
    PYTHONPATH=src $PY scripts/run_bn_recalibration.py run      # -> results/bn-recalibration-validation.json
    PYTHONPATH=src $PY scripts/run_bn_recalibration.py report   # -> results/bn-recalibration-validation.html
"""
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

STAGE = sys.argv[1] if len(sys.argv) > 1 else ""
if STAGE not in ("run", "report"):
    raise SystemExit("expected run or report")

THREADS = 8
INCUMBENT_RUNS = {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5",
                  21: "20261120-172956_cnn_base_3b2c2f83"}
SPLIT_FINGERPRINT = "ce1ae4ceb3b1"
JUNK_CACHE = ROOT / "cache" / f"junk_{SPLIT_FINGERPRINT}_s19_50_30_0.97_5.npz"
ALT_DIR = ROOT / "runs" / "alternate_split"
ALT_RUN = "20261128-085934_cnn_base_7abc102c"
ALT_FINGERPRINT = "734e79c58d00"
OUT_DIR = ROOT / "runs" / "bn_recalibration"
JSON_FILE = ROOT / "results" / "bn-recalibration-validation.json"
HTML_FILE = ROOT / "results" / "bn-recalibration-validation.html"
BATCH = 1000
F, K = 5, 8  # class indices of f and k in CLASSES


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mcnemar_exact(b, c):
    """Two-sided exact McNemar (binomial on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def run():
    from p1.config import select_gpu

    select_gpu(None)  # CPU only
    os.environ["OMP_NUM_THREADS"] = str(THREADS)
    import numpy as np
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    import keras

    from p1.config import CLASSES, JUNK_THRESHOLD
    from p1.data import Split, encode_labels, load_data, make_split

    X, letters = load_data(ROOT / "student_dataset.npz")
    y = encode_labels(letters)

    def logged_row(results_file, run_id):
        for line in Path(results_file).read_text().splitlines():
            row = json.loads(line)
            if row["run_id"] == run_id:
                return row
        raise SystemExit(f"{run_id} not logged in {results_file}")

    def predict(model, images):
        return np.concatenate([model.predict_on_batch(images[i:i + BATCH]) for i in range(0, len(images), BATCH)])

    def recalibrate(model, train_images):
        """Copy of `model` with each BN's moving statistics set to the population stats of its input."""
        edited = keras.models.clone_model(model)
        edited.set_weights(model.get_weights())
        bns = [l for l in edited.layers if isinstance(l, keras.layers.BatchNormalization)]
        assert len(bns) == 5, [l.name for l in bns]
        layers_out = []
        for bn in bns:  # graph order; the probe shares layers with `edited`, so earlier edits are in effect
            probe = keras.Model(edited.inputs, bn.input)
            n, mean, m2 = 0, None, None
            for i in range(0, len(train_images), BATCH):
                a = np.asarray(probe(train_images[i:i + BATCH], training=False), dtype=np.float64)
                a = a.reshape(-1, a.shape[-1])
                bm, bm2, bn_ = a.mean(0), ((a - a.mean(0)) ** 2).sum(0), len(a)
                if mean is None:
                    n, mean, m2 = bn_, bm, bm2
                else:  # Chan et al. parallel combination
                    delta = bm - mean
                    tot = n + bn_
                    mean = mean + delta * bn_ / tot
                    m2 = m2 + bm2 + delta ** 2 * n * bn_ / tot
                    n = tot
            var = m2 / n
            gamma, beta, old_mean, old_var = [np.asarray(w, dtype=np.float64) for w in bn.get_weights()]
            bn.set_weights([gamma.astype(np.float32), beta.astype(np.float32), mean.astype(np.float32),
                            var.astype(np.float32)])
            eps = float(bn.epsilon)
            shift_sd = np.abs(mean - old_mean) / np.sqrt(old_var + eps)
            ratio = (var + eps) / (old_var + eps)
            layers_out.append({
                "layer": bn.name, "channels": int(len(mean)), "values_per_channel": int(n), "epsilon": eps,
                "mean_shift_in_stored_sd": {"median": float(np.median(shift_sd)), "max": float(shift_sd.max()),
                                            "share_over_0.1": float((shift_sd > 0.1).mean()),
                                            "share_over_0.25": float((shift_sd > 0.25).mean())},
                "variance_ratio_new_over_stored": {"median": float(np.median(ratio)), "min": float(ratio.min()),
                                                   "max": float(ratio.max()),
                                                   "share_outside_0.8_1.25": float(((ratio < 0.8) | (ratio > 1.25)).mean())},
                "stored_mean_abs_avg": float(np.abs(old_mean).mean()), "new_mean_abs_avg": float(np.abs(mean).mean()),
                "stored_var_avg": float(old_var.mean()), "new_var_avg": float(var.mean()),
            })
        # Everything except the BN moving statistics is bit-identical.
        stat_ids = {id(v) for l in bns for v in (l.moving_mean, l.moving_variance)}
        for a, b in zip(model.weights, edited.weights):
            if id(b) not in stat_ids:
                assert np.array_equal(np.asarray(a), np.asarray(b)), b.path
        assert edited.count_params() == model.count_params()
        return edited, layers_out

    def scores(y_true, pred, junk_flags):
        nonjunk = ~junk_flags
        return {"correct": int((pred == y_true).sum()), "acc_all": float((pred == y_true).mean()),
                "acc_nonjunk": float((pred[nonjunk] == y_true[nonjunk]).mean()),
                "acc_junk": float((pred[junk_flags] == y_true[junk_flags]).mean()),
                "f_as_k": int(((y_true == F) & (pred == K)).sum()), "k_as_f": int(((y_true == K) & (pred == F)).sum()),
                "f_as_k_nonjunk": int(((y_true == F) & (pred == K) & nonjunk).sum()),
                "k_as_f_nonjunk": int(((y_true == K) & (pred == F) & nonjunk).sum())}

    def paired(y_true, before, after, mask):
        b0, a0 = before[mask] == y_true[mask], after[mask] == y_true[mask]
        fixes, losses = int((~b0 & a0).sum()), int((b0 & ~a0).sum())
        return {"n": int(mask.sum()), "fixes": fixes, "losses": losses, "net": fixes - losses,
                "changed_predictions": int((before[mask] != after[mask]).sum()),
                "mcnemar_exact_p": mcnemar_exact(fixes, losses)}

    def one(tag, model_path, train_rows, val_rows, val_junk, logged_pred, logged_correct):
        digest = sha(model_path)
        model = keras.models.load_model(model_path, compile=False)
        t0 = time.perf_counter()
        edited, bn_layers = recalibrate(model, X[train_rows])
        seconds = time.perf_counter() - t0
        p0, p1 = predict(model, X[val_rows]), predict(edited, X[val_rows])
        before, after = p0.argmax(1), p1.argmax(1)
        y_val = y[val_rows]
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUT_DIR / f"{tag}_bn_recalibrated.keras"
        edited.save(out_path)
        np.savez_compressed(OUT_DIR / f"{tag}_val_proba.npz", original=p0, edited=p1)
        assert sha(model_path) == digest, "original model file changed"
        res = {
            "model_file": str(Path(model_path).relative_to(ROOT)), "model_sha256": digest,
            "model_unchanged_after": True, "edited_file": str(out_path.relative_to(ROOT)),
            "params_total": int(model.count_params()), "params_total_edited": int(edited.count_params()),
            "n_train_rows_used": int(len(train_rows)), "n_val": int(len(val_rows)),
            "n_val_junk_flagged": int(val_junk.sum()), "recalibration_seconds_cpu": seconds,
            "baseline_reproduction": {"logged_correct": logged_correct, "rescored_correct": int((before == y_val).sum()),
                                      "disagreements_with_logged_val_pred": int((before != logged_pred).sum())},
            "original": scores(y_val, before, val_junk), "edited": scores(y_val, after, val_junk),
            "paired_all": paired(y_val, before, after, np.ones(len(y_val), bool)),
            "paired_nonjunk": paired(y_val, before, after, ~val_junk),
            "paired_junk": paired(y_val, before, after, val_junk),
            "max_abs_prob_change": float(np.abs(p1 - p0).max()),
            "mean_abs_prob_change": float(np.abs(p1 - p0).mean()),
            "bn_layers": bn_layers,
        }
        print(f"{tag}: correct {res['original']['correct']} -> {res['edited']['correct']} "
              f"(fixes {res['paired_all']['fixes']}, losses {res['paired_all']['losses']}, "
              f"changed {res['paired_all']['changed_predictions']}); baseline "
              f"{res['baseline_reproduction']}", flush=True)
        keras.backend.clear_session()
        return res

    # ---- original split -----------------------------------------------------------------------------------
    split = make_split(letters)
    assert split.fingerprint() == SPLIT_FINGERPRINT
    meta = json.loads(JUNK_CACHE.with_suffix(".json").read_text())
    assert meta["split"] == SPLIT_FINGERPRINT
    with np.load(JUNK_CACHE) as cached:  # only the train and val arrays are read
        junk_train, junk_val = cached["train"], cached["val"]
    assert len(junk_train) == len(split.train) and len(junk_val) == len(split.val)
    train_rows = split.train[junk_train <= JUNK_THRESHOLD]
    val_junk = junk_val > JUNK_THRESHOLD
    assert not np.isin(train_rows, split.test).any() and not np.isin(train_rows, split.val).any()

    results = {"seeds": {}}
    for seed, run_id in INCUMBENT_RUNS.items():
        row = logged_row(ROOT / "results" / "runs.jsonl", run_id)
        assert row["split"] == SPLIT_FINGERPRINT and row["model"] == "cnn_base" and row["model_args"] == {"width": 32}
        assert row["n_train"] == len(train_rows), (row["n_train"], len(train_rows))
        run_dir = ROOT / "runs" / run_id
        results["seeds"][str(seed)] = one(f"seed{seed}", run_dir / "model.keras", train_rows, split.val, val_junk,
                                          np.load(run_dir / "val_pred.npy"), round(row["val"]["acc_all"] * len(split.val)))
        results["seeds"][str(seed)]["run_id"] = run_id
        results["seeds"][str(seed)]["augment"] = row["augment"]

    # ---- alternate split, seed 19 ---------------------------------------------------------------------------
    with np.load(ALT_DIR / "split.npz") as f:
        alt = Split(f["train"], f["val"], f["test"], 19)
        assert str(f["fingerprint"]) == ALT_FINGERPRINT == alt.fingerprint()
    with np.load(ALT_DIR / "junk.npz") as f:  # refitted on the alternate training rows only; no test scores exist
        assert str(f["split"]) == ALT_FINGERPRINT
        alt_junk_train, alt_junk_val = f["train"], f["val"]
    alt_train = alt.train[alt_junk_train <= JUNK_THRESHOLD]
    assert not np.isin(alt_train, alt.test).any() and not np.isin(alt_train, alt.val).any()
    row = logged_row(ALT_DIR / "runs.jsonl", ALT_RUN)
    assert row["split"] == ALT_FINGERPRINT and row["n_train"] == len(alt_train)
    alt_run = ALT_DIR / "incumbent" / ALT_RUN
    results["alternate_split_seed19"] = one("altsplit_seed19", alt_run / "model.keras", alt_train, alt.val,
                                            alt_junk_val > JUNK_THRESHOLD, np.load(alt_run / "val_pred.npy"),
                                            round(row["val"]["acc_all"] * len(alt.val)))
    results["alternate_split_seed19"]["run_id"] = ALT_RUN

    seeds = results["seeds"].values()
    results["summary_original_split"] = {
        "mean_correct_original": float(np.mean([r["original"]["correct"] for r in seeds])),
        "mean_correct_edited": float(np.mean([r["edited"]["correct"] for r in seeds])),
        "total_fixes": sum(r["paired_all"]["fixes"] for r in seeds),
        "total_losses": sum(r["paired_all"]["losses"] for r in seeds),
        "seeds_improved": sum(r["edited"]["correct"] > r["original"]["correct"] for r in seeds),
        "seeds_worse": sum(r["edited"]["correct"] < r["original"]["correct"] for r in seeds),
    }
    results["protocol"] = {
        "what": "gradient-free BatchNorm moving-statistics recalibration on unaugmented, junk-cleaned training rows",
        "statistic": "exact population mean and variance (ddof=0) over images x spatial positions, float64, "
                     "layers in graph order with earlier recalibrated layers in inference mode",
        "unchanged": "conv kernels, BN gamma/beta, dense classifier, input path, epsilon; parameter and operation count",
        "no_sweep": True, "training": False, "dataset_loaded_in_full": True, "test_used_for_calibration_or_evaluation": False, "test_junk_scores_read": False,
        "device": "CPU", "threads": THREADS, "batch": BATCH,
        "junk_threshold": JUNK_THRESHOLD, "classes": "".join(CLASSES),
    }
    JSON_FILE.write_text(json.dumps(results, indent=1) + "\n")
    print(f"wrote {JSON_FILE}")


# ---- report ----------------------------------------------------------------------------------------------------
CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#64625c;--line:#dedbd2;--card:#fff;--accent:#3b6ea5;--ok:#2f7d4f;--bad:#b23b3b}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#171716;--fg:#ecebe6;--muted:#a3a19a;--line:#3a3935;--card:#211f1d;--accent:#7fa8d6;--ok:#6cc08c;--bad:#e27a7a}}
:root[data-theme="dark"]{--bg:#171716;--fg:#ecebe6;--muted:#a3a19a;--line:#3a3935;--card:#211f1d;--accent:#7fa8d6;--ok:#6cc08c;--bad:#e27a7a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:880px;margin:0 auto;padding:28px 16px 48px}
h1{font-size:1.5rem;margin:0 0 4px}
h2{font-size:1.1rem;margin:28px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}
p,li{margin:6px 0}
.sub{color:var(--muted);margin:0 0 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin:12px 0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.9rem}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:600}
.scroll{overflow-x:auto}
.ok{color:var(--ok)}.bad{color:var(--bad)}
code{font-size:.88em}
"""


def report():
    import html

    r = json.loads(JSON_FILE.read_text())
    models = [(f"Seed {s}", v) for s, v in r["seeds"].items()] + [("Alt. split seed 19", r["alternate_split_seed19"])]

    def signed(n):
        cls = "ok" if n > 0 else "bad" if n < 0 else ""
        return f'<span class="{cls}">{n:+d}</span>'

    rows = []
    for name, v in models:
        o, e, p = v["original"], v["edited"], v["paired_all"]
        rows.append(
            f"<tr><td>{name}</td><td>{o['correct']}</td><td>{e['correct']}</td><td>{signed(e['correct'] - o['correct'])}</td>"
            f"<td>{o['acc_nonjunk']:.2%} → {e['acc_nonjunk']:.2%}</td>"
            f"<td>{o['f_as_k_nonjunk']}/{o['k_as_f_nonjunk']} → {e['f_as_k_nonjunk']}/{e['k_as_f_nonjunk']}</td>"
            f"<td>{p['fixes']} / {p['losses']}</td><td>{p['changed_predictions']}</td><td>{p['mcnemar_exact_p']:.3g}</td></tr>")
    base = []
    for name, v in models:
        b = v["baseline_reproduction"]
        base.append(f"<tr><td>{name}</td><td>{b['logged_correct']}</td><td>{b['rescored_correct']}</td>"
                    f"<td>{b['disagreements_with_logged_val_pred']}</td><td>{v['n_train_rows_used']:,}</td>"
                    f"<td>{v['params_total']:,} → {v['params_total_edited']:,}</td></tr>")
    bn = []
    for name, v in models:
        for i, l in enumerate(v["bn_layers"]):
            m, q = l["mean_shift_in_stored_sd"], l["variance_ratio_new_over_stored"]
            bn.append(f"<tr><td>{name if i == 0 else ''}</td><td>BN {i + 1} ({l['channels']} ch)</td>"
                      f"<td>{m['median']:.3f}</td><td>{m['max']:.3f}</td><td>{m['share_over_0.1']:.0%}</td>"
                      f"<td>{q['median']:.3f}</td><td>{q['min']:.3f}–{q['max']:.3f}</td>"
                      f"<td>{q['share_outside_0.8_1.25']:.0%}</td></tr>")
    s = r["summary_original_split"]
    alt = r["alternate_split_seed19"]
    verdict = (f"Across the three seeds the mean number of correct validation images went from "
               f"{s['mean_correct_original']:.1f} to {s['mean_correct_edited']:.1f} of 4,500 "
               f"({s['total_fixes']} fixes and {s['total_losses']} regressions summed across the same images over three seeds, {s['seeds_improved']} seeds "
               f"better, {s['seeds_worse']} worse). On the alternate split seed 19 went from "
               f"{alt['original']['correct']} to {alt['edited']['correct']}.")
    all_layers = [l for _, v in models for l in v["bn_layers"]]
    max_shift = max(l["mean_shift_in_stored_sd"]["max"] for l in all_layers)
    vmin = min(l["variance_ratio_new_over_stored"]["min"] for l in all_layers)
    vmax = max(l["variance_ratio_new_over_stored"]["max"] for l in all_layers)
    verdict += (f" The largest absolute mean shift was {max_shift:.3f} in normalized units, and the adjusted "
                f"variance ratios ranged from {vmin:.2f} to {vmax:.2f}. Seed 21 alone had a nominal paired "
                "p-value below 0.05 (0.0215 across all images, before accounting for the four comparisons). "
                "These results give little support for a consistent benefit from recalibration.")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>BatchNorm Recalibration Check</title>
<style>{CSS}</style></head><body><main>
<h1>BatchNorm recalibration on ordinary spectra</h1>
<p class="sub">Incumbent cnn_base width 32 (raw spectrum, original source augmentation), seeds 19–21, plus the
alternate-split seed 19 model. Each model was calibrated on its own cleaned training split and evaluated on validation images. Both splits reuse the same 25,500 development images. The loader checked the full dataset and the script used test indices to verify the splits. No holdout examples were selected for calibration or scoring, and no test junk scores were read.</p>

<div class="card"><strong>Measured outcome.</strong> {html.escape(verdict)}</div>

<h2>What was done</h2>
<p>Each of the five BatchNorm layers keeps a running mean and variance of its input, collected while the network
trained on <em>augmented</em> spectra. The idea tested here: those stored numbers might not match ordinary,
unaugmented spectra. So, one layer at a time from input to output, every junk-cleaned training image of that
model's own split was passed through the network unchanged, and the stored mean and variance were replaced by the
exact mean and variance actually seen there (earlier layers already used their new numbers).</p>
<ul>
<li><strong>Calibration data.</strong> The edit used activations from training images, with no gradients or labels in the calibration step. It reused the existing training-image filter, whose construction used training labels.</li>
<li><strong>Same model size and cost.</strong> Only the 2 × (32+32+64+64+128) stored statistics change; convolution
kernels, BatchNorm scale/offset, the classifier and the input path are bit-identical, so parameter count and
operations are identical.</li>
<li><strong>One fixed setting.</strong> Full replacement, no blending factor, no sweep, scored once on validation.
The original model files were only read (hash checked before and after).</li>
</ul>

<h2>Validation result (4,500 images each)</h2>
<p>Both versions predicted the same validation images on CPU in batches of 1,000. All counts, changes and paired tests cover all 4,500 images except the two columns marked non-junk, which cover 4,031 images on the original split and 4,008 on the alternate split.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Correct before</th><th>Correct after</th><th>Δ</th>
<th>Non-junk accuracy</th><th>Non-junk f→k / k→f errors</th><th>Fixed / broken</th><th>Changed predictions</th>
<th>McNemar p</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>

<h2>Did the stored statistics move?</h2>
<p>For each channel the absolute mean shift is divided by √(stored variance + ε). The adjusted variance ratio is (new variance + ε) / (stored variance + ε), with ε = 0.001. A ratio of 1 means no change.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Layer</th><th>Mean shift median (SD)</th><th>max</th>
<th>Channels &gt; 0.1 SD</th><th>Adjusted variance ratio median</th><th>range</th><th>Outside 0.8–1.25</th></tr></thead>
<tbody>{''.join(bn)}</tbody></table></div>

<h2>Baseline reproduced?</h2>
<p>The CPU baseline and historical GPU predictions differed on zero to two images per model, changing the correct count by at most one. All before-and-after comparisons above use the CPU baseline.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Logged correct</th><th>Re-scored correct</th>
<th>Predictions differing from logged</th><th>Training rows used</th><th>Parameters before → after</th></tr></thead>
<tbody>{''.join(base)}</tbody></table></div>

<p class="sub">Script <code>scripts/run_bn_recalibration.py</code>; numbers in
<code>results/bn-recalibration-validation.json</code>; edited copies in <code>runs/bn_recalibration/</code>.</p>
</main></body></html>
"""
    HTML_FILE.write_text(page)
    print(f"wrote {HTML_FILE}")


run() if STAGE == "run" else report()
