"""Short-HIO (200 instead of 800 HIO iterations) source predictor, width-32 seed 19. GPU only, inference only.

    PYTHONPATH=src .venv/bin/python scripts/benchmark_short_hio_source.py [--gpu 0] [--no-alt] [--report-only]

Everything else in retrieval is frozen: 12 scale trials (coarse 3.8..5.2 step 0.2 + 2 refinements x 2),
8 restarts, 100 ER iterations, beta 0.9, box 22, seeds 0/1/2, chunk 512. No tuning, no training, no holdout.

1. Original split ce1ae4ceb3b1, 4,500 validation spectra, exports/source_w32_min.keras (folded, 157,289 params).
   predict_fn = make_early_exit_predict_fn(model, 512, 1024, compact_third=True, hio_iterations=200).
   One untimed warm-up call on all 4,500 (compiles every retrieval and CNN shape, including the packed
   third-view shape), then ONE timed raw-to-label call inside p1.locks.timing_exclusive().
   Labels are compared with the saved full three-view 800-HIO labels (runs/multiview/val-pred-w32-19.npy) and
   with the truth: changed labels, wins/losses, exact McNemar (two-sided binomial on the discordant pairs).
2. Alternate development split (runs/alternate_split, val = 4,500 rows of the original training part,
   random_state 73), its own width-32 seed-19 source model (runs/alternate_split/source_w32/model.keras).
   The same 200-HIO predictor; compared with that model's saved full three-view 800-HIO labels
   (runs/alternate_split/new-val-predictions.npz, pred_w32) and the truth. One call, timed, but it is the
   first call on that model and pending-shape, so the time may include compilation (reported as such).
Writes results/short-hio-source.json and results/short-hio-inference.html (the HTML also shows
results/short-hio-cascade.json when it exists; --report-only re-renders the HTML from the JSON files).
"""
import argparse
import hashlib
import html
import inspect
import json
import math
import os
import subprocess
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--hio", type=int, default=200)
parser.add_argument("--no-alt", action="store_true")
parser.add_argument("--report-only", action="store_true")
args = parser.parse_args()

RESULT = Path("results/short-hio-source.json")
CASCADE = Path("results/short-hio-cascade.json")
REPORT = Path("results/short-hio-inference.html")
PRIOR = Path("results/packed-third-view.json")


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value: b = only A correct, c = only B correct."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


# ----------------------------------------------------------------------------------------------- report
def fmt_p(p):
    return f"{p:.3g}" if p >= 1e-3 else f"{p:.1e}"


def cmp_rows(c):
    return (f"<td>{c['n']:,}</td><td>{c['ref_correct']:,} ({100 * c['ref_acc']:.2f}%)</td>"
            f"<td>{c['new_correct']:,} ({100 * c['new_acc']:.2f}%)</td><td>{c['changed']}</td>"
            f"<td>{c['wins']}</td><td>{c['losses']}</td><td>{c['net']:+d}</td><td>{fmt_p(c['mcnemar_p'])}</td>")


def _get(d, k):
    return d.get(k, d.get(int(k))) if isinstance(d, dict) else None


def cascade_table(cj):
    """Comparison table from results/short-hio-cascade.json (splits.{original,alternate})."""
    names = {"original": "Original split", "alternate": "Alternate split"}
    rows = []
    both_wrong_parts = []
    first_parts = []
    params_parts = []
    for key, split in cj["splits"].items():
        n = split.get("n", 4500)
        acc8, acc2 = _get(split["accuracy"], "800"), _get(split["accuracy"], "200")
        c8, c2 = _get(split["correct"], "800"), _get(split["correct"], "200")
        t8, t2 = _get(split["warm_median_seconds"], "800"), _get(split["warm_median_seconds"], "200")
        f8, f2 = _get(split.get("first_seconds"), "800"), _get(split.get("first_seconds"), "200")
        w, l_ = split["wins"], split["losses"]
        changed = split["changed_labels"]
        p = split.get("mcnemar_exact_p", split.get("mcnemar_p", mcnemar_exact(w, l_)))
        speedup = split.get("warm_speedup", (t8 / t2) if (t8 and t2) else None)
        routed = split.get("routed")
        routed = routed if not isinstance(routed, dict) else ", ".join(f"{k}: {v}" for k, v in routed.items())
        num = lambda x, f: "–" if x is None else format(x, f)  # noqa: E731
        label = names.get(key, html.escape(key))
        rows.append(f"<tr><th>{label}</th><td>{num(n, ',')}</td><td>{num(c8, ',')} ({num(100 * acc8, '.2f')}%)</td>"
                    f"<td>{num(c2, ',')} ({num(100 * acc2, '.2f')}%)</td><td>{changed}</td>"
                    f"<td>{w}</td><td>{l_}</td><td>{w - l_:+d}</td><td>{fmt_p(p)}</td>"
                    f"<td>{html.escape(str(routed))}</td><td>{num(t8, '.2f')}</td><td>{num(t2, '.2f')}</td>"
                    f"<td>{'–' if speedup is None else format(speedup, '.2f') + '×'}</td></tr>")
        both_wrong_parts.append(f"{key} {changed - w - l_}")
        if f8 is not None and f2 is not None:
            first_parts.append(f"{key} {f8:.2f} s vs {f2:.2f} s")
        if split.get("params_total") is not None:
            params_parts.append(f"{key} {split['params_total']:,}")
    dev = html.escape(cj.get("device", ""))
    dev_tag = f" ({dev}, separate run)" if dev else " (separate run)"
    cfg_bits = []
    if cj.get("margin") is not None:
        cfg_bits.append(f"margin {cj['margin']}")
    if cj.get("max_routed") is not None:
        cfg_bits.append(f"cap {cj['max_routed']}")
    if cj.get("reconstruction_seed") is not None:
        cfg_bits.append(f"single-view seed {cj['reconstruction_seed']}")
    if params_parts:
        cfg_bits.append("total params " + ", ".join(params_parts))
    cfg_str = "; ".join(cfg_bits)
    first_note = f" First (cold/warm-up) calls, 800 vs 200 HIO: {', '.join(first_parts)}." if first_parts else ""
    return (f"<h2>Cascade: 800 vs 200 HIO{dev_tag}</h2><p class=\"mut\">From "
            "<a href=\"short-hio-cascade.json\">short-hio-cascade.json</a> (separate process, "
            "<code>scripts/benchmark_short_hio_cascade.py</code>; GPU index not recorded in JSON). "
            f"Two-stage spectrum CNN + width-32 source CNN cascade ({html.escape(cfg_str)}), routing only "
            "low-margin spectra to single-view retrieval—not comparable in wall-clock time to the standalone "
            "three-view predictor above. Timing scope: raw validation spectra to NumPy labels in one call, "
            "excluding model loading and lock wait; paired in-session (1 warm-up per setting per split, then "
            f"2 timed calls in reverse order).{first_note} Changed/wins/losses compare the 200-HIO cascade with "
            f"the paired 800-HIO cascade; speedup = 800 warm median s / 200 warm median s. Same caveat: one "
            f"trained seed ({cj.get('train_seed', 19)}) per split, validation splits from the development pool.</p>"
            "<div class=\"wrap\"><table><tr><th>Split</th><th>n</th><th>800 correct</th><th>200 correct</th>"
            "<th>changed</th><th>wins</th><th>losses</th><th>net</th><th>McNemar p</th><th>routed</th>"
            "<th>800 warm s</th><th>200 warm s</th><th>speedup</th></tr>" + "".join(rows) + "</table></div>"
            f"<p>Changed labels that were wrong both before and after: {', '.join(both_wrong_parts)}.</p>")


def render():
    r = json.loads(RESULT.read_text())
    o, a = r["original"], r.get("alternate")
    prior_s = r["prior_800_hio_full_s"]
    prior_info = json.loads(PRIOR.read_text()) if PRIOR.exists() else {}
    prior_gpu = prior_info.get("gpu_index")
    prior_disagree = (prior_info.get("full_compact_pass") or {}).get("label_disagree_vs_saved_4500")
    if prior_gpu is not None and prior_gpu == r.get("gpu_index"):
        prior_gpu_note = f"same GPU {prior_gpu}"
    elif prior_gpu is not None:
        prior_gpu_note = f"GPU {prior_gpu}"
    else:
        prior_gpu_note = "same GPU model"
    prior_parity_note = (f"; {prior_disagree}/{o['vs_saved']['n']:,} label differences vs saved full three-view"
                         if prior_disagree is not None else "")
    rows = [f"<tr><th>Original split, seed-19 w32 (validation)</th>{cmp_rows(o['vs_saved'])}</tr>"]
    if a:
        rows.append(f"<tr><th>Alternate split, its seed-19 w32 (validation)</th>{cmp_rows(a['vs_saved'])}</tr>")
    t = o["timed"]["seconds"]
    cascade = ("<h2>Cascade</h2><p><a href=\"short-hio-cascade.json\">short-hio-cascade.json</a> "
               "did not exist when this page was rendered. Re-render with <code>--report-only</code> once it does.</p>")
    if CASCADE.exists():
        try:
            cascade = cascade_table(json.loads(CASCADE.read_text()))
        except (OSError, ValueError, KeyError, TypeError) as e:
            cascade = f"<h2>Cascade</h2><p>short-hio-cascade.json could not be read: {html.escape(repr(e))}</p>"
    alt_time = ""
    if a and a.get("call"):
        alt_params = a.get("params", {}).get("params_total")
        alt_params_note = f", unfolded {alt_params:,} params" if alt_params else ""
        alt_time = (f"<li>Alternate-split call: {a['call']['seconds']:.2f} s (first call on that model"
                    f"{alt_params_note}, so it may include compilation of its packed third-view shape for "
                    f"{a['pending']} pending rows; not a warm timing and not paired with an 800-HIO time).</li>")
    both_wrong = (f"original {o['vs_saved']['changed_both_wrong']}"
                  + (f", alternate {a['vs_saved']['changed_both_wrong']}" if a else ""))
    orig_params = o.get("params", {}).get("params_total")
    orig_params_note = f" ({orig_params:,} folded params on original)" if orig_params else ""
    fixed = r.get("fixed", {})
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Short HIO inference</title>
<style>
:root{{--bg:#fff;--fg:#1d1d1f;--mut:#666;--line:#ddd;--acc:#0b63c5;--card:#f6f7f9}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#16181c;--fg:#e8e8ea;--mut:#9aa0a6;--line:#33363c;--acc:#6aa9ff;--card:#1f2228}}}}
:root[data-theme="dark"]{{--bg:#16181c;--fg:#e8e8ea;--mut:#9aa0a6;--line:#33363c;--acc:#6aa9ff;--card:#1f2228}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:980px;padding:16px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border-bottom:1px solid var(--line);padding:5px 6px;text-align:right}}
th:first-child{{text-align:left}}.wrap{{overflow-x:auto}}.note{{background:var(--card);padding:10px 14px;border-radius:8px}}
pre{{background:var(--card);padding:10px;overflow-x:auto;font-size:12px}}code{{font-size:13px}}.mut{{color:var(--mut)}}
</style></head><body>
<h1>Short-HIO source inference (200 vs 800 HIO)</h1>
<p class="mut">{html.escape(r['finished'])} · GPU {r['gpu_index']} ({html.escape(r['env'].get('gpu', ''))}) ·
script <code>scripts/benchmark_short_hio_source.py</code> · data <a href="short-hio-source.json">short-hio-source.json</a>,
<a href="short-hio-cascade.json">short-hio-cascade.json</a>, prior reference <a href="packed-third-view.json">packed-third-view.json</a></p>
<div class="note"><strong>Read this first.</strong> Two different questions are answered here.
<em>Label parity</em> is how many labels changed against the 800-HIO baseline of the same model (saved full
three-view labels for the standalone predictor; paired 800-HIO runs for the cascade).
<em>Observed accuracy</em> is agreement with the truth on validation images. Both are for <strong>one trained seed
(19)</strong> per split, on validation splits from the same 25,500-image development pool (the original validation
split was used during model selection; the alternate split reuses 4,500 images from the original training set with
models retrained from scratch). They are not an estimate of generalization: there is no independent test, and the
holdout was not touched.</div>
<h2>Setup</h2><ul>
<li>Only the HIO iteration count changed: {r['hio_iterations']} instead of {fixed.get('n_hio', 800)}. Fixed in retrieval:
12 scale trials, {fixed.get('restarts', 8)} restarts, {fixed.get('n_er', 100)} ER iterations, beta {fixed.get('beta', 0.9)},
box {fixed.get('box', 22)}. No tuning, no training, no holdout.</li>
<li>Standalone predictor: width-32 source CNN{orig_params_note}; early-exit three-view predictor (seeds 0/1/2),
packed third view (<code>compact_third=True</code>), chunk 512.</li></ul>
<h2>Standalone time (original split, 4,500 spectra, raw to label)</h2><ul>
<li>Timing scope: one raw-spectra-to-labels call inside <code>timing_exclusive()</code>, excluding model loading and lock wait.</li>
<li>Warm timed call: <strong>{t:.2f} s</strong> vs <strong>{prior_s:.2f} s</strong> for the 800-HIO early-exit
packed-third-view predictor (<code>compact_third=True</code>, <a href="packed-third-view.json">packed-third-view.json</a>,
earlier session, {prior_gpu_note}{prior_parity_note}):
speedup <strong>{prior_s / t:.2f}×</strong> (800-HIO s / 200-HIO s).
One warm timing each in separate sessions, so treat small differences as noise.</li>
<li>Pending rows sent to the third view: {o['pending']} (800-HIO run: {r['prior_800_hio_pending']}).</li>
<li>Untimed warm-up call: {o['warmup']['seconds']:.2f} s; its labels {'equal' if o['warmup_labels_equal'] else 'DIFFER from'} the timed call's.</li>
{alt_time}</ul>
<h2>Standalone predictor: labels vs saved 800-HIO full three-view labels and vs truth</h2>
<p class="mut">Wins = short-HIO right where 800-HIO was wrong; losses = the reverse. Exact two-sided McNemar on those pairs.
On the original split, 800-HIO early-exit with <code>compact_third=True</code> matched the saved full three-view labels on all 4,500 rows;
on the alternate split, comparison is directly against the saved 800-HIO full three-view labels.</p>
<div class="wrap"><table><tr><th>Comparison</th><th>n</th><th>800-HIO correct</th><th>200-HIO correct</th>
<th>labels changed</th><th>wins</th><th>losses</th><th>net</th><th>McNemar p</th></tr>{''.join(rows)}</table></div>
<p>Changed labels that were wrong both before and after: {both_wrong}.</p>
{cascade}
</body></html>
"""
    REPORT.write_text(page)
    print("wrote", REPORT)


if args.report_only:
    render()
    raise SystemExit

# ----------------------------------------------------------------------------------------------- run
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np  # noqa: E402
import keras  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

gpus = tf.config.list_physical_devices("GPU")
assert len(gpus) == 1, gpus
tf.config.experimental.set_memory_growth(gpus[0], True)

import p1.multiview_predict as mv  # noqa: E402
import p1.phase  # noqa: E402
from p1.config import CLASSES  # noqa: E402
from p1.data import load_data, make_split  # noqa: E402
from p1.locks import timing_exclusive  # noqa: E402
from p1.measure import count_params, environment_info  # noqa: E402

for f in (mv.source_views, mv.make_early_exit_predict_fn):
    assert "hio_iterations" in inspect.signature(f).parameters, f"{f.__name__} has no hio_iterations option yet"
assert p1.phase.PHASE_PARAMS["restarts"] == 8 and p1.phase.PHASE_PARAMS["n_er"] == 100
SRC_SHA = {m.__file__.split("src/")[-1]: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()[:16]
           for m in (mv, p1.phase)}
OUT = Path("runs/short_hio")
OUT.mkdir(parents=True, exist_ok=True)
C = np.asarray(CLASSES)


def gpu_snapshot():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,temperature.gpu,clocks.sm",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True,
                              timeout=20).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError) as e:
        return [str(e)]


def call(fn, x, timed):
    snap = gpu_snapshot()
    start = time.strftime("%Y-%m-%dT%H:%M:%S")
    if timed:
        with timing_exclusive():
            t0 = time.perf_counter()
            out = np.asarray(fn(x))
            s = time.perf_counter() - t0
    else:
        t0 = time.perf_counter()
        out = np.asarray(fn(x))
        s = time.perf_counter() - t0
    return out, {"seconds": s, "timing_exclusive": timed, "gpu_before": snap, "time": start}


def compare(new, ref, truth):
    n_ok, r_ok = new == truth, ref == truth
    wins, losses = int((n_ok & ~r_ok).sum()), int((~n_ok & r_ok).sum())
    changed = new != ref
    return {"n": int(len(truth)), "ref_correct": int(r_ok.sum()), "ref_acc": float(r_ok.mean()),
            "new_correct": int(n_ok.sum()), "new_acc": float(n_ok.mean()), "changed": int(changed.sum()),
            "changed_both_wrong": int((changed & ~n_ok & ~r_ok).sum()), "wins": wins, "losses": losses,
            "net": wins - losses, "mcnemar_p": mcnemar_exact(wins, losses)}


seen = []
_orig_third = mv._third_view_for_pending


def spy(X_, pend, chunk, **kw):
    seen.append(int(len(pend)))
    return _orig_third(X_, pend, chunk, **kw)


mv._third_view_for_pending = spy

X, letters = load_data("student_dataset.npz")
split = make_split(letters)
assert split.fingerprint() == "ce1ae4ceb3b1", split.fingerprint()

# 1. original split
model = keras.models.load_model("exports/source_w32_min.keras", compile=False)
images = X[split.val].astype(np.float32)
truth = letters[split.val]
saved = C[np.load("runs/multiview/val-pred-w32-19.npy")]
fn = mv.make_early_exit_predict_fn(model, chunk=512, batch_size=1024, compact_third=True, hio_iterations=args.hio)
warm_labels, warm = call(fn, images, timed=False)
print("warm-up", round(warm["seconds"], 2), seen, flush=True)
labels, timed_info = call(fn, images, timed=True)
print("timed", round(timed_info["seconds"], 2), seen, flush=True)
np.save(OUT / f"labels-original-w32-19-hio{args.hio}.npy", labels)
original = {"model": "exports/source_w32_min.keras", "params": count_params(model), "split": split.fingerprint(),
            "reference": "runs/multiview/val-pred-w32-19.npy (full three-view, 800 HIO)",
            "warmup": warm, "timed": timed_info, "warmup_labels_equal": bool(np.array_equal(warm_labels, labels)),
            "pending": seen[-1], "pending_warmup": seen[-2], "vs_saved": compare(labels, saved, truth)}
print(original["vs_saved"], flush=True)

# 2. alternate split
alternate = None
if not args.no_alt:
    _, val = train_test_split(split.train, test_size=4500, stratify=letters[split.train], random_state=73)
    val = np.sort(val)
    with np.load("runs/alternate_split/new-val-predictions.npz") as f:
        assert np.array_equal(f["rows"], val)
        alt_saved = C[f["pred_w32"]]
    alt_model = keras.models.load_model("runs/alternate_split/source_w32/model.keras", compile=False)
    alt_fn = mv.make_early_exit_predict_fn(alt_model, chunk=512, batch_size=1024, compact_third=True,
                                           hio_iterations=args.hio)
    alt_labels, alt_call = call(alt_fn, X[val].astype(np.float32), timed=True)
    np.save(OUT / f"labels-alternate-w32-19-hio{args.hio}.npy", alt_labels)
    alternate = {"model": "runs/alternate_split/source_w32/model.keras", "params": count_params(alt_model),
                 "rows_digest": hashlib.sha256(val.astype(np.int64).tobytes()).hexdigest()[:16],
                 "reference": "runs/alternate_split/new-val-predictions.npz pred_w32 (full three-view, 800 HIO)",
                 "call": alt_call, "call_note": "first call on this model; may include compilation",
                 "pending": seen[-1], "vs_saved": compare(alt_labels, alt_saved, letters[val])}
    print("alt", round(alt_call["seconds"], 2), alternate["vs_saved"], flush=True)

prior = json.loads(PRIOR.read_text())
res = {"protocol": __doc__, "hio_iterations": args.hio, "fixed": {k: list(v) if isinstance(v, tuple) else v
                                                                   for k, v in p1.phase.PHASE_PARAMS.items()},
       "gpu_index": args.gpu, "env": environment_info(), "source_sha256_16": SRC_SHA,
       "finished": time.strftime("%Y-%m-%d %H:%M"),
       "prior_800_hio_full_s": prior["full_compact_pass"]["seconds"],
       "prior_800_hio_pending": prior["full_compact_pass"]["pending_seen"][0]["n_pending"],
       "prior_source": str(PRIOR), "original": original, "alternate": alternate,
       "caveat": "Validation only, one trained seed (19) per split; label parity and observed accuracy, "
                 "not a generalization estimate. No holdout."}
res["timed_minus_prior_s"] = timed_info["seconds"] - res["prior_800_hio_full_s"]
RESULT.write_text(json.dumps(res, indent=1, default=str) + "\n")
print("wrote", RESULT, flush=True)
render()
