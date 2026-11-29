"""HTML page for results/source-inference-benchmark.json (called by benchmark_source_inference.py summary)."""
import html

MODEL_LABEL = {"w16": "w16 seed 19 (source_w16_min.keras)", "w32": "w32 seed 19 (source_w32_min.keras)"}

CSS = """:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#64625c;--line:#dedbd2;--card:#ffffff;--accent:#3b6ea5;--ok:#2f7d4f;--warn:#9a6a00;--bad:#b23b3b}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#171716;--fg:#ecebe6;--muted:#a3a19a;--line:#3a3935;--card:#211f1d;--accent:#7fa8d6;--ok:#6cc08c;--warn:#e0b44a;--bad:#e27a7a}}
:root[data-theme="dark"]{--bg:#171716;--fg:#ecebe6;--muted:#a3a19a;--line:#3a3935;--card:#211f1d;--accent:#7fa8d6;--ok:#6cc08c;--warn:#e0b44a;--bad:#e27a7a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:900px;margin:0 auto;padding:28px 16px 48px}
h1{font-size:1.5rem;margin:0 0 4px}
h2{font-size:1.1rem;margin:30px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}
p,li{margin:6px 0}
.sub{color:var(--muted);margin:0 0 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin:12px 0}
.warnbox{border-left:4px solid var(--warn)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.92rem}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:600}
.scroll{overflow-x:auto}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.muted{color:var(--muted)}
code{font-size:.88em;overflow-wrap:anywhere}
a{color:var(--accent)}"""


def s_(x, d=1):
    return "—" if x is None else f"{x:,.{d}f} s"


def runs(xs, d=1):
    return ", ".join(f"{x:.{d}f}" for x in xs) if xs else "—"


def hm(seconds):
    h, m = divmod(round(seconds / 60), 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def render(r):
    g, e, c, env = r["gpu"], r["early"], r["cpu"], r["environments"]
    ge, ce = env.get("gpu", {}), env.get("cpu", {})
    params = ge.get("params", {})
    keys = ["w16", "w32"]

    # ---- headline
    head = []
    for k in keys:
        line = (f"<li><strong>{html.escape(MODEL_LABEL[k])}</strong>, {params[k]['params_total']:,} params: "
                f"GPU full 4,500 raw spectra → letters <strong>{s_(g[k]['warm_full_median_s'])}</strong> warm median "
                f"({g[k]['warm_full_median_s'] / 4.5:.1f} ms per image)")
        if k in e:
            line += (f"; early exit <strong>{s_(e[k]['warm_full_median_s'])}</strong> "
                     f"(×{e[k]['speedup_vs_baseline_warm_median']:.2f}, labels identical)")
        if c.get(k, {}).get("primary_estimate_4500_s"):
            line += (f"; CPU <em>estimate</em> for 4,500 ≈ {hm(c[k]['primary_estimate_4500_s'])} "
                     f"(from n = {c[k]['primary_estimate_from_n']})")
        head.append(line + ".</li>")

    # ---- GPU table
    gpu_rows = []
    for k in keys:
        x = g[k]
        r0 = x["round0"]
        gpu_rows.append(
            f"<tr><td>{k}</td><td>{params[k]['params_total']:,}</td>"
            f"<td>{r0[0]['seconds']:.1f}<br><span class=muted>{html.escape(r0[0]['warmth'])}</span></td>"
            f"<td>{runs(x['warm_full_seconds'])}</td><td><strong>{x['warm_full_median_s']:.1f}</strong></td>"
            f"<td>{runs(x['small_n64_seconds'], 2)}</td><td>{runs(x['small_n1_seconds'], 2)}</td>"
            f"<td>{x['classifier_3view_cached_median_ms']:.1f} ms</td></tr>")

    # ---- correctness table
    corr = []
    for k in keys:
        x, d = g[k], g[k]["diagnostic_cached"] or {}
        ex = e.get(k, {})
        corr.append(
            f"<tr><td>{k}</td><td>{', '.join(map(str, x['disagree_vs_saved']))}</td>"
            f"<td>{', '.join(map(str, x['correct']))} ({x['correct'][0] / 45:.2f}%)</td>"
            f"<td>{', '.join(map(str, ex.get('disagree_vs_baseline', []))) or '—'}</td>"
            f"<td>{', '.join(map(str, ex.get('correct', []))) or '—'}</td>"
            f"<td>{x.get('early_exit_pending_cached', '—')}</td>"
            f"<td>{d.get('single_view_seed0_correct', '—')} ({d.get('single_view_seed0_correct', 0) / 45:.2f}%)</td></tr>")

    # ---- early table
    early_rows = []
    for k in keys:
        if k not in e:
            continue
        x = e[k]
        early_rows.append(
            f"<tr><td>{k}</td><td>{x['round0'][0]['seconds']:.1f}</td><td>{runs(x['warm_full_seconds'])}</td>"
            f"<td><strong>{x['warm_full_median_s']:.1f}</strong></td><td>{g[k]['warm_full_median_s']:.1f}</td>"
            f"<td><strong>×{x['speedup_vs_baseline_warm_median']:.2f}</strong></td></tr>")

    # ---- CPU table
    cpu_rows = []
    for k in keys:
        for v in sorted(c.get(k, {}).get("sizes", {}).values(), key=lambda v: v["n"]):
            cpu_rows.append(
                f"<tr><td>{k}</td><td>{v['n']}</td><td>{v['threads']}</td><td>{s_(v['first_call_s'])}</td>"
                f"<td>{runs(v['warm_s'])}</td><td><strong>{s_(v['warm_median_s'])}</strong></td>"
                f"<td>{v['per_image_ms'] / 1e3:.2f} s</td><td><em>≈ {hm(v['estimate_4500_s'])}</em></td></tr>")
    parity = [f"{k}: {c[k]['parity']['label_disagreements_vs_gpu']} of {c[k]['parity']['n']} labels differ"
              for k in keys if c.get(k, {}).get("parity")]
    procs = r.get("gpu_processes_seen_before_timed_calls", {})
    proc_items = "".join(f"<li><code>{html.escape(p)}</code> — before: {html.escape(', '.join(v))}</li>"
                         for p, v in procs.items())

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Source Inference Benchmark</title>
<style>
{CSS}
</style>
</head>
<body>
<main>
<h1>Source Inference Benchmark</h1>
<p class="sub">How long the folded seed-19 source classifiers take from raw spectra to letters, on GPU and CPU, and
an opt-in early-exit wrapper that skips third views that cannot change the label. Inference only, no training;
validation part of split {html.escape(r['split'])} (4,500 images), test part never read.
Data: <a href="source-inference-benchmark.json">source-inference-benchmark.json</a> ·
code: <a href="../scripts/benchmark_source_inference.py">scripts/benchmark_source_inference.py</a> ·
raw repetitions: <code>runs/source_inference_benchmark/measurements.jsonl</code>.</p>

<h2>Result</h2>
<div class="card">
<ul>{''.join(head)}</ul>
<p>Almost all of the time is phase retrieval (3 views × 12 log-range trials × 900 iterations × 8 restarts), not the
classifier: the classifier alone on the cached three views takes {g['w16']['classifier_3view_cached_median_ms']:.0f} ms
(w16) and {g['w32']['classifier_3view_cached_median_ms']:.0f} ms (w32) for all 4,500 images. That is why the two
models take the same end-to-end time, even though w32 has 3.6 times as many parameters.</p>
</div>

<h2>GPU, end to end (seconds)</h2>
<p>{html.escape(ge.get('gpu') or '')}, one GPU visible, memory growth on; TensorFlow {html.escape(ge.get('tensorflow', ''))},
Keras {html.escape(ge.get('keras', ''))}. <code>make_multiview_predict_fn(model)</code>: view seeds 0, 1, 2, retrieval chunks of
512 (4,500 = 8 × 512 + 404 per view), classifier batches of 1,024. The clock stops when the NumPy letter array is
returned, so all device work has finished.</p>
<div class="scroll"><table>
<tr><th>model</th><th>params</th><th>round 0, full 4,500</th><th>warm full runs</th><th>warm median</th>
<th>64 images, warm</th><th>1 image, warm</th><th>classifier only, 3 cached views</th></tr>
{''.join(gpu_rows)}
</table></div>
<p class="muted">Round 0 ran w16 then w32 with nothing warmed: w16 paid the XLA compilation of the retrieval loop for the 512
and 404 shapes (about 5 s more than warm); w32 reused it. All shapes were then warmed for both models, and the warm
rounds alternated the order (w32 w16, then w16 w32). Small batches: 3 alternating repeats each. Classifier only:
30 interleaved rounds (A B B A), median of 60 calls per model; the three views come from the shared cache
<code>runs/multiview/val-views-seeds-0-1-2.npz</code>, which is never used in end-to-end timings. A single image still
takes about 1.1 s, because each retrieval call runs its 900 iterations regardless of batch size.</p>

<h2>Early exit (opt-in, GPU)</h2>
<p><code>make_early_exit_predict_fn(model, chunk=512, batch_size=1024)</code>: views 0 and 1 for every image; view 2
only for images whose top two summed probabilities are within 1 (+ a float32 guard), since a third view adds at most 1
to any class. Pending images are packed into batches of the same 512 / 404 shapes as the full path. Labels only:
the averaged probabilities are not returned.</p>
<div class="scroll"><table>
<tr><th>model</th><th>round 0</th><th>warm full runs</th><th>warm median</th><th>baseline warm median</th><th>speedup</th></tr>
{''.join(early_rows)}
</table></div>

<h2>Labels and accuracy (4,500 validation images)</h2>
<div class="scroll"><table>
<tr><th>model</th><th>baseline labels ≠ saved predictions</th><th>baseline correct</th><th>early exit ≠ baseline</th>
<th>early exit correct</th><th>images needing view 2</th><th>single fixed view (seed 0) correct</th></tr>
{''.join(corr)}
</table></div>
<p class="muted">Saved predictions are <code>runs/multiview/val-pred-&lt;w&gt;-19.npy</code> (unfolded models on the cached
views). Every end-to-end run, cold or warm, baseline or early exit, gave exactly those labels. "Images needing view 2" is
counted from the cached views 0 and 1 with the wrapper's rule; the wrapper pads them to whole 512 / 404 batches, so it
reconstructs somewhat more images than this. The single-view figure uses the cached view of seed 0 only (diagnostic, no timing claim): it is within a
few images of three views on this validation set (w16 {g['w16']['diagnostic_cached']['single_view_seed0_correct']} vs
{g['w16']['correct'][0]}, w32 {g['w32']['diagnostic_cached']['single_view_seed0_correct']} vs {g['w32']['correct'][0]}).
No sweep was run.</p>

<h2>CPU (measured on small batches, 4,500 estimated)</h2>
<div class="card warnbox">
<p><strong>The 4,500-image CPU times are estimates</strong>, not measurements: warm median for n images × 4,500 / n.
They assume the cost is linear in images; a real 4,500-image call would use retrieval chunks of 512, a shape that was
not timed on CPU.</p>
</div>
<p>{html.escape(ce.get('cpu') or '')} ({ce.get('cpu_count')} logical CPUs), <code>CUDA_VISIBLE_DEVICES=""</code>,
TensorFlow intra-op threads {ce.get('threads_intra')}, inter-op 2. Each batch size is one retrieval chunk of that size.
The first call at a size includes XLA CPU compilation for that shape (for w32 the retrieval loop was already
compiled by w16).</p>
<div class="scroll"><table>
<tr><th>model</th><th>images</th><th>threads</th><th>first call</th><th>warm runs (s)</th><th>warm median</th>
<th>per image</th><th>4,500 estimate</th></tr>
{''.join(cpu_rows)}
</table></div>
<p class="muted">The process used only about 1.5 cores on average despite 16 threads: the compiled 900-step loop of small
32 × 32 FFTs runs mostly sequentially on CPU, so more threads barely help. CPU and GPU labels:
{html.escape('; '.join(parity)) if parity else 'not compared'} (first 32 validation images, labels only). The one w32 difference is
validation image 9, a near tie on the GPU (three-view mean 0.203 for c vs 0.199 for a, from the cached views); the true
letter is e, so it is wrong on both devices. CPU FFTs give slightly different reconstructions, so CPU and GPU labels
are <em>not</em> guaranteed to match, and bitwise parity of sources or probabilities was not checked.</p>

<h2>Limitations</h2>
<ul>
<li>One machine, one GPU, one process per stage. Two warm full runs per model (plus round 0), so the warm medians are
small-sample; the spread between warm runs was under 1%.</li>
<li><code>p1.locks.timing_exclusive()</code> wrapped every timed call, but its lock files are in this checkout's
<code>cache/locks</code>, so it only pauses training started from this checkout. nvidia-smi compute processes seen just
before timed calls:<ul>{proc_items}</ul>
Processes on the other GPU (UUID a75b…) were seen only before the round-0 w32 call; the benchmark's own GPU showed only
the benchmark process.</li>
<li>CPU times vary more than GPU times: the same 256-image w32 call took 961 s once and 1,119 s once (16%), so
treat the CPU estimates as ±15%. They also depend on the CPU model and its free cores.</li>
<li>Stages ran one after another, never at once, so CPU timing did not overlap GPU timing.</li>
<li>CPU: only 64 and 256 images were timed (the planned 512-image step was stopped because one 64-image call already took
about 4.5 min); the 4,500-image figures are extrapolations.</li>
<li>The early-exit wrapper returns labels only; use <code>predict_proba_multiview</code> for averaged probabilities.</li>
</ul>
</main>
</body>
</html>
"""
