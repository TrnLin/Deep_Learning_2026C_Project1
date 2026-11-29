"""Standalone HTML page for results/packed-third-view.json.

    python3 scripts/packed_third_view_report.py   # writes results/packed-third-view.html
"""
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from source_inference_benchmark_report import CSS  # noqa: E402

r = json.loads(Path("results/packed-third-view.json").read_text())
iso, full, prior = r["isolated_third_view"], r["full_compact_pass"], r["prior_sessions_w32"]
pad, cmp_ = iso["padded"], iso["compact"]
n = r["n_pending_cached"]


def chk(stage):
    c = stage["checks"]
    rows = sum(x["pending_rows_bitwise_equal"] == n for x in c)
    lab = max(x["label_disagree_vs_saved_4500"] for x in c)
    px = max(x["pending_pixels_unequal"] for x in c)
    return (f"{rows}/{len(c)} calls bitwise equal on all {n} rows (unequal pixels max {px}); "
            f"label disagreements vs saved, max over calls: {lab}")


def times(stage):
    return ", ".join(f"{t['seconds']:.2f}" for t in stage["timings"])


saved_iso = pad["median_s"] - cmp_["median_s"]
full_rows = ""
verdict_full = ""
if full:
    ps = full["pending_seen"][0] if full["pending_seen"] else {}
    d_pad, d_full = r["full_compact_vs_prior_padded_s"], r["full_compact_vs_prior_full_s"]
    full_rows = f"""
<tr><td>Full three views, no early exit (earlier session)</td><td>{', '.join(f'{x:.2f}' for x in prior['full_three_view_warm_s'])}</td>
<td>{prior['full_three_view_warm_median_s']:.2f}</td><td class=muted>earlier session</td></tr>
<tr><td>Early exit, padded third view (earlier session)</td><td>{', '.join(f'{x:.2f}' for x in prior['padded_early_exit_warm_s'])}</td>
<td>{prior['padded_early_exit_warm_median_s']:.2f}</td><td class=muted>earlier session</td></tr>
<tr><td><strong>Early exit, packed third view (this session)</strong></td><td>{full['seconds']:.2f}</td>
<td><strong>{full['seconds']:.2f}</strong></td><td>single warm call</td></tr>"""
    verdict_full = (
        f"<li>One warm raw-to-label pass with <code>compact_third=True</code> took <strong>{full['seconds']:.2f} s</strong>. "
        f"That is {d_pad:+.2f} s against the padded early exit (159.18 s) and {d_full:+.2f} s against the full "
        f"three-view path (205.98 s). Both of those were measured earlier in separate processes, so this is not a paired "
        f"comparison. {full['label_disagree_vs_saved_4500']} of 4,500 labels differ from the saved labels; "
        f"{full['correct']:,} are correct. The raw pass sent {ps.get('n_pending', '?')} rows to view 2 "
        f"(same rows as the cached derivation: {ps.get('same_as_cached_pending')}).</li>")

page = f"""<!doctype html>
<html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Packed third view</title><style>{CSS}</style></head><body><main>
<h1>Packed third-view reconstruction</h1>
<p class=sub>Folded width-32 seed-19 source CNN (<code>{html.escape(r['model'])}</code>, {r['params']['params_total']:,} params),
4,500 original validation spectra (split {r['split']}), GPU {r['gpu_index']} ({html.escape(str(r['env'].get('gpu')))}). Inference only.</p>

<div class=card>
<ul>
<li>The early-exit rule sends <strong>{n}</strong> of 4,500 spectra to the third view. Padding to the original FFT batch shapes
reconstructs {r['padded_rows_retrieved']:,} rows. Packing reconstructs only the {n}.</li>
<li>Isolated third-view stage, warm, median of {len(pad['timings'])} paired calls: padded <strong>{pad['median_s']:.2f} s</strong>,
packed <strong>{cmp_['median_s']:.2f} s</strong> (×{r['isolated_padded_over_compact']:.2f}; {saved_iso:.1f} s saved).</li>
<li>In the isolated stage checks, packed and padded reconstruction both reproduced every cached third-view pixel on the pending rows.
Combining each result with cached views 0 and 1 reproduced the saved labels for all 4,500 spectra.</li>
{verdict_full}
</ul></div>

<h2>Isolated third-view stage (paired, this session)</h2>
<p class=muted>Views 0 and 1 come from the cache, so this table times only the third-view reconstruction of the pending rows.
One untimed warm-up per variant compiles the shapes. After that the calls alternate in A B / B A order.</p>
<div class=scroll><table>
<tr><th>Variant</th><th>Rows reconstructed</th><th>Warm-up s</th><th>Timed s</th><th>Median s</th></tr>
<tr><td>Padded (original FFT batch shapes)</td><td>{r['padded_rows_retrieved']:,}</td><td>{pad['warmup']['seconds']:.2f}</td><td>{times(pad)}</td><td>{pad['median_s']:.2f}</td></tr>
<tr><td>Packed (<code>compact=True</code>)</td><td>{n}</td><td>{cmp_['warmup']['seconds']:.2f}</td><td>{times(cmp_)}</td><td><strong>{cmp_['median_s']:.2f}</strong></td></tr>
</table></div>

<h2>Equality checks</h2>
<p>Each variant ran once for warm-up and twice for timing. In each of those three calls, the check compared the newly
reconstructed third view with cached pixels on the pending rows, then used cached views 0 and 1 to check the final labels.</p>
<div class=scroll><table>
<tr><th>Variant</th><th>Result</th></tr>
<tr><td>Padded</td><td style="text-align:left">{chk(pad)}</td></tr>
<tr><td>Packed</td><td style="text-align:left">{chk(cmp_)}</td></tr>
</table></div>
<p class=muted>The cached three-view labels differ from the saved labels in {r['cached_3view_disagree_vs_saved']} of 4,500 rows.
The pixel and label results cover the width-32 seed-19 model on these validation inputs, FFT batch shapes, GPU and software versions.
A different batch shape can change numerical results even on the same GPU. The early-exit predictor returns class labels.
Use the full three-view predictor for averaged class probabilities.</p>

<h2>Full raw-to-label pass, 4,500 spectra</h2>
<p>The single warm packed pass checked the identities of the pending rows and the final class label for every raw input.
The per-pixel comparisons above were performed in the isolated stage checks.</p>
<div class="card warnbox"><p><strong>These timings come from different sessions.</strong> The 205.98 s and 159.18 s medians are from
<code>results/source-inference-benchmark.json</code> ({html.escape(prior['measured'])}). The packed number is a single warm call
from this run. All three ran on the same physical GPU with the same software stack. Different processes and times can still shift timings
by about a second, so differences of that size are not meaningful here.</p></div>
<div class=scroll><table>
<tr><th>Path</th><th>Warm calls, s</th><th>Median s</th><th>Note</th></tr>{full_rows}
</table></div>

<h2>Reproduce</h2>
<p><code>PYTHONPATH=src .venv/bin/python scripts/benchmark_packed_third_view.py --gpu 0</code> then
<code>python3 scripts/packed_third_view_report.py</code>. Source files as imported:
<code>{html.escape(json.dumps(r.get('source_sha256_16', {})))}</code> (sha256, first 16 hex).</p>
</main></body></html>
"""
Path("results/packed-third-view.html").write_text(page)
print("wrote results/packed-third-view.html")
