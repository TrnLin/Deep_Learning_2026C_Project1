"""HTML page for results/alternate-split-validation.json (called by scripts/run_alternate_split.py report)."""
import html

CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#64625c;--line:#dedbd2;--card:#ffffff;--accent:#3b6ea5;--ok:#2f7d4f;--warn:#9a6a00;--bad:#b23b3b}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#171716;--fg:#ecebe6;--muted:#a3a19a;--line:#3a3935;--card:#211f1d;--accent:#7fa8d6;--ok:#6cc08c;--warn:#e0b44a;--bad:#e27a7a}}
:root[data-theme="dark"]{--bg:#171716;--fg:#ecebe6;--muted:#a3a19a;--line:#3a3935;--card:#211f1d;--accent:#7fa8d6;--ok:#6cc08c;--warn:#e0b44a;--bad:#e27a7a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:860px;margin:0 auto;padding:28px 16px 48px}
h1{font-size:1.5rem;margin:0 0 4px}
h2{font-size:1.1rem;margin:30px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}
p,li{margin:6px 0}
.sub{color:var(--muted);margin:0 0 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin:12px 0}
.warnbox{border-left:4px solid var(--warn)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.92rem}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:600}
tr.primary td{font-weight:650}
.scroll{overflow-x:auto}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
code{font-size:.88em}
a{color:var(--accent)}
svg text{fill:var(--fg);font:12px system-ui,sans-serif}
svg .axis{stroke:var(--line)}
svg .zero{stroke:var(--muted);stroke-dasharray:3 3}
svg .ci{stroke:var(--accent);stroke-width:2}
svg .pt{fill:var(--accent)}
"""

NAMES = {"incumbent": "Spectrum CNN (incumbent)", "w32": "Source CNN w32, 3 views", "w16": "Source CNN w16, 3 views"}
LABELS = {
    "primary_w32_minus_incumbent_all": "w32 − incumbent, all (primary)",
    "w16_minus_incumbent_all": "w16 − incumbent, all",
    "w32_minus_w16_all": "w32 − w16, all",
    "w32_minus_incumbent_nonjunk": "w32 − incumbent, non-junk",
    "w16_minus_incumbent_nonjunk": "w16 − incumbent, non-junk",
    "w32_minus_w16_nonjunk": "w32 − w16, non-junk",
}


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def pts(x):
    return f"{x:+.2f}"


def p_fmt(p):
    return f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}"


def forest(comparisons):
    """Inline SVG: difference in accuracy points with the paired bootstrap 95% interval, one row per comparison."""
    rows = list(comparisons.items())
    lo = min(c["bootstrap95_points"][0] for _, c in rows)
    hi = max(c["bootstrap95_points"][1] for _, c in rows)
    lo, hi = min(lo, 0) - 0.3, max(hi, 0) + 0.3
    left, width, row_h = 210, 360, 28
    total_w, total_h = left + width + 20, row_h * len(rows) + 34

    def x(v):
        return left + (v - lo) / (hi - lo) * width

    parts = [f'<svg viewBox="0 0 {total_w} {total_h}" width="100%" role="img" '
             f'aria-label="Accuracy differences with 95% bootstrap intervals">']
    parts.append(f'<line class="zero" x1="{x(0):.1f}" x2="{x(0):.1f}" y1="4" y2="{total_h - 24}"/>')
    for i, (key, c) in enumerate(rows):
        y = 16 + i * row_h
        a, b = c["bootstrap95_points"]
        parts.append(f'<text x="0" y="{y + 4}">{html.escape(LABELS[key])}</text>')
        parts.append(f'<line class="ci" x1="{x(a):.1f}" x2="{x(b):.1f}" y1="{y}" y2="{y}"/>')
        parts.append(f'<circle class="pt" cx="{x(c["diff_points"]):.1f}" cy="{y}" r="4.5"/>')
    axis_y = total_h - 18
    parts.append(f'<line class="axis" x1="{left}" x2="{left + width}" y1="{axis_y - 6}" y2="{axis_y - 6}"/>')
    step = 0.5 if hi - lo < 4 else 1.0
    tick = step * (int(lo / step) - 1)
    while tick <= hi:
        if tick >= lo:
            parts.append(f'<text x="{x(tick):.1f}" y="{axis_y + 8}" text-anchor="middle">{tick:+.1f}</text>')
        tick += step
    parts.append("</svg>")
    return "".join(parts)


def render(r):
    s, j, models, comps, ctx = r["split"], r["junk"], r["per_model"], r["comparisons"], r["original_split_context"]
    prim = comps["primary_w32_minus_incumbent_all"]
    a, b = prim["bootstrap95_points"]
    if a > 0:
        verdict, cls = "the w32 source CNN is ahead of the retrained incumbent, and the 95% interval excludes zero", "ok"
    elif b < 0:
        verdict, cls = "the w32 source CNN is behind the retrained incumbent, and the 95% interval excludes zero", "bad"
    else:
        verdict, cls = "the 95% interval includes zero, so this split does not separate the two models", "warn"

    model_rows = "".join(
        f"<tr><td>{NAMES[k]}</td><td>{pct(m['all']['acc'])}</td><td>{m['all']['correct']:,}</td>"
        f"<td>{pct(m['nonjunk']['acc'])}</td><td>{pct(m['junk']['acc'], 1)}</td>"
        f"<td>{m['params_actual_unfolded']['total']:,}</td><td>{m['params_actual_unfolded']['trainable']:,}</td>"
        f"<td>{m['epochs_run']}</td><td>{m['n_train']:,}</td></tr>"
        for k, m in models.items())
    comp_rows = "".join(
        f"<tr class=\"{'primary' if k.startswith('primary') else ''}\"><td>{LABELS[k]}</td><td>{c['n']:,}</td>"
        f"<td>{pts(c['diff_points'])}</td><td>[{pts(c['bootstrap95_points'][0])}, {pts(c['bootstrap95_points'][1])}]</td>"
        f"<td>{c['wins']}</td><td>{c['losses']}</td><td>{c['net']:+d}</td><td>{p_fmt(c['mcnemar_exact_p'])}</td></tr>"
        for k, c in comps.items())
    ordinary = "".join(
        f"<tr><td>{NAMES[k].replace(', 3 views', '')}</td>"
        f"<td>{pct(models[k]['secondary_single_ordinary_retrieval']['acc'])}</td>"
        f"<td>{pct(models[k]['secondary_single_ordinary_retrieval_nonjunk']['acc'])}</td>"
        f"<td>{pct(models[k]['all']['acc'])}</td></tr>" for k in ("w32", "w16"))
    counts = ", ".join(f"{c} {n}" for c, n in s["new_val_class_counts"].items())

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Alternate Split Check</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>Alternate Split Check</h1>
<p class="sub">Spectrum CNN vs the two source CNNs, each retrained once from scratch on a reshuffled development split.
Data: <a href="alternate-split-validation.json">alternate-split-validation.json</a> ·
code: <a href="../scripts/run_alternate_split.py">scripts/run_alternate_split.py</a>
(page: <a href="../scripts/alternate_split_report.py">scripts/alternate_split_report.py</a>).</p>

<div class="card warnbox">
<p><strong>Read this first.</strong> This is an <em>alternate development split</em> of the same 25,500 development
images, not independent data. Every model has <em>one</em> training seed (19). The new validation images were
training images in the original split, but no old learned weights or old junk scores are reused: all three models
and the junk detector were refitted from scratch. The 4,500 hold-out test images were not fitted, predicted, tuned
or scored.</p>
</div>

<h2>Result</h2>
<div class="card">
<p>Primary comparison, source CNN w32 (3 views) minus the incumbent on all {prim['n']:,} new validation images:
<strong>{pts(prim['diff_points'])} points</strong> ({pct(prim['acc_candidate'])} vs {pct(prim['acc_reference'])}),
paired bootstrap 95% interval [{pts(a)}, {pts(b)}], {prim['wins']} images won and {prim['losses']} lost
(net {prim['net']:+d}), exact McNemar p = {p_fmt(prim['mcnemar_exact_p'])}.</p>
<p class="{cls}"><strong>Reading:</strong> {verdict}.</p>
<p>For reference, on the original split (its own validation images, also seed 19) the same comparison was
{pct(ctx['w32_three_view_acc_all'])} vs {pct(ctx['incumbent_acc_all'])}, net {ctx['w32_minus_incumbent_net']:+d},
McNemar p = {p_fmt(ctx['w32_minus_incumbent_mcnemar_p'])}; w16 was {pct(ctx['w16_three_view_acc_all'])},
net {ctx['w16_minus_incumbent_net']:+d} vs the incumbent.</p>
</div>

<h2>Per model (new validation, 4,500 images)</h2>
<div class="scroll"><table>
<tr><th>Model</th><th>All</th><th>Correct</th><th>Non-junk</th><th>Junk</th><th>Params total</th><th>Trainable</th><th>Epochs</th><th>Train images</th></tr>
{model_rows}
</table></div>
<p class="sub">Parameter counts are the actual Keras counts of the saved models (no BatchNorm folding). Non-trainable
weights are BatchNorm moving statistics, plus the two frozen 32×32 180° permutation matrices in the source CNNs.
Non-junk = {j['n_val_nonjunk']:,} images; junk = {j['n_val_flagged']} images flagged by the refitted detector.</p>

<h2>Paired comparisons</h2>
{forest(comps)}
<div class="scroll"><table>
<tr><th>Comparison</th><th>Images</th><th>Δ points</th><th>Bootstrap 95%</th><th>Wins</th><th>Losses</th><th>Net</th><th>McNemar p</th></tr>
{comp_rows}
</table></div>
<p class="sub">Exact two-sided McNemar test on the discordant images; paired image bootstrap with 20,000 draws
(rng 19). No model was chosen on these numbers and nothing was tuned.</p>

<h2>How the split was made</h2>
<ul>
<li>Test: the original hold-out rows, unchanged ({s['n_test_untouched']:,} images, never used here).</li>
<li>New validation: <code>train_test_split(old.train, test_size=4500, stratify=letters[old.train], random_state=73)</code>, sorted.
All {s['new_val_from_old_train']:,} come from the old training part; overlap with old validation = {s['new_val_overlap_old_val']},
with test = {s['new_val_overlap_test']}. Classes: {counts}.</li>
<li>New training: the other {s['new_train_from_old_train']:,} old training images + all {s['new_train_from_old_val']:,} old
validation images = {s['n_train']:,}. Fingerprints: old <code>{s['old_fingerprint']}</code>, new <code>{s['new_fingerprint']}</code>.</li>
<li>Junk detector: {html.escape(j['refit_on'])}, threshold {j['threshold']}; it removed {j['n_train_removed']:,} training images
and flagged {j['n_val_flagged']} validation images. Test images were not scored.</li>
<li>Training: {html.escape(r['protocol'])}. Training sources are the old label-free reconstructions, reassembled by
dataset index.</li>
<li>Evaluation: {html.escape(r['sources']['evaluation'])}; the incumbent reads the spectra.</li>
</ul>

<h2>Secondary: one ordinary reconstruction instead of three views</h2>
<div class="scroll"><table>
<tr><th>Source CNN</th><th>1 ordinary retrieval, all</th><th>…non-junk</th><th>3 views, all</th></tr>
{ordinary}
</table></div>

<h2>Caveats</h2>
<ul>
<li>One training seed per model, so the bootstrap interval covers the choice of images but not training noise. On the
original split, three seeds gave a standard deviation of 0.23 points for the incumbent and 0.09 points for the w32
source CNN, and the paired w32 − incumbent gap ranged from +0.71 to +1.27 points across seeds (single ordinary
retrieval).</li>
<li>The new validation images come from the same 25,500 development images the project has explored since the start;
this checks robustness to the choice of validation images, not generalisation to new data.</li>
<li>The source CNNs were designed after looking at the original validation set; this split reduces, but does not
remove, that selection effect.</li>
</ul>
<p class="sub">Runs and artefacts: <code>runs/alternate_split/</code> (split.npz, junk.npz, models, histories, views,
predictions, logs).</p>
</main>
</body>
</html>
"""
