"""Inject cache/data.json into template.html -> ../digit_spectra_findings.html (one self-contained file),
and ../digit_spectra_answers.html, the same page with the how-it-works sections hidden (short view)."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
data = (HERE.parent / "cache" / "data.json").read_text()
template = (HERE / "template.html").read_text()
marker = "/*__DATA__*/null"
assert template.count(marker) == 1, "template must contain the data marker exactly once"
assert template.count("<body>") == 1, "template must contain one plain <body> tag"
page = template.replace(marker, data.replace("</", "<\\/"))
for name, html in (("digit_spectra_findings.html", page),
                   ("digit_spectra_answers.html", page.replace("<body>", '<body class="compact">'))):
    out = HERE.parent / name
    out.write_text(html)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
