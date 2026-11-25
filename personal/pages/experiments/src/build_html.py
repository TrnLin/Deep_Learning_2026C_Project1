"""Inject cache/data.json into template.html -> ../experiments.html (one self-contained file)."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
data = (HERE.parent / "cache" / "data.json").read_text()
template = (HERE / "template.html").read_text()
marker = "/*__DATA__*/null"
assert template.count(marker) == 1, "template must contain the data marker exactly once"
out = HERE.parent / "experiments.html"
out.write_text(template.replace(marker, data.replace("</", "<\\/")))
print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
