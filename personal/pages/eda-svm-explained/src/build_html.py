"""Inject cache/results.json into template.html -> ../eda_svm_explained.html (fully self-contained)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = (HERE.parent / "cache" / "results.json").read_text()
html = (HERE / "template.html").read_text().replace("/*DATA*/null", data)
out = HERE.parent / "eda_svm_explained.html"
out.write_text(html)
print(f"wrote {out} ({len(html) / 1024:.0f} KB)")
