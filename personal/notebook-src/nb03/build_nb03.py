"""Write notebooks/03_tier2.ipynb from nb03_cells.py. Usage: build_nb03.py <out.ipynb> [findings.md]"""
import sys
from pathlib import Path

import nbformat

sys.path.insert(0, str(Path(__file__).parent))
from nb03_cells import SECTIONS  # noqa: E402

out = Path(sys.argv[1])
# findings files: c5_findings.md, c8_findings.md, ... next to this script; missing ones stay "_pending_"
here = Path(__file__).parent
nb = nbformat.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Project1 (TF)", "language": "python", "name": "project1-tf"},
               "language_info": {"name": "python"}}
for kind, src in SECTIONS:
    for tag in ("C5", "C8", "C6", "C7", "P1", "P23", "BUDGET"):
        f = here / f"{tag.lower()}_findings.md"
        src = src.replace(f"__{tag}_FINDINGS__", f.read_text().strip() if f.exists() else "_pending_")
    nb.cells.append(nbformat.v4.new_markdown_cell(src) if kind == "markdown" else nbformat.v4.new_code_cell(src))
nbformat.write(nb, out)
print(f"wrote {out} ({len(nb.cells)} cells)")
