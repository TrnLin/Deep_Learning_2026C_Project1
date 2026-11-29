"""Inject cache/data.json into template.html -> ../experiments.html (one self-contained file).

Also collects the experiments recorded outside results/runs.jsonl (standalone.py, read fresh from results/ of the
checkout this page lives in, or of the project root given as the first argument) into DATA.standalone.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import standalone  # noqa: E402

root = Path(sys.argv[1]) if len(sys.argv) > 1 else standalone.DEFAULT_ROOT
data = json.loads((HERE.parent / "cache" / "data.json").read_text())
extra = standalone.collect(root)
data["standalone"] = extra
manifest = root / "exports" / "final_model.json"
if manifest.exists():
    final = json.loads(manifest.read_text())
    data["proposal"] = {"run_id": final["run_id"], "file": final["file"]}
template = (HERE / "template.html").read_text()
marker = "/*__DATA__*/null"
assert template.count(marker) == 1, "template must contain the data marker exactly once"
out = HERE.parent / "experiments.html"
blob = json.dumps(data, separators=(",", ":"))
out.write_text(template.replace(marker, blob.replace("</", "<\\/")))
print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB; {len(extra['entries'])} standalone rows from "
      f"{len(extra['catalog'])} results files under {root})")
for err in extra["errors"]:
    print("  standalone extractor error:", err)
