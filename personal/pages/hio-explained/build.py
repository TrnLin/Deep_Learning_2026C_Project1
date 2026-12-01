"""Assemble hio_explained.html (HIO phase retrieval explainer) from src/ and src_data/.

    python3 build.py             # rebuild from src_data/
    python3 build.py --refresh   # also re-copy the inputs it borrows (B2 page data, training retrieval statistics)
    node src/measure.js          # recompute src_data/measure.json (ER vs HIO, wrong M, start), about a minute

The solver, style and examples come from the NeuroHIO B2 page next door (../neurohio-b2-explained):
src/hio.js (JavaScript port of p1.phase / B2's HIO layer), src/style.css + src/extra.css, src_data/page_data.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
B2 = HERE.parent / "neurohio-b2-explained"
MAIN = Path("/localhome/local-lintran/Coding/Deep_Learning_2026C_Project1")
TRAIN_STATS = MAIN / "cache/sources_ce1ae4ceb3b1_22_8_800_100_0.9_(3.8,5.2,0.2)_(0.1,0.05).json"


def refresh():
    page = json.loads((B2 / "src_data/page_data.json").read_text())
    keep = ("idx", "why", "label", "x", "src", "s0", "m_true", "m_hat")
    out = {"classes": page["classes"], "examples": [{k: e[k] for k in keep} for e in page["examples"] if not e["junk"]],
           "b2": {k: page[k] for k in ("guess_err_median", "recon_err_median", "hio_cfg")}}
    stats = json.loads(TRAIN_STATS.read_text())
    out["train"] = {k: stats[k] for k in ("n", "error_median", "error_p99", "share_trusted", "restarts", "n_hio", "n_er", "beta", "box")}
    (HERE / "src_data/inputs.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"refreshed src_data/inputs.json ({len(out['examples'])} examples)")


def build():
    data = json.loads((HERE / "src_data/inputs.json").read_text())
    data["measure"] = json.loads((HERE / "src_data/measure.json").read_text())
    html = (HERE / "src/template.html").read_text()
    style = "\n".join((p).read_text() for p in (B2 / "src/style.css", B2 / "src/extra.css", HERE / "src/hio.css"))
    html = html.replace("/*__STYLE__*/", style)
    html = html.replace("/*__DATA__*/", "const DATA = " + json.dumps(data, separators=(",", ":")) + ";")
    html = html.replace("/*__HIO__*/", (B2 / "src/hio.js").read_text())
    html = html.replace("/*__APP__*/", (HERE / "src/app.js").read_text())
    out = HERE / "hio_explained.html"
    out.write_text(html)
    print(f"wrote {out.name} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    if "--refresh" in sys.argv or not (HERE / "src_data/inputs.json").exists():
        refresh()
    build()
