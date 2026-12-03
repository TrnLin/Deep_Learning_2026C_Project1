"""Assemble neurohio_b2_explained.html from src/ and src_data/.

    python3 build.py            # rebuild the page from src_data/ (no TensorFlow needed)
    python3 build.py --refresh  # also re-copy the result files from the research worktree into src_data/

src_data/page_data.json comes from extract.py (needs TensorFlow, the model and the dataset; see its docstring).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESEARCH = Path("/localhome/local-lintran/.t3/worktrees/Deep_Learning_2026C_Project1/t3-5f7f5d1e-09e661e0b98caed8")


def refresh():
    rows = [json.loads(l) for l in (RESEARCH / "results/research_100ep_fair.jsonl").read_text().splitlines() if l.strip()]
    summary = json.loads((RESEARCH / "results/research_100ep_fair_summary.json").read_text())
    shift = json.loads((RESEARCH / "results/research_100ep_shift_robustness_final.json").read_text())
    timing_rows = [json.loads(l) for l in (RESEARCH / "results/research_neuro_hio.jsonl").read_text().splitlines() if l.strip()]
    final = json.loads((RESEARCH / "results/research_final_summary.json").read_text())
    b2 = [r for r in rows if r["tag"] == "b2_nhio_153k_100ep"]
    cpu = [r for r in timing_rows if r["preset"] == "v3_153k_pro"]
    out = {
        "b2_seeds": [{k: r[k] for k in ("seed", "acc_all", "acc_nonjunk", "correct_all", "errs_fk", "train_seconds")} for r in b2],
        "cnn_seeds": {"seeds": summary["baseline_100ep_protocol"]["seeds"], "acc_all": summary["baseline_100ep_protocol"]["all_seeds"],
                      "acc_nonjunk": summary["baseline_100ep_protocol"]["nj_seeds"]},
        "delta_all": summary["runs"]["b2_nhio_153k_100ep"]["delta_all_vs_base100"],
        "delta_nj": summary["runs"]["b2_nhio_153k_100ep"]["delta_nj_vs_base100"],
        "fk_mean_b2": summary["runs"]["b2_nhio_153k_100ep"]["fk_mean"],
        "shift": [{"name": c["name"], "family": c["family"], "level": c["level"],
                   "cnn": c["accuracy"]["base100"], "b2": c["accuracy"]["b2_153k100"]} for c in shift["conditions"]],
        "shift_n": shift["n_images"],
        "cpu_ms_b2": [r["cpu_ms"] for r in cpu], "cpu_ms_cnn": final["baseline"]["cpu_ms"],
    }
    # 2026-11-30: the adopted Reader fine-tune replaces the original weights. Seed scores come from extract_seeds.py,
    # the 13-condition stress test from eval_shift_robustness_research.py run on both B2 versions (this repo's results/).
    ft = json.loads((HERE / "src_data/finetune_seeds.json").read_text())
    shift_ft = json.loads((REPO / "results/b2-finetune-shift-robustness.json").read_text())
    out["b2_orig_seeds"] = out["b2_seeds"]
    train_s = {r["seed"]: r["train_seconds"] for r in out["b2_seeds"]}
    out["b2_seeds"] = [{k: r[k] for k in ("seed", "acc_all", "acc_nonjunk", "correct_all", "errs_fk")} | {"train_seconds": train_s[r["seed"]]}
                       for r in ft]
    cnn = out["cnn_seeds"]
    out["delta_all"] = paired_ci([r["acc_all"] for r in ft], cnn["acc_all"])
    out["delta_nj"] = paired_ci([r["acc_nonjunk"] for r in ft], cnn["acc_nonjunk"])
    out["fk_mean_b2"] = sum(r["errs_fk"] for r in ft) / len(ft)
    out["shift"] = [{"name": c["name"], "family": c["family"], "level": c["level"], "cnn": c["accuracy"]["base100"],
                     "b2": c["accuracy"]["b2_finetuned"], "b2_orig": c["accuracy"]["b2_153k100"]} for c in shift_ft["conditions"]]
    out["shift_n"] = shift_ft["n_images"]
    (HERE / "src_data/results.json").write_text(json.dumps(out, indent=1))
    print("refreshed src_data/results.json")


def paired_ci(vals, ref, t_crit=4.303):
    """Same as summarize_100ep_fair.paired_ci: seed-paired differences, t interval with 2 degrees of freedom."""
    d = [100.0 * (a - b) for a, b in zip(vals, ref)]
    m = sum(d) / len(d)
    sd = (sum((x - m) ** 2 for x in d) / (len(d) - 1)) ** 0.5
    half = t_crit * sd / len(d) ** 0.5
    return {"mean_pp": round(m, 3), "lo_pp": round(m - half, 3), "hi_pp": round(m + half, 3), "sig": bool(m - half > 0)}


def build():
    src = HERE / "src"
    data = json.loads((HERE / "src_data/page_data.json").read_text())
    data["results"] = json.loads((HERE / "src_data/results.json").read_text())
    data["L"] = json.loads((HERE / "src_data/layers_detail.json").read_text())
    data["timing"] = [json.loads(l) for l in (HERE / "src_data/timing.json").read_text().splitlines() if l.strip()]
    html = (src / "template.html").read_text()
    html = html.replace("/*__STYLE__*/", (src / "style.css").read_text() + "\n" + (src / "extra.css").read_text())
    html = html.replace("/*__DATA__*/", "const DATA = " + json.dumps(data, separators=(",", ":")) + ";")
    html = html.replace("/*__HIO__*/", (src / "hio.js").read_text())
    html = html.replace("/*__APP__*/", "\n".join((src / n).read_text() for n in ("app_core.js", "app_sections.js", "app_layers.js", "app_arch.js", "app_results.js")))
    out = HERE / "neurohio_b2_explained.html"
    out.write_text(html)
    print(f"wrote {out.name} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    if "--refresh" in sys.argv or not (HERE / "src_data/results.json").exists():
        refresh()
    build()
