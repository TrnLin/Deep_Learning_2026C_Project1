"""Summarize strict 100-epoch 3-seed fair benchmarks with paired 95% t-intervals and 3-seed ensembles."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from p1.config import CLASSES, JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split
from p1.phase import sources_for_part


def thin_axis(g):
    rows, cols = np.mgrid[0:32, 0:32].astype(np.float32)
    mass = np.maximum(g.sum(axis=(1, 2)), 1e-12)
    mr = (g * rows).sum(axis=(1, 2)) / mass
    mc = (g * cols).sum(axis=(1, 2)) / mass
    dr, dc = rows[None] - mr[:, None, None], cols[None] - mc[:, None, None]
    a = (g * dr * dr).sum(axis=(1, 2)) / mass
    b = (g * dc * dc).sum(axis=(1, 2)) / mass
    c = (g * dr * dc).sum(axis=(1, 2)) / mass
    disc = np.maximum((a + b) ** 2 / 4 - (a * b - c ** 2), 0.0)
    return np.sqrt(np.maximum((a + b) / 2 - np.sqrt(disc), 0.0))

T_CRIT_2 = 4.302652729911275  # t_{df=2, 0.975}


def paired_ci(vals, ref):
    d = (np.asarray(vals, dtype=float) - np.asarray(ref, dtype=float)) * 100.0
    m = float(d.mean())
    half = float(T_CRIT_2 * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
    return {"mean_pp": round(m, 3), "lo_pp": round(m - half, 3), "hi_pp": round(m + half, 3), "sig": bool((m - half) > 0)}


def main():
    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)
    yv = y[split.val]
    junk = junk_scores_for_split(X, letters, split)
    clean_v = junk["val"] <= JUNK_THRESHOLD
    va_src = sources_for_part(X, split, "val")
    hidden_v = clean_v & (thin_axis(va_src["sources"]) < 1.45)
    f_idx, k_idx = CLASSES.index("f"), CLASSES.index("k")

    # Exact logged 100-epoch baseline from results/runs.jsonl
    base_ids = {
        19: "20261120-172448_cnn_base_7abc102c",
        20: "20261120-172956_cnn_base_7921e7e5",
        21: "20261120-172956_cnn_base_3b2c2f83",
    }
    base_rows = {}
    for line in Path("results/runs.jsonl").open():
        r = json.loads(line)
        for s, rid in base_ids.items():
            if r.get("run_id") == rid:
                base_rows[s] = r
    base_all = [base_rows[s]["val"]["acc_all"] for s in (19, 20, 21)]
    base_nj = [base_rows[s]["val"]["acc_nonjunk"] for s in (19, 20, 21)]

    # Load 100-ep fair results
    by_tag = defaultdict(dict)
    for line in Path("results/research_100ep_fair.jsonl").open():
        r = json.loads(line)
        by_tag[r["tag"]][r["seed"]] = r

    # Load 200-ep reference from research_final_summary.json
    ref200 = json.loads(Path("results/research_final_summary.json").read_text())

    summary = {
        "baseline_100ep_protocol": {
            "seeds": [19, 20, 21],
            "all_seeds": base_all,
            "all_mean": float(np.mean(base_all)),
            "nj_seeds": base_nj,
            "nj_mean": float(np.mean(base_nj)),
            "params": 157609,
        },
        "runs": {},
    }

    hdr = (
        f"{'Tag':<22} {'Ep':>3} {'Params':>7} | {'All%':>6} {'ΔAll(95%CI)':>18} | "
        f"{'NJ%':>6} {'ΔNJ(95%CI)':>18} | {'NoH1%':>6} {'CE':>6} | {'EnsAll':>6} {'EnsNJ':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    print(
        f"{'baseline_cnn_base_w32':<22} {100:>3} {157609:>7,d} | {np.mean(base_all)*100:6.2f} {'(reference)':>18} | "
        f"{np.mean(base_nj)*100:6.2f} {'(reference)':>18} | {'—':>6} {'0.1617':>6} | {'87.56':>6} {'96.08':>6}"
    )

    order = [
        "base_w32_100ep_ema",
        "base_w32_200ep_ema",
        "a1_exact_protocol",
        "a1_proto_noise",
        "a1_base_phys_100ep",
        "a2_exact_protocol",
        "a2_proto_noise",
        "a2_nolu_noise_100ep",
        "a2_rob_lupi_100ep",
        "b2_nhio_153k_100ep",
        "b3_nhio_225k_100ep",
    ]
    for tag in order:
        if tag not in by_tag:
            continue
        seeds_map = by_tag[tag]
        seeds = sorted(seeds_map.keys())
        rows = [seeds_map[s] for s in seeds]
        all_s = [r["acc_all"] for r in rows]
        nj_s = [r["acc_nonjunk"] for r in rows]
        nh_s = [r["acc_no_h1"] for r in rows]
        ce_s = [r["ce_nonjunk"] for r in rows]
        fk_s = [r["errs_fk"] for r in rows]
        oth_s = [r["errs_other"] for r in rows]
        ep = rows[0]["epochs"]
        params = rows[0]["params_trainable"]

        d_all = paired_ci(all_s, [base_rows[s]["val"]["acc_all"] for s in seeds])
        d_nj = paired_ci(nj_s, [base_rows[s]["val"]["acc_nonjunk"] for s in seeds])

        # 3-seed ensemble
        prob_paths = [Path(f"runs/research/fair100_{tag}_s{s}/val_probs.npy") for s in seeds]
        ens_info = None
        if all(p.exists() for p in prob_paths):
            p_ens = np.mean([np.load(p) for p in prob_paths], axis=0)
            pred = p_ens.argmax(1)
            wrong = clean_v & (pred != yv)
            fk = wrong & ~hidden_v & (((yv == f_idx) & (pred == k_idx)) | ((yv == k_idx) & (pred == f_idx)))
            oth = wrong & ~hidden_v & ~fk
            ens_info = {
                "acc_all": float((pred == yv).mean()),
                "correct_all": int((pred == yv).sum()),
                "acc_nonjunk": float((pred[clean_v] == yv[clean_v]).mean()),
                "correct_nonjunk": int((pred[clean_v] == yv[clean_v]).sum()),
                "acc_no_h1": float((pred[clean_v & ~hidden_v] == yv[clean_v & ~hidden_v]).mean()),
                "ce_nonjunk": float(-np.log(np.clip(p_ens[clean_v, yv[clean_v]], 1e-7, 1.0)).mean()),
                "errs_total": int(wrong.sum()),
                "errs_fk": int(fk.sum()),
                "errs_other": int(oth.sum()),
            }

        summary["runs"][tag] = {
            "epochs": ep,
            "seeds": seeds,
            "params": params,
            "all_seeds": all_s,
            "all_mean": float(np.mean(all_s)),
            "nj_seeds": nj_s,
            "nj_mean": float(np.mean(nj_s)),
            "noh1_mean": float(np.mean(nh_s)),
            "ce_mean": float(np.mean(ce_s)),
            "fk_mean": float(np.mean(fk_s)),
            "oth_mean": float(np.mean(oth_s)),
            "delta_all_vs_base100": d_all,
            "delta_nj_vs_base100": d_nj,
            "ensemble": ens_info,
        }
        da_str = f"{d_all['mean_pp']:+.2f}[{d_all['lo_pp']:+.2f},{d_all['hi_pp']:+.2f}]"
        dn_str = f"{d_nj['mean_pp']:+.2f}[{d_nj['lo_pp']:+.2f},{d_nj['hi_pp']:+.2f}]"
        ea = f"{ens_info['acc_all']*100:6.2f}" if ens_info else "     —"
        en = f"{ens_info['acc_nonjunk']*100:6.2f}" if ens_info else "     —"
        print(
            f"{tag:<22} {ep:>3} {params:>7,d} | {np.mean(all_s)*100:6.2f} {da_str:>18} | "
            f"{np.mean(nj_s)*100:6.2f} {dn_str:>18} | {np.mean(nh_s)*100:6.2f} {np.mean(ce_s):6.4f} | {ea} {en}"
        )

    # Also compute exact 200ep vs 100ep paired delta for models that have both!
    pairs_200 = {
        "base_w32_ema": (summary["runs"].get("base_w32_100ep_ema"), summary["runs"].get("base_w32_200ep_ema")),
        "A1_base_phys": (summary["runs"].get("a1_base_phys_100ep"), ref200["champions_3seed"].get("A1_base_phys_159k")),
        "A2_rob_lupi": (summary["runs"].get("a2_rob_lupi_100ep"), ref200["champions_3seed"].get("A2_polar_lupi_rob_243k")),
        "B2_nhio_153k": (summary["runs"].get("b2_nhio_153k_100ep"), ref200["champions_3seed"].get("B2_nhio_153k_pro")),
        "B3_nhio_225k": (summary["runs"].get("b3_nhio_225k_100ep"), ref200["champions_3seed"].get("B3_nhio_225k_pro")),
    }
    summary["epoch_delta_200_minus_100"] = {}
    print("\n--- Exact Paired Epoch Effect: 200 ep minus 100 ep (same 3 seeds: 19, 20, 21) ---")
    for name, (r100, r200) in pairs_200.items():
        if r100 and r200 and len(r100["nj_seeds"]) == 3 and len(r200["nj_seeds"]) == 3:
            da = paired_ci(r200["all_seeds"], r100["all_seeds"])
            dn = paired_ci(r200["nj_seeds"], r100["nj_seeds"])
            summary["epoch_delta_200_minus_100"][name] = {"delta_all": da, "delta_nj": dn}
            print(
                f"{name:<16}: ΔAll={da['mean_pp']:+.2f} [{da['lo_pp']:+.2f}, {da['hi_pp']:+.2f}] | "
                f"ΔNJ={dn['mean_pp']:+.2f} [{dn['lo_pp']:+.2f}, {dn['hi_pp']:+.2f}]"
            )

    Path("results/research_100ep_fair_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nWrote results/research_100ep_fair_summary.json")


if __name__ == "__main__":
    main()
