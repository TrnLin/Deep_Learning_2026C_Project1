# Final check of the overnight-search write-up (Opus 5.5, 2026-11-25)

CPU only; own code on `results/runs.jsonl`, `research/out/*`, `val_pred.npy`; hold-out not read. Every `_fv_` probability file reproduces its stored `correct`.

## Checked items

| Item | Verdict |
|---|---|
| Pipeline rows: seeds 19–24 present (w24: 19–21), all deterministic, same split, five `src_*` settings; width and convs (2,2,1)/(2,1,1)/w24 (2,1,1) as stated | OK |
| Means 87.30 / 87.50 / 87.45 / 87.39; params 157,609 / 120,617 / 71,457; MACs 28.6 / 19.2 / 10.9 M | OK |
| Paired +0.20 [−0.05, +0.44], +0.14 [+0.02, +0.27], +0.09 [−1.13, +1.31]; (2,1,1)−(2,2,1) −0.05 [−0.32, +0.22] | OK |
| CPU 603 / 623 / 504 / 359 ms, GPU 49.7 / 49.7 / 44.4 / 38.8 ms (median of per-run medians) | OK |
| −23% params (23.5), −33% MACs (33.0), −16% CPU (16.4) | OK |
| Seed-19 run `…6ab9713c`, 3,945 | OK |
| CV table, all 8 rows and intervals; (2,1,1)−(2,2,1) −0.04 [−0.22, +0.15]; w24 −0.20 vs (2,2,1) | OK |
| GAP: −0.20 (100 ep, 3 seeds), −0.39 [−0.62, −0.17] (6 seeds) | OK |
| GAP on (2,1,1): NOTES "87.19% (4 seeds)" | **MISMATCH**: seeds 22–24 finished at 15:11–15:16. Correct: **87.17% (6 seeds), −0.38 [−0.65, −0.11]** |
| Equal-steps curve 87.35 / 87.30 / 87.51; epochs 87.12 / 87.51 / 87.60 / 87.58; +0.01 / −0.01 | OK |
| Rejected labels: 102 of 18,785 (0.54%), mask reproduces; val +0.15 [−0.06, +0.37]; CV +0.09 [−0.07, +0.25] / +0.09 [−0.09, +0.26] | OK |
| f/k table (57.3 / 53.8 / 54 / 52.3 / 51 / 47 of 901; 30 always wrong); threshold shift 87.23 → 87.19 | OK |
| "Every model … 47 to 57 f/k errors" (page, plan) | **MISMATCH**: `base_nd` has 59.3 and `s_w16_e300` 60.3. Range is **47–60** |
| Error split 400 / 22 / 54 / 88 of 564 (469 junk, 69 right) | OK |
| Page: junk "69 right, as chance predicts" | **MISMATCH**: chance is ≈53 ; 69 is ~2.3 SD above |
| Distillation, SAM, aux, augmentation, regularisation, half-plane, timg (NOTES) | OK |

## Wording problems

1. **"+0.15" / "+0.14 [+0.02, +0.27]"**: the interval comes from 6 seeds on the same 4,500 images. My paired image bootstrap gives [−0.05, +0.33], and a seed-plus-image bootstrap gives [−0.13, +0.42] (P ≤ 0 ≈ 0.15). On validation alone, the headline gain is not significant.
2. **ADR "same accuracy"** for the full 300-epoch model should be "not shown to differ". Its point estimate is higher in both the pipeline (+0.05) and CV (+0.04).
3. **"plateau(s) after 300 epochs"**: this rests on 3 non-deterministic seeds of the (2,2,1) model only, with intervals ±0.25 and ±0.41. Write "no further gain shown".
4. **"within about 0.2 points … the seed-to-seed spread"** (page) and **"within about 0.2 points, 3 seeds"** (plan) contradict NOTES ("3 seeds cannot detect effects below ~0.45"). Several ideas fall outside 0.2 (teachers T2 +0.34, digit CNN −0.36, GAP −0.39).
5. **"Training on train + validation would add about 0.1 points at most"** (NOTES, page): 75 → 100% gave +0.21; extrapolating to +24% data gives ≈ +0.15.
6. **ADR "width 24 … 0.20 below width 32 in CV"**: that is against (2,2,1). Against the proposed (2,1,1) it is −0.16 [−0.35, +0.03].
7. **Page "12 to 15 minutes instead of 4 to 5"** is extrapolated (3 × 4.1 min); logged 300-epoch runs took 15–32 min under shared load.
8. **CPU −16%** is fine as "about" (per-run timings vary ±8%; against the 300-epoch full model it is 19%).

## Assessment

The 300-epoch part replicates across three sources: research validation +0.39, deterministic pipeline +0.20 (6/6 seeds) and CV +0.30. That is a real but small gain, probably 0.15–0.3 points. Dropping one convolution shows no accuracy loss, but the point estimates (−0.05 pipeline, −0.04 CV) lean against it, and a 0.2-point loss is not excluded. The proposal's own gain over the current recipe (+0.14 pipeline, +0.26 CV) is consistent across sources but not significant on validation alone once image sampling is counted. It also shrank from the research runs (+0.43 against `base_nd`), which is the expected winner's curse after ~60 configurations on the same 4,500 images. Adoption is defensible as "likely +0.1–0.25 points with a clearly smaller, faster model", not as a demonstrated improvement. The strongest argument against it: if accuracy is the first-ranked criterion, the best-supported change is 300 epochs alone, without the architecture change. And the whole gain is about one-third of the standard error of a single hold-out score (≈0.5 points), so it cannot be confirmed on the hold-out, while it still costs a re-export, retraining, report rewrites and a second look at the hold-out.
