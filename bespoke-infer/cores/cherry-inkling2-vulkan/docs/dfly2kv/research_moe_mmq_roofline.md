# MoE MMQ roofline / ROI #15 research (cherry, gfx1030)

## Baseline and regression numbers

- Prefill 4096 tok: total 1,990 ms; MoE = 965.7 ms (48.5%): `gemm_gu_situ_q8` 652.13 ms + `gemm_down` 313.55 ms.
- ROI #15 persist (CHERRY_MOE_PERSIST=1): 878.6 + 509.4 = 1,388.0 ms, +422.3 ms (+43.7%) vs baseline.
- Model dims: D=2304, ff=1152, n_exp=128, top_k=8. Prefill n=4096 => pairs = 32,768.

## FLOPs / bandwidth (one prefill pass, all MoE layers represented by these dispatches)

- GU FLOPs: 4096 tok * 8 exp * 2 * (2*ff=2304 rows) * (K=D=2304) = 3.48e11 FLOP.
- Down FLOPs: 4096 * 8 * 2 * (M=D=2304) * (K=ff=1152) = 1.74e11 FLOP.
- Total 5.22e11 FLOP over 965.7 ms => ~540 GFLOP/s (GU 534, down 556). Compute-bound, not DRAM-bound.
- Weight bytes: GU IQ3_XXS ~0.383 B/weight -> 2.03 MB/expert, 260 MB all experts; down NVFP4 ~0.5 B/weight -> 1.33 MB/expert, 170 MB all. Active bytes per token 8*(2.03+1.33)=26.9 MB but experts reuse across the pass; measured bandwidth 0.4-0.5 GB/s, so L2/weight reuse, not DRAM, is the locality lever.

## Occupancy facts

- gemm_mmq_gu_q8_persist: dual accumulators `g_acc0[8][4]` + `g_acc1[8][4]` = 64 FP32 slots -> 240-248 VGPRs -> 1 WG/CU.
- Stripped single accumulator `g_acc[8][4]` = 32 slots -> <=128 VGPRs -> 2 WG/CU (same as non-persist baseline tile).
- Both paths keep LDS ~29-30 KiB (2 WG/CU ceiling) and 0 spills in the shipped tile.

## Straggler math (expert load imbalance)

- Pairs total = 4096 * 8 = 32,768. Per expert median = 32,768 / 128 = 256 pairs = 4 chunks at cap=64 (TN=64).
- Hot experts are 2-4x median => 8-16 chunks.
- Row tiles = 18 for both GU (ff/64) and down (D/128 with 128-row tiles; D/64? for v5 TN64 it is 2304/128=18). Persist grid is (row_tiles=18, n_exp=128): 18 WGs per expert, each WG loops `ecnt` chunks serially.
- If H=4 hot experts at 4x median: tail work after the median-4 chunk point = 4 * 18 * (16-4) = 864 chunk-WGs. Total work = 18 * 512 = 9,216 chunk-WGs. Tail fraction = 864 / 9,216 = 9.375%.
- If hot experts are only 2x median: tail = 4 * 18 * (8-4) = 288 => 3.125%.
- Persist's per-expert serial loop therefore imposes a 3-9% straggler floor even before occupancy effects. The non-persist path dispatches one WG per chunk (9,216 WGs) via dispatch_indirect, so the GPU scheduler balances chunk-level work and avoids the per-expert tail.

## Question 1: would single-accumulator persist beat baseline?

No. Stripping ROI #15 to one accumulator restores 2 WG/CU and removes the occupancy penalty, but it does not remove the expert-stationary serial chunk loop, so the 3-9% straggler floor remains.

- Persist (single-acc) predicted GU = 652.13 * 1.094 ≈ 713 ms in the 4x-hot case (or 652.13 * 1.031 ≈ 672 ms in the 2x-hot case); down similarly 313.55 -> ~342 ms (or ~323 ms).
- Predicted total ≈ 1,055 ms (4x hot) or ~995 ms (2x hot) vs 965.7 ms baseline. So single-acc persist is still slower or at best within noise, not a win.
- The dual-accumulator regression's +422 ms is dominated by the 1 WG/CU occupancy loss (roughly halving throughput), but the remaining straggler tail is a structural reason not to use persist even after fixing VGPRs. Baseline non-persist already has 2 WG/CU and chunk-level scheduling; keep it.

## Question 2: highest-ROI concrete optimizations (<=128 VGPRs, 0 spills, 2 WG/CU)

Evaluated candidates against the shipped tile (FLOPs above, compute-bound):

1. K-tiling TK 32 -> 64 with double buffering (decode two 32-blocks per stage, halve barrier count from ~72 to ~36 per WG). Highest plausible gain: 5-8% (≈35-55 ms on GU, 15-25 ms on down). Risk: Wi/Xi LDS doubles (8->16 packed ints), plus RW raw staging; must re-check <=32 KiB and VGPRs on hardware. The dense record (CHERRY_DENSE_TK32=1) showed smaller tiles lose 3.8 ms, so direction is right, but MoE raw staging may not fit.
2. L2 locality via expert-ordered worklist without persist tail: keep per-chunk WGs (non-persist), but pack all row-tiles/chunks of one expert contiguously and, where possible, use TN=128 (RN=8) for fused GU to halve chunk count. Plausible gain 3-6% (≈20-40 ms GU) from better Infinity-Cache reuse of 2-2.6 MB/expert weights; no straggler because chunks remain separate WGs. Risk: BUF=1 vs BUF=2 tradeoff for RN=8; must validate VGPRs stay <=128.
3. IQ3_XXS / NVFP4 VALU dequant reduction in stage_w (sign-mask/WT lookups, FP4_LUT, scale computation). Plausible gain only 3-5% (≈20-35 ms GU, 10-15 ms down) because stage_w is amortized per expert and per K-block, not per token; the dot loop is already dotPacked4x8EXT-bound. Worth doing only if shaderstats shows stage_w > ~25% of cycles.
4. Eliminating Xi/Xs LDS staging: not recommended. The activation tile is staged once per WG and reused across K; removing it turns cheap LDS reads into repeated global xq reads or extra packing in the dot loop. Expected <=2% and likely regression; keep staging.

Skeptical bottom line: with baseline already at 2 WG/CU and compute-bound ~540 GFLOP/s, no single micro-optimization clears 10% on GU or down. Realistic combined upside of (1)+(2)+(3) is 8-12% (≈80-120 ms total) only if all three land and compose; expect 5-8% in practice. A genuine +10% likely requires a larger algorithmic change (e.g., chunk-size/occupancy rebalance or routing-balance reduction of the 4x-hot tail), not shader micro-opts. Keep persist opt-in only for future A/B; do not make it default.