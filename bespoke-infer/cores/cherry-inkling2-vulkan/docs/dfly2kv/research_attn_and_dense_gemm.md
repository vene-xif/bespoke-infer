# Prefill audit: attn_pf (275 ms) + dense GEMMs (344 ms)

Scope: `cherry-inkling2-vulkan`, 4096 tok, `--chunk 2048`, 96 visits (48 slot visits/chunk x 2 chunks). Hardware: RX 6900 XT (gfx1030), RDNA2, 80 CU, 512 GB/s, peaks FP32 23.04 TFLOPS, FP16 46.08 TFLOPS, INT8 dot4 ~92.16 TOPS. Model: Inkling-2 Mini, D=2304, 24 query heads, 8 KV heads, hd=128, SWA window=1024, extent=1024, core layers 6..17 run 3 passes.

## 1. attn_pf — 275.14 ms

### Full vs SWA split

Visits: 16 full-attention, 80 SWA (8 full slots/chunk x 2 chunks; 40 SWA slots/chunk x 2 chunks). n=2048 rows/visit. Query-key pairs:

- Full: 3 x 67,125,248 = 201,375,744 pairs; positions 0..4095, causal.
- SWA: 3 x 146,821,120 = 440,463,360 pairs; window 1024.
- Total: 641,839,104 query-key pairs.

Cost is dominated by per-pair work (score dot + value accumulate = 4 x 128 = 512 FLOPs), so split by pairs:

- Full: 275 x 201.38/641.84 = **86.3 ms**
- SWA: 275 x 440.46/641.84 = **188.7 ms**

For 4096 tok there is **no split-KV dispatch**: split gate is `window == 0 && (KVarN || maxkeys > 24576)`. Balanced KV recipe is all block formats (full slots q6_0/q5_0/q4_0/q4_1, SWA q8_0), so KVarN is false and maxkeys <= 4096 < 24576. Every visit is the unsplit path (grid.z = 1).

### FLOPs / bandwidth

- FLOPs: 641,839,104 pairs x 512 = **328.6 GFLOP** = **1.19 TFLOPS** (5.2% of 23.04 TFLOPS FP32 peak).
- KV cache bytes: full 67.13M keys x 179 B/key avg (slot mix: 3 x q6_0:q6_0 = 208, q5_0:q4_0 = 160, q5_0:q5_0 = 176, q5_0:q4_0 = 160, q5_0:q4_0 = 160, q4_1:q4_0 = 152; mean 179) = 12.0 GB; SWA 146.82M x 272 B = 39.9 GB; total KV **51.95 GB**.
- Relative-bias traffic: bias only for dist < 1024. Full: 29.36M row-key pairs x 3 heads = 88.09M query-key bias pairs x 64 B = 5.64 GB. SWA: 146.82M row-key pairs x 3 heads = 440.46M x 64 B = 28.19 GB. Total **33.83 GB**.
- Q read 0.34 GB, output partials 0.08 GB.
- Total traffic **86.20 GB** -> **313.4 GB/s** (61.2% of 512 GB/s). Memory-bound, not compute-bound.

### Occupancy / registers / LDS

- Workgroup: 256 threads = 4 waves (wave64) or 8 (wave32); RT = 21 rows x 3 heads x 4 lanes = 252/256.
- LDS (FP16=0, f32 staging): Ks 16 x 36 vec4 + Vs 16 x 36 vec4 = 18,432 B; Tb [63][17] float = 4,284 B; AKS/BKS/CVS 3 x 2 x 128 float = 3,072 B; total **~25,788 B** (~25.2 KiB). With 64 KiB LDS/CU this allows **2 workgroups/CU** on LDS alone.
- Register pressure is the real limiter: dead-end record cites **172 VGPRs pre-sched** on the scalar path (240 with DOT4), giving **1 workgroup/CU** on gfx1030. Occupancy is therefore VGPR-limited to ~1 WG/CU, not LDS-limited.

### Remaining attn_pf wins

| Idea | Mechanism / evidence | Projected savings |
|---|---|---|
| Reduce VGPRs to allow 2 WG/CU | Current 172 VGPRs -> 1 WG/CU. Splitting the 8-acc vec4 loop, hoisting fewer live values, or spilling `sc[16]` to LDS could double occupancy. DOT4 proved the opposite (240 VGPRs = +155 ms at 16k), so headroom is real. | 60-110 ms (20-40%) if occupancy doubles; risky, needs bit-exact check |
| KB 16 -> 32 | Halves softmax block count and barrier count; `sc[KB]` becomes 32 registers; LDS K/V staging doubles to ~51 KB, still under 64 KB but occupancy drops to 1 WG/CU on LDS. | 15-30 ms; may be net negative with occupancy loss |
| Wave32 for f32 path | Default wave64 for FP16=0. Wave32 doubles wave slots but staging is unchanged; untested on f32 path. | 5-15 ms (uncertain) |
| FP16 staging on (CHERRY_ATTN_PF_F16=1) | Halves K/V LDS traffic but ACO emits zero packed-f16 dot; dead-end measured -4.4% at 32k, under target. | ~12 ms (4.4% of 275) |
| Relative-bias table lookup | Replace 16-FMA dot + relb load per in-window key with a precomputed per-query bias vector; saves 33.8 GB relb traffic. Accuracy/cost tradeoff: 6.3M floats/query-dist table = 25 MB. | 10-20 ms |
| Larger RT via 2-lane query ownership | RT is capped at 21 by 256 threads x 4 lanes. Changing to 2 lanes/query (64 dims/lane) would allow RT=32 and better K reuse, but doubles per-thread register pressure and may reintroduce the DOT4 occupancy problem. | 10-25 ms if occupancy holds |
| Split full attention into 2 K-chunks at 4k | Would bound scan to ~2k and reduce partial merge? Already chunked at token level (2048). Extra K-split adds attn_merge work; likely net negative at 4k. | 0 to -10 ms (not recommended) |

Ranked best first: VGPR/occupancy, FP16 staging, bias lookup, KB32, wave32. Do not expect more than ~100 ms total without an occupancy win.

## 2. Dense GEMMs — 344.2 ms

Shapes (K x M): gate 2304 x 3072, q 2304 x 3072, o 3072 x 2304, k 2304 x 1024, v 2304 x 1024. n = 2048 rows/visit, 96 visits. Weights are Q8_0 (34 B/32 w). All use v5 tile RM=4 (TM=64), RN=8/4 (TN=128/64), TK auto 64 where divisible.

### Per-GEMM arithmetic

| GEMM | ms | MACs/visit | Total MACs | "FLOPs" (2x) | TOPS | Total bytes | GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| gate | 92.9 | 14.50B | 1391.6B | 2.783T | 29.96 | 3.70 GB | 39.9 |
| q | 90.7 | 14.50B | 1391.6B | 2.783T | 30.68 | 3.70 GB | 40.8 |
| o | 87.3 | 14.50B | 1391.6B | 2.783T | 31.88 | 3.29 GB | 37.7 |
| k | 36.9 | 4.83B | 463.9B | 0.928T | 25.14 | 1.61 GB | 43.7 |
| v | 36.4 | 4.83B | 463.9B | 0.928T | 25.49 | 1.61 GB | 44.3 |
| total | 344.2 | — | 5102.4B | 10.205T | 29.65 | 13.92 GB | 40.4 |

Bytes per GEMM = output (n x M x 4) + weights (M x K /32 x 34) + quantized X (n x K /32 x 40), all times 96 visits. Compute is INT8 v_dot4; compare to INT8 peak ~92 TOPS, so current utilization ~32%. Not memory-bound (40 GB/s vs 512 GB/s); compute/occupancy-bound.

### Remaining dense-GEMM wins

| Idea | Mechanism / evidence | Projected savings |
|---|---|---|
| Horizontal fusion Q+K+V+gate (K=2304) | All four share the same X and K. One dispatch with M=8192 reuses X staging and quantization once instead of 4 times; saves X traffic (3 of 4 X reads = ~1.7 GB) and 3 dispatches. Output writes unchanged. | 30-60 ms (9-17%) |
| Q+K+V fusion only (same K) | Less invasive; X reuse across q/k/v; gate stays separate because its output feeds attn_merge gating. | 15-30 ms |
| Shared X staging in existing group | x_quant_pf already hoists one X region per norm, but each GEMM still reads X from VRAM/LDS. A persistent X tile reused across the 4 GEMMs in the L1071 group would cut X reads without changing dispatch count. | 10-20 ms |
| Epilogue fusion into qkvr/norm | Outputs currently written as f32 then consumed by conv/qkvr. Fusing the next op into the GEMM epilogue avoids 8 GB of output round-trips across 96 visits. High complexity, correctness risk. | 15-30 ms if fully fused |
| Wider TN/TM tuning | Current TN=64/128, TM=64. Increasing TN to 256 or TM to 128 improves weight reuse but raises LDS; dead-end shows TK32 -> TK64 was +3.8 ms, so tile knobs matter. Needs paired A/B. | 5-15 ms |
| K-split for large M | split_k currently yields ks=1 for M>=2048 because rows*ks*2 > 2048. Raising the row cap or splitting K for gate/q/o (K=2304/3072) could increase parallelism at the cost of ksum merge. | 5-15 ms, merge overhead |
| Wave32 everywhere | v6 already uses wave32 pipes; ensure all dense paths (including any F32 fallback) use wave32. | 0-10 ms |
| Lower-precision / smaller weight format | Projections are already Q8_0; moving to Q4/Q5 (like KV) would halve weight traffic but weights are only ~2.7 GB total, so <10 ms and quality risk. | <10 ms |

Ranked best first: horizontal fusion, shared X staging, epilogue fusion, tile tuning, K-split. Fusion is the only lever with >20 ms credible savings because current dense GEMMs are compute-bound but spend significant time on repeated X loads and dispatch overhead.

## Combined outlook

- attn_pf: 275 ms -> plausible 175-225 ms with occupancy + staging wins; bias lookup adds another 10-20 ms.
- Dense GEMMs: 344 ms -> plausible 280-310 ms with horizontal fusion + shared X; epilogue fusion could push toward 250 ms.
- Total prefill 2.02 s -> roughly 1.85-1.95 s if only safe wins land; a genuine 1.7 s requires both an attn_pf occupancy breakthrough and dense fusion landing together.
