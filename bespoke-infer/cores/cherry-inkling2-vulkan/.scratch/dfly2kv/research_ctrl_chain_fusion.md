# Ctrl chain fusion research (cherry-inkling2-vulkan, prefill, non-prof production)

Scope: 4096 tok = 2 chunks x 2048, 384 visits/control, production defaults (no CHERRY_SPLITK_* / CHERRY_PF_CTRL_KSCAP overrides; CHERRY_PF_CTRL_GF_FUSED=1 and CHERRY_PF_MIX_FUSED=1 default on because !prof).

## Bytes and bandwidth

| kernel | visits | ms | bytes/visit | total bytes | GB/s (of 512) |
|---|---:|---:|---:|---:|---:|
| ctrl_down | 384 | 52.3 | 56.23 MB | 21.59 GB | 413 (81%) |
| ctrl_gf (fused) | 384 | 39.5 | 39.45 MB | 15.15 GB | 384 (75%) |
| ctrl (pre-norm) | 384 | 33.0 | 94.38 MB | 36.24 GB | 1096 (over) |

ctrl_down per-visit breakdown (gemm2, F32, ks=16, RM=4, grid (1,16,16), no x_quant): x 37.75 + W 1.18 + gsplit write 8.39 + gsplit read 8.39 + y 0.52 = 56.23 MB.
ctrl_gf per-visit breakdown (gemm2_gf fused, grid (18,32,1), ks=1): W_gain 0.59 + W_forget 0.59 + x(cgate) 0.52 + y_gain 18.00 + y_forget 18.00 = 39.45 MB.

Byte floors at 512 GB/s: ctrl_down 42.2 ms, ctrl_gf 29.6 ms. Headroom ~10 ms each, mostly dispatch/occupancy, not raw bytes.

## CHERRY_PF_CTRL_GEMM dead end (kernel-kb/deadends.md)

Attempt: dense gemm2 for the three F32 [64 x 2D] ctrl_down weights. Result: KL 1.096801 (wrong logits) and +10 ms over 4096 tok. Cause: GEMM reduction order differs from the shipped ctrl_down reader; logits diverge. Conclusion: a naive dense-GEMM swap for ctrl_down is not clean. Production already uses gemm2 for ctrl_down via pf_gemm_route with split-K (ks=16) and is correct; the dead end was a further/alternative GEMM variant, not the current path.

## Clean optimization availability

- ctrl_down: tiling already at ks=16 (default split_k). Lowering KSCAP 16->8 halves gsplit traffic (~7.8 ms saving) but drops to 128 WGs (~60% idle); occupancy risk (MAJOR-1). Vectorization already V4; f16 weights need bundle regeneration. Fusion with ctrl pre-norm via grid_sync (controls_opt P2) is bit-identical in principle but carries grid-sync residency risk and ~2-4 ms, not the full 10 ms gap.
- ctrl_gf: gain+forget already fused (gemm2_gf) in non-prof. Further fusion with ctrl_down blocked by cgate dependency. Output bandwidth (37.75 MB/visit) dominates; only ~10 ms headroom.

## Realistic savings

- ctrl_down: 0-8 ms (likely 3-5 ms if KSCAP=8 pans out); ctrl_gf: 0-5 ms. Combined ctrl chain (124.8 ms) -> ~5-12 ms (4-10%).
- Dead end rules out an easy dense-GEMM win. Bigger non-GEMM wins elsewhere: conv idle-WG (10-15 ms), situ_q8 utilization (5-6 ms). ctrl chain is memory-saturated-ish (413/384 GB/s); optimize work count, not memory tuning.
