# Prefill Tier-3 Non-GEMM Hotspots (cherry-inkling2-vulkan)

Scope: 4096 tok = 2 chunks × 2048 (NMAX). n=2048/chunk, D=2304, 24 layers, 3 passes; pass2/3 slots carry messages. Roofline 512 GB/s (GDDR6/Infinity Cache). All bytes = global device memory (shared/LDS excluded).

## ctrl (ctrl.comp) — 33.05 ms, 384 visits

Dispatch profile (prefill: grouped=false because n>NMAX-group threshold, so per-control mode0 pre + mode1 post):
- 192 mode0 pre dispatches: grid (2048,2,1), 256 threads/WG. Each WG = one (row,half); reads 2·D floats (cur or msg), writes 2·D floats (g half). 75.5 MB/dispatch.
- 192 mode1 post dispatches: grid (2048,1,1), 256 threads/WG. Each WG reads cur,msg,gain,forget,w (5D) and writes out (D). 113.2 MB/dispatch.
- Total bytes: **36.24 GB** (14.50 GB mode0 + 21.74 GB mode1).
- Effective: **1096 GB/s (214% of 512)** → ALREADY OVER ROOFLINE; not memory-bound. Dominated by compute (tanh, sqrt, wg_sum) + launch overhead. 4 subgroups/WG, ~2 barriers/dispatch (wg_sum).
- Optimizations:
  - Batch pre-norm across the 3 attention controls (mode2) for prefill: 3 mode0 dispatches→1, save ~96 dispatches (~2-4 ms) but needs grouped path unlocked for n>NMAX and correctness re-verify (L-020 race history).
  - Batch post combine across 3 controls (ctrl_post_packed) for prefill: 3 mode1 dispatches→1, save ~96 dispatches (~4-7 ms); gain/forget GEMMs stay sequential.
  - Vectorize mode0/mode1 loads to float4 (currently scalar F32.v[i]); reduces instruction count, marginal.
- Flag: ≥80% roofline (over). Gains must come from reducing dispatch count/work, not memory tuning.

## qkvr (qkvr.comp) — 31.64 ms, 96 visits

- Prefill defaults: KV=0 (conv_kv_fused owns K/V), rot=0, emu=0, qrows=1. Dispatch grid (2048,64,1), 64 threads/WG (1 wave64), 0 barriers.
- Per dispatch: Q arm 24 heads×128 (read Q 3072 + qclip 3072, write Q 3072) + R arm 24 heads×16 (read R 384 + rclip 384, write R 384). = 6912 floats read + 3456 written per row × 2048 rows.
- Per dispatch **84.9 MB**; 96 visits → **8.15 GB** total.
- Effective: **258 GB/s (50% of 512)** → headroom; likely compute/launch-bound, not memory-saturated.
- Optimizations:
  - Enable qkvr_4row (CHERRY_QKVR_4ROW=1, already implemented, default off): 4 rows/WG, dispatches 96→24; better occupancy and coalescing; est. 5-8 ms (launch + occupancy).
  - Trim wasted grid: KV=0 still launches 16 K/V head workgroups that no-op; reduce grid.y 64→48 (Q 24 + R 24); est. ~20-25% of kernel time ≈ 6-8 ms.
  - Vectorize clip_head to float4 loads/stores; minor.
- Flag: below 80% roofline; geometry/occupancy fixes are the lever.

## attn_merge (attn_merge.comp) — 16.23 ms, 96 visits

- Prefill: G3H=1 (grid (2048,8,1), 128 threads/WG, 2 waves), C1=1 only for 8 full-attention chunk1 visits (single-chunk fast path), C1=0 otherwise. rot&4=0, xq_o=0 (prefill). Barriers: wg_max (2) + 2 phase barriers per head ×3 heads ≈ 12/WG.
- Per visit global bytes: part reads (max+sum+128 acc per head per chunk) + gate read + dst write. nch: full chunk1 nch=1 (8 visits, 75.9 MB), full chunk2 nch=2 (8 visits, 101.4 MB), SWA nch=4 (80 visits, 152.6 MB).
- Total bytes: **13.62 GB**.
- Effective: **839 GB/s (164% of 512)** → OVER ROOFLINE; memory-saturated (cached) / barrier-heavy. Gains from reducing bytes (chunk count) or barriers.
- Optimizations:
  - Raise SWA chunk min 256→512/1024 (currently 4 chunks of 256): nch 4→2/1, bytes 152.6→101.4/75.9 MB per SWA visit; est. 4.9-7.3 ms across 80 visits. Verify exactness (attn3 chunk grouping).
  - Extend single-chunk fast path (C1) to more visits (currently 8/96) to skip cm/ce reduction; modest.
  - Vectorize acc reads (per-lane strided floats) to float4; minor.
- Flag: ≥80% roofline. Reduce chunk count/work, not memory tuning.

## Summary

| kernel | visits | bytes | ms | eff GB/s | % of 512 | over 80%? |
|---|---|---|---|---|---|---|
| ctrl | 384 | 36.24 GB | 33.05 | 1096 | 214% | yes |
| qkvr | 96 | 8.15 GB | 31.64 | 258 | 50% | no |
| attn_merge | 96 | 13.62 GB | 16.23 | 839 | 164% | yes |
| total | 576 | 58.01 GB | 80.92 | — | — | — |

Tier-3 total 80.9 ms. Realistic combined savings if all levers land: ~15-25 ms (ctrl dispatch batching 6-11, qkvr geometry 10-15, attn_merge chunk reduction 5-7), subject to correctness re-verification (L-003/L-020/L-022 acceptance bands). ctrl and attn_merge are already at/over roofline: optimize work count, not memory.