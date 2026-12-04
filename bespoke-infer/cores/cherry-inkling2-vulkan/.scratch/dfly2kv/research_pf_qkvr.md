# qkvr (qkvr.comp) — 258 GB/s diagnosis (cherry-inkling2-vulkan)

Scope: prefill, KV=0 (conv_kv_fused owns K/V), rot=0, emu=0, qrows=1. 96 visits, 8.15 GB total, 31.64 ms.

## Why only 258 GB/s (50% of 512)

Evidence (RADV `RADV_DEBUG=shaderstats,nocache`, WGS=64 KV=0 variant):
- 24 VGPR, 0 spills, 0 scratch, 32 subgroups/SIMD, 378 instr, 22 VMEM clauses, 0 LDS.
- VGPR is not the limit; the kernel is tiny per workgroup.

Root causes:
1. **Workgroup granularity.** One WG = one wave64 = one (row, head). Q arm 128 dims = 2 floats/lane (1.5 KB memory/WG); R arm 16 dims = 4 lanes active, 75% lane idle. Total 131,072 WGs/dispatch (2048 rows × 64 heads). Scheduling/transaction overhead dominates; per-WG memory too small to amortize.
2. **Wasted no-op K/V WGs.** KV=0 compiles out the 24..39 branch, but grid.y stays 64, so 16 WGs/row (25%) launch, check `KV != 0`, and exit with no memory work.
3. **R-arm lane waste.** 24 R heads × 16 dims run as 24 full wave64 WGs with 48 idle lanes and partial 64-byte transactions.
4. **Scalar loads are secondary.** `F32.v[]` (align 4) gives 22 VMEM clauses/head; partition (t, t+64) prevents per-lane vec2, so vectorization is marginal, not the lever.

## Proposed concrete optimization

Package (all bit-exact-gated, `selftest --filter qkvr_rows`):

A. **Default-enable 4-row (WGS=256).** Flip `qkvr_4row()` default 0→1 (or remove the 64-thread path). Shaderstats: still 24 VGPR, 0 spills, 0 LDS, 32 waves/SIMD; WG count 131,072→32,768 per dispatch. Saves 5–8 ms (launch + occupancy).

B. **Trim KV=0 grid 64→48 heads.** In shader, remap when compile-time `KV == 0u`:
```
uint head = gl_WorkGroupID.y;
if (KV == 0u && head >= 24u) head += 16u;   // 24..47 -> 40..63
```
Engine dispatch: grid.y = kv_fuse ? 48 : 64. Kills the 16 no-op K/V WGs/row (25%). Saves 6–8 ms. Update selftest grid.y for kv=0 from 64 to 48.

C. **Pack R heads 4 per wave (optional, follow-up).** 24 R WGs/row → 6 WGs, each 4 heads × 16 dims = 64 lanes fully active. Saves ~2–3 ms. Budget: ≤28 VGPR, 0 LDS; reductions confined to 16-lane groups via subgroup shuffles.

D. **Vectorize only qclip (minor).** qclip base is wave-uniform; load `vec4` into 4 lanes? Keep ≤ current 24 VGPR; expected <1 ms. Do not re-partition Q (would break fwht).

Combined realistic savings: 8–12 ms (package A+B); +2–3 ms if C lands. Target ~20–24 ms (340–410 GB/s), approaching the 15.9 ms roofline only if C+D also land.

## VGPR / LDS budget

- Current 4-row path: 24 VGPR, 0 spills, 0 LDS, 32 waves/SIMD.
- Keep any new code ≤32 VGPR and ≤512 B LDS to preserve occupancy; no barriers added on the default (rot=0) path.
- R-packing must stay ≤28 VGPR and 0 LDS.