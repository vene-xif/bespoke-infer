# Wave32 audit — cherry-inkling2 hot shaders

Method: static read of all 9 `.comp` files + compile-only `RADV_DEBUG=shaderstats` on the RX 6900 XT (03:00.0), each shader built twice via a throwaway `/tmp` harness calling `Gpu::pipe` (wave64) and `Gpu::pipe_w32` (requiredSubgroupSize=32). No repo files edited; no service/model/KV touched. All 18 pipelines compiled; 0 spills and 0 scratch in every build.

## Shaderstats (wave64 → wave32)

| shader | VGPRs | Subgroups/SIMD | LDS | code | spills | wave32-safe? |
|---|---|---|---|---|---|---|
| attn3 | 120 → **128** | 8 → 8 | 22528 | 29892 → 28896 | 0 / 0 | **NO** (see below) |
| attn_merge | 72 → **64** | 14 → 14 | 9216 | 2508 → 2628 | 0 / 0 | **YES** |
| x_quant | 24 → 32 | 32 → 16 | 0 | 712 → 712 | 0 / 0 | **YES** |
| qkvr | 24 → **64** | 32 → 16 | 1024 | 3300 → 4048 | 0 / 0 | **NO** when rot active |
| kvq | 32 → 64 | 32 → 16 | 0 | 2264 → 2244 | 0 / 0 | **YES** |
| rmsnorm | 32 → 64 | 32 → 16 | 1024 | 2536 → 2636 | 0 / 0 | **YES** |
| situ | 8 → 16 | 32 → 16 | 0 | 408 → 408 | 0 / 0 | **YES** |
| conv | 16 → 16 | 32 → 16 | 0 | 4748 → 4784 | 0 / 0 | **YES** |
| conv_kv_fused | 24 → 32 | 32 → 16 | 0 | 5220 → 5220 | 0 / 0 | **YES** |

SGPRs 108 in every build. Only `attn_merge` drops VGPRs; **no** shader gains RADV-reported occupancy (7 lose resident subgroups, 2 unchanged). No shader has spills to drop. Caveat: attn_pf FP16=1 stats are identical W64/W32 (128 VGPR, 8 subgroups/SIMD) despite its 1.21x win, so shaderstats does not predict runtime — every candidate still needs a gate A/B.

## Ranked recommendation

1. **`attn_merge` — wire `pipe_w32` behind a toggle, A/B next.** 100% wave32-safe: `wg_max`/`wg_sum` use `gl_NumSubgroups` cross-subgroup LDS; the 128-thread Hadamard is shared-memory + barriers; no `subgroupShuffleXor` at all. Only shader with a VGPR drop (72→64), 0 spills, LDS and occupancy unchanged. Cost: +120 B code, +21 instructions. Lowest risk, only measurable register win.

2. **`attn3` — fix two wave64-sized arrays first; then re-audit and gate. Do not wire as-is.** `red[3][4]` (line 35) is written at `red[h][gl_SubgroupID]` (364, 381) and folded only over 0..3 (367, 384); `NSUB=4` (29) sizes `acc2[4][16][24]` (37) but phase 3 writes `acc2[gl_SubgroupID]` (518) and folds `gl_NumSubgroups` (525). Wave32 has 8 subgroups per 256-thread WG → OOB writes and lost partials. `QBS[2][8][3]` (52), the guarded `subgroupShuffleXor(x,32)` (513) and the 16-max shuffle tree in `dump_mass` are already size-safe. Fix = size both arrays for 8 and fold all subgroups; then recompile/validate/oracle. Potential: −996 B code, −144 instructions in W32, LDS-limited occupancy (8) unchanged — worth the fix only if an A/B pays.

3. **`qkvr` — no-go with production KV recipes.** `fwht()` (35–40) does `subgroupShuffleXor(..., st)` for `st=32`, undefined on a 32-lane subgroup, and the 128-dim head is held 64 lanes × 2 dims (one wave64); wave32 splits it across two subgroups with no cross-wave exchange. `rot_mask` (engine.rs:615–628) turns rotation on for nibble formats 2..6 and KVarN formats ≥12, i.e. the deployed low-bit bundles. Base clip/V-norm and the emu q8_0 path (max shuffle 16, `wg_sum`) are safe with `rot=0`, but stats are bad anyway: VGPR 24→64, subgroups 32→16, +748 B code. Leave wave64.

4. **Leave wave64 (safe but no win): `x_quant`, `kvq`, `rmsnorm`, `situ`, `conv`, `conv_kv_fused`.** All 100% wave32-safe — elementwise or simple reductions only: `x_quant` shuffles only deltas 1/2 (4-lane groups); `kvq`/`conv`/`conv_kv_fused` use no subgroup ops (the `t>>5` K/V split and `gl_WorkGroupSize`-based channel tiles are workgroup-lane decompositions, valid at local_size 64 under either wave size — the "one wave64 per workgroup" comments are descriptive); `rmsnorm` uses size-agnostic `wg_sum`. Under wave32 they double VGPRs or halve resident subgroups with zero spill/occupancy benefit.

Verification for any accepted candidate: `RADV_DEBUG=shaderstats` + `spirv-val`, then the kernel differential gate (wave32 twin vs wave64 twin) before a speed A/B — same bar as attn_pf/mmv6.
