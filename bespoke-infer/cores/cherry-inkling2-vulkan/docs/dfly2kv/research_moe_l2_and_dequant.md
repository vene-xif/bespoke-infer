# MoE L2 locality + dequant VALU brief (cherry, gfx1030)

Baseline: prefill 4096 tok, MoE 965.7 ms = `gemm_gu_situ_q8` 652.13 + `gemm_down` 313.55. Non-persist path, 2 WG/CU. Read-only audit.

## 1. L2 / worklist scheduling (moe_route.comp)

**Items are ALREADY expert-grouped.** `moe_route.comp:23-33` outer loop `e = 0..ne`, inner `s = 0..c step cap` emits `(e, offs[e]+s, min(cap, c-s))` into `items` (and `items2` with cap2). `offs` prefix-sums per expert (`:24`). Pair placement `:42-45` writes `list[offs[e] + atomicAdd(cur[e])] = i`, so all pairs of expert e are contiguous. Dispatch grid host side: `engine.rs:2886` `dispatch(1,1,1)` for the router, then `gemm_moe` `dispatch_indirect(items.sub(4,12))` = (row_tiles, items, 1) (`engine.rs:2982`).

**Dispatch order is x-fastest (row tiles inner, items outer).** For one item all `row_tiles` (18) WGs run before the next item. Consequences:
- Within an item, every row tile reads the same expert's weights (2.0-2.6 MB) across CUs -> Infinity-Cache reuse, not thrash.
- Items are expert-major (all chunks of expert 0, then expert 1, ...), and a hot expert's chunks are consecutive items, so its weights stay hot across the chunk waves (e.g. 4 chunks = 72 WGs ≈ one wave on 80 CUs).
- Non-persist path dispatches one WG per chunk (9216 WGs), so the HW scheduler balances chunk-level work; no per-expert serial tail (persist path's straggler floor 3-9% is structural and avoided).

**Verdict: do not touch moe_route.** No L2 thrash from gx/gy ordering today; current (row_tiles, items) order is the L2-friendly one (swapping to items-fastest would interleave experts and thrash). The L2 lever in prior ROI #2 is already realized by the baseline non-persist dispatch. No swizzling needed. Keep persist opt-in.

## 2. Dequant VALU breakdown

All paths keep the shipped tile contracts (<=128 VGPRs, 0 spills, 2 WG/CU). Suggestions are VALU-only; no new per-thread arrays.

### IQ3_XXS (fmt 9) — `gemm_mmq_gu_q8.comp:348-382`
- Decode: `wsc = d * (0.5 + float(aux >> 28)) * 0.5` (`:372`); per 8 weights: `si = (aux >> 7*l) & 127` (`:378`), `qq` 16-bit grid (`:375`), `w1=WT[qq&255]`, `w2=WT[qq>>8]` (`:379`), `apply_sign_mask4(w, SM[2*si])` (`:380-381`).
- Concrete simplifications:
  1. Hoist the four 7-bit sign indices once per 32-block: `si0=aux&127; si1=(aux>>7)&127; si2=(aux>>14)&127; si3=(aux>>21)&127;` (currently re-shifted inside the l2 loop). Saves 2 shifts/block/row.
  2. Scale: `d * float((aux >> 28) + 1) * 0.5` (one FMA fewer than `0.5 + float(...)*0.5`).
  3. `apply_sign_mask4` is already optimal (XOR + conditional +1). Do not replace with branch.
  4. Keep WT/SM shared reads; pre-expanding a signed WT table would need +16 KB LDS (current ~29.7 KB) -> exceeds 32 KB ceiling. Not feasible.
  5. ue4m3 not used here (scale is linear). No exp2.

### IQ2 (fmt 6/7/8) — `gemm_mmq_gu_q8.comp:302-347`
- `apply_sign_mask4_z` (`:130-134`) zero-aware sign: `nz1 = ((w+0x7F7F7F7F)&0x80808080)>>7; m2 = m & (nz1*255); return (w^m2)+(m&nz1)`. 3 VALU for zero-check.
- Simplifications:
  1. Grid values come from T_IQ2* LUTs read from `p.tabs` (global) (`:320-334`). Stage T_IQ2S/XXS/XS into shared memory once per WG like WT/SM (currently only IQ3 does this) to convert global reads to shared reads. Not VALU but removes global latency in stage_w.
  2. The zero-check in `apply_sign_mask4_z` is required (grid bytes can be 0). Keep; do not drop.
  3. IQ2_XXS scale `d * (0.5 + float(aux1 >> 28)) * 0.25` (`:341`): same `(aux>>28)+1` trick.
  4. IQ2_S/XS scale `d * (0.5 + float((sc >> (4*h)) & 15)) * 0.25` (`:346`): hoist the sc byte read and nibble extract outside the l2 loop (currently inside).
  5. For IQ2_S, `gi = iq2_rd8(...) | ((iq2_rd8(...) << (8-2*l)) & 0x300)` (`:318`): the `8-2*l` shift and mask can be unrolled per l (l=0,1) to avoid variable shift. Minor.

### NVFP4 (fmt 11) — `gemm_mmq_v5.comp:268-282` (down path) and `gemm_mmq_gu_q8.comp:290-301` (gate_up)
- v5 uses byte LUTs `FP4_LO`/`FP4_HI` (`v5.comp:44-45`, `:99-103`) mapping byte -> 2 packed values; `fp4_packed4` does 2 LUT reads per int. Already the efficient form (replaced branches).
- Simplifications:
  1. `ue4m3(b8(blk + s))` (`v5.comp:275`) uses exp2 + branch. Replace with a 256-entry shared LUT `UE4M3_LUT[256]` (loaded once per WG from a host table or computed). Removes exp2 (~10 cycles) per sub-block scale. Also applies to gu_q8 NVFP4 path (`gu_q8.comp:295`).
  2. FP4_LO/HI are two 256-entry tables; could merge into one `uvec2 FP4_PAIR[256]` to halve LUT read instructions (still 2 values, one load). Minor.
  3. `permute_fp4_x` (activation reordering) is pure bit shuffles; already minimal.

### IQ4_NL (fmt 10) — `gemm_mmq_v5.comp:294-308`
- Decode: `IQ4NL[(v >> (sh + 8*k)) & 15]` four lookups per k4, with `& 255u` mask (`:303-307`).
- Simplifications:
  1. Store IQ4NL as `uint` low-byte table instead of `int` + `& 255u` (`:576` load, `:303-306` masks): change shared array type to `uint` and load `IQ4NL[t] = uint(int(uintBitsToFloat(...))) & 255u`. Removes 4 masks per k4 (16/block).
  2. Adopt the FP4-style byte LUT: precompute `IQ4NL_LO[256]`/`IQ4NL_HI[256]` mapping one byte (two nibbles) -> two packed signed bytes, loaded once per WG. Then `wp[k4]` becomes two LUT reads instead of four nibble extracts + four 16-entry lookups. Halves VALU + shared reads per block. Consistent with the v5 FP4 path.
  3. The `sh = hh==0 ? 0 : 4` variable shift can be removed if the LUT is split into low/high nibble tables (IQ4NL_LO/HI already encode nibble position). Minor.

### Cross-cutting
- K-tiling TK 32 -> 64 with double buffering (`gu_q8.comp` BUF/TK, `v5.comp` TK): halve barrier count (~72 -> ~36 per WG). Highest plausible gain 5-8% (35-55 ms GU, 15-25 ms down) but requires rewriting raw superblock commit boundaries (256-K commit at `k0 & 255 == 224`) and re-checking LDS <= 32 KB. Not a dequant change; flag as separate lever.
- None of the above changes add per-thread VGPRs (LUTs are shared, loaded in WG init). Keep `g_acc` at single accumulator (32 slots) for <=128 VGPRs; do not reintroduce dual accumulator.

## 3. Expected impact
- L2 lever: already in baseline; no additional gain available from moe_route.
- Dequant lever: 3-5% (20-35 ms GU, 10-15 ms down) only if shaderstats shows stage_w > ~25% of cycles. Implement IQ4_NL byte-LUT + ue4m3 LUT first (down path, 313 ms), then IQ3 sign-index hoist (GU path, 652 ms). Validate VGPRs/spills on hardware before adopting.
