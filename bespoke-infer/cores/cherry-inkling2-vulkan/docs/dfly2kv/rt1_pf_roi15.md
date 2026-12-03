# Red-Team Pass 1 — ROI #15 / ROI #16 spec (control flow, barriers, subgroup/wave, spill, edge cases)

Scope: audit `spec_pf_roi15_16.md` against `bespoke-infer/cores/cherry-inkling2-vulkan/`. No repo edits, no GPU binaries.

## BLOCKER

### B1 — Replay arm bit collision (`1<<7`)
Spec assigns ROI #15 and ROI #16 the replay arm bit `1<<7` (`spec §1.1, §2.4`). `1<<7` is already `ARM_CONV_RUNGRID` (ROI #4) at `engine/src/engine.rs:664`; bits 8-10 are ROI #5b/#7/#8 (`:666-670`), and 11-13 are reserved. Reusing `1<<7` lets a cached command buffer replay under the wrong arm after a toggle flip, violating `engine.rs:223` and `:5032-5033`.
Fix: allocate a genuinely free bit (e.g. `ARM_MOE_PERSIST = 1 << 14`), add the const near `:670`, set it in `arms_for()` (`:5034-5092`) for the persist path, and thread it through the replay key. Mutually exclusive ROI #16 arm gets `1 << 15` (or another free bit), not `1<<7`.

### B2 — Silent skip of experts needing >4 items
`moe_route.comp:26-31` caps each item at `cap` (TN = 64 shipped) and emits `ceil(c/cap)` items. With Poisson(128) counts, `P(C>256)≈8.2e-24` but non-zero, so an expert can need 5+ items. Spec §1.3 provides only two passes (`item_base = 0, 2`) covering 4 items, yet §4 says "overflow beyond 4 items/expert must be computed ... never truncated" and "no silently skipped experts." These are contradictory; as written, the 5th item is dropped.
Fix: either add a third pass (`item_base = 4`, reusing `g_acc0/g_acc1` with reset) plus a debug assert that `ecnt[e] <= 6`, or convert the item loop to a dynamic loop with LDS accumulator scratch for `slot >= 4`. Do not claim correctness on a probabilistic tail.

### B3 — Persist shader has no way to select the `eitem`/`ecnt` slice
Spec indexes the combined arrays as `eitem[t*128+e]` with `t=0` for `pitems` and `t=1` for `pitems2` (`spec §1.1`). But the persist GEMM dispatch is per expert (`gy = e`) and is used for both gate_up (list 0) and down (list 1) (`engine.rs:2704-2710`); the shader never learns which list it is. The `gemm_moe` push (`engine.rs:2765-2783`) has no `eitem`/`ecnt` pointer either.
Fix: pass list-specific pointers (e.g. `peitem0`/`pecnt0` and `peitem1`/`pecnt1`, or `peitem.addr + t*512`) in the push, or add a `list_id` push word; update the persist pipe push layout accordingly. Allocate `peitem`/`pecnt` (2x1024 B) in `Bufs` next to `pitems` (`engine.rs:1797-1798`).

### B4 — `stage()` is monolithic; persist needs stage-W-once / stage-X-per-item
Spec §1.4 requires "stage W into `Wb` -> barrier -> for each item stage X into `Xb` -> barrier -> dots(item)". But `stage()` in `gemm_mmq.comp:218-315` decodes weights *and* stages X in one call, and `main()` calls `stage(k0, b)` per K tile (`:456,479,485,492,496`). Reusing it per item would re-decode weights per item (defeating the optimization) and would not leave `Wb` stable across items. Also `g_xa`/`g_xok` are computed once in `main()` (`:426-433`) from `g_off`, but persist has a different `g_off` per item.
Fix: in `gemm_mmq_v5_persist.comp`, split into `stage_w(k0,b)` (weights only, reads `RW`/`g_wbase`) and `stage_x_item(k0,b,item)` (X only, uses per-item `g_off`/`g_n_tok`); compute `g_xa`/`g_xok` per item before its K loop; keep `raw_commit()` after the last item of the superblock retires its reads (`spec §1.4.3`).

## MAJOR

### M1 — Per-item `wave_tok0` and `g_n_tok` must be recomputed
`wave_tok0` is broadcast once in `gemm_mmq.comp:420` and used to gate `dots()` (`:462,480,497`). In persist, `g_n_tok` changes per item, so a hoisted `wave_tok0` from the first item would run/skip dots incorrectly for later items. Spec §1.4.4 calls this out but the proposed shader skeleton does not show the per-item recompute.
Fix: recompute `wave_tok0 = subgroupBroadcastFirst(((t & ~63u)/TX)*4u)` and `g_xok[]` inside each item's setup, before its K loop.

### M2 — Empty experts still run the full K loop unless early-returned
With direct dispatch `y=128` (`spec §1.2`), an expert with `ecnt==0` still executes every K tile: stages weights, issues `raw_load`/`raw_commit`, hits barriers, but skips dots. At small `n` this is large wasted work and extra DRAM traffic.
Fix: after reading `ecnt[e]` at shader entry, `if (ecnt[e] == 0u) return;` (WG-uniform, before any barrier) so empty experts cost nothing. This is safe because no cross-WG barrier exists.

### M3 — Pass skipping and buffer-index reset between passes
Spec §1.3 uses two passes with `item_base = 0/2`, but does not say to skip a pass when `item_base >= ecnt[e]`. If a pass is skipped, its K loop must not run; otherwise it stages weights for nothing and, worse, the double-buffer index `b = ((k0-kb)/TK)&1` (`gemm_mmq.comp:477,495`) starts at 0 only if the loop is entered fresh. Each pass must re-run the init sequence (`raw_commit(); barrier(); stage_w(kb,0); barrier();`) as in `:451-457`.
Fix: guard each pass with `if (item_base < ecnt[e]) { ... }` and repeat the init block per pass.

### M4 — Register-pressure estimate is optimistic
Spec budgets ~104-112 VGPR for shipped RM=8/RN=4 with two accumulators, but the baseline tile already uses 128 VGPR (`prefill_audit`/`gemm_mmq.comp:19-23`). Adding `g_acc1[8][4]` (32 floats) plus live `iacc[8][4]` ints and `xs/ws` during `dots()` (`:320-384`) can push past 128 and spill, as happened to the rolled `jg` loop (`:386-390`). The v5 A256 variant additionally keeps `wc/wn` prefetch (16) and `xc/xn` (4) live.
Fix: treat the shaderstats gate (`spec §3.1`) as mandatory, not advisory; if spills occur, use the LDS accumulator fallback (256 B for 2 slots / 512 B for 4) with static slot indices, and re-measure LDS against the 28,672 B v4 budget.

### M5 — `moe_route_persist` must preserve the decode path byte-identical
Spec says keep `moe_route` and decode `moe_route_dec` (`engine.rs:2627-2644`) untouched and ship persist as a new pipe. But `moe_route.comp` writes `eitem`/`ecnt` only if those buffers are passed. If the persist variant is created by copying `moe_route.comp`, ensure the copy is a *new* file (`moe_route_persist.comp`) and that the original's push layout (`ids,list,items,tick,items2,...`) is not mutated; otherwise decode replays break.
Fix: new shader file + new pipe name, and gate the call in `engine.rs:4553` behind `CHERRY_MOE_PERSIST` (default off).

## MINOR

### m1 — eitem for empty experts points past the end
For `cnt[e]==0`, the loop `spec §1.1` sets `eitem[e]=ni` (the next expert's first item) and `ecnt[e]=0`. Persist must never dereference `eitem[e]` when `ecnt[e]==0`; guard with M2's early return. Combined with B2, also assert `ni` bounds against the 640-slot item list.

### m2 — `ceil(c/cap)` integer form
Implement as `(c + cap - 1u) / cap` (or `c.div_ceil(cap)`). For `c=0` this yields 0 only if `cap>1`; shipped caps are 32/64/128, so safe. Add a static assert that caps are >=32.

### m3 — Build system
New shaders (`moe_route_persist.comp`, `gemm_mmq_v5_persist.comp`) are auto-compiled by `engine/build.rs:10-29` (`shaders/*.comp`), so no build.rs change needed; ensure filenames match the `pipe()` names used in `engine.rs`.

### m4 — ROI #16 rejection math verified
VRAM numbers check out: `128*2304*2304*98/256 = 260,112,384 B` (248.1 MiB); i8 plane `679,477,248 B` (648.0 MiB); f32 scales `84,934,656 B` (81.0 MiB); total `764,411,904 B` (729.0 MiB) > 539 MiB boot free (`engine/LOG.md` boot line). Traffic floor: `13 IQ3 layers x 2 visits x 1.67 GiB = 43.3 GiB -> >=92 ms` at 507 GB/s. The audit's 8-expert/4 ms figure is indeed ~21x low. Rejection stands. Only caveat: the "13 of 24 layers are IQ3" count was not independently verified in this pass (no model/config present in repo); if it is higher, traffic scales linearly.

## Verdict
ROI #16 rejection is sound. ROI #15 is viable but the spec as written has four correctness-level holes (B1-B4) that must be fixed before implementation: arm-bit collision, >4-item overflow, missing eitem/ecnt slice selection, and the monolithic `stage()` split. Fix those, then proceed to the shaderstats/VGPR gate.
