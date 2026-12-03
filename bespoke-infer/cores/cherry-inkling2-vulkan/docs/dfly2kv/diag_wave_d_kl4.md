# Wave D REGX KL=4.12 diagnosis

## Root cause (primary): prefill `o` (K=3072) never transposes canonical xq into XQ2 plane 3

- File: `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs`, `gemm_inner`, branch `t.k() == 3072` (around line 2916).
- Before fix: that branch returned `bufs.xq2.at(3 * XQ2_D_PLANE)` without emitting `xq2_transpose` and without a barrier. The canonical Q8_1 x (written by `x_quant` to `b.xq.addr`, or supplied via `xq_pre`) was never converted into the 144-B XQ2 records the REGX shader reads (`gemm_mmq_v5.comp` `REGX_ON` path loads `xrec`/`xsc` from `p.xq2`).
- Result: plane 3 stays at its boot-zero fill (`xq2_zeroed` zeros the whole arena once), so every prefill output projection computes with zero activations -> KL ~4.12, top1 0%.
- Selftest `gemm_mmq` (n=80, ks=1) passed because `selftest.rs` explicitly calls `xq2_fixture` to transpose before the REGX run; the engine path did not. Hence 0 bit-diffs in selftest but broken in full forward.
- Fix applied: emit `xq2_transpose(rec, xaddr, dst, t.k(), ...)` then `rec.barrier(...)` in the K=3072 branch, mirroring the in-group branch for D-wide tensors. `xaddr` is the canonical xq base (hoisted `xq_pre` or `b.xq.addr`).

## Secondary checks

### (1) split_k > 1 (k/v ks=2, rel ks=4)
- `split_k` yields ks=2 for k/v (rows 1024) and ks=4 for rel (rows ~512) as reported.
- REGX indexing is split-safe: `gemm_mmq_v5.comp` uses `xkb = k0 >> 5` (passed as `xkb` from host `k0 >> 5`) and `blk32` 0..NK-1; record address `(tg * (K>>5) + (xkb + blk32)) * 144`. `xq2_transpose.comp` covers the full K (grid y = K/32). So no offset bug in the REGX consumer for k0 > 0.
- The produced XQ2 arena is global over full K; each split slice reads its own block range. Correct.

### (2) n > 128
- `xq2_transpose.comp`: grid x = ceil(ceil(n/4)/32); `tg = gl_WorkGroupID.x*32 + (t>>3)` covers tg 0..ceil(n/4)-1; guard `tg*4 >= n` returns. Handles n up to NMAX=2048. No n>128 bug there.
- `gemm_mmq_v5.comp`: grid y = n.div_ceil(TN) (TN=128); `g_off = gy*TN`; `tg = (g_off + tbase) >> 2`. For n=2048, gy up to 15, tg up to 511, within XQ2 plane (NMAX/4=512 groups). Correct.
- XQ2 plane sizes are `(NMAX/4)` groups, so n=2048 exactly fills them; no overrun.

### (3) Region aliasing / plane offsets / barriers
- `x_quant_pf` (line ~2793) hoists distinct norms into `b.xq` regions at stride `n*(D/32)*40` and transposes each distinct region into XQ2 planes 0/1/2 via `regx_region` (line ~2457). For full layers (8 of them) there are 3 distinct norms -> 3 transposes; SWA layers share one norm -> 1 transpose.
- `regx_region` maps `off/stride` -> plane index 0..2; correct for D-wide tensors.
- Hoisted readers (q/rel/gate -> plane 0, k/kdyn -> plane 1, v/vdyn -> plane 2) select the plane via `regx_region(xq_pre)` in `gemm_inner` (line ~2920). Correct.
- The K=3072 `o` reader used a fixed plane 3 (`3 * XQ2_D_PLANE`) but, until the fix, had no producer and no barrier -> stale zero plane.
- In-group fallback (xq_pre=None, t.k()!=3072) transposes `b.xq.addr -> b.xq2.addr` (plane 0) and calls `rec.barrier`; inside the L1071 group the barrier is deferred to the next dispatch/group_end, which is the existing (intended) ordering. Hoisted full layers avoid this path entirely.

### (4) AUX_PROF dispatch count (208)
- Current count 208 = base transposes (48 visits/chunk x 2 chunks = 96 for the shared/first region) + SWA/full extras, but does NOT include `o` (no transpose was emitted). The user's "96(o)" term is not actually present in the old code.
- After the fix, each prefill `o` (one per layer per chunk) additionally emits one `xq2_transpose` + barrier: +48 per chunk, +96 total (208 -> 304) for a 4096-token / 2-chunk forward. The full-layer "3 regions" already contributes +2 each = +16 per chunk (already in the 208 as the +16 term), not +32; the +32 figure would double-count chunks. So the corrected expectation is 208 + 96 = 304 dispatches.

## Files changed
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs` (gemm_inner, K=3072 branch): added `xq2_transpose` + `rec.barrier`. Build verified (`cargo build` OK).
