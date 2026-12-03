# Pass 3 Post-Implementation Diff Red-Team — Wave D dense Q8_0 REGX

**Scope:** cherry-inkling2-vulkan uncommitted Wave D (gemm_mmq_v5.comp, xq2_transpose.comp, common.glsl, engine.rs, gpu.rs, selftest.rs).
**Verdict: NO-GO** for the GPU gate until BLOCKERs 1–2 are fixed.

## BLOCKER

**B1 — Producer indexes canonical xq with the wrong per-token stride (GPUVM/wrong answer).**
`xq2_transpose.comp:24-37`: `src = p.xq + (4*tg*p.blocks + kb)*40`, then loads `src + j*40` for j=0..3. Canonical layout is `(4*tg+j)*p.blocks*40 + kb*40`, i.e. per-token stride is `p.blocks*40`, not 40. For K≥64 (blocks≥2; all real tensors, K=2304/3072) the producer reads the wrong 4 tokens' q/dx. The plan's formula (`(4*tg+j)*p.blocks + kb`) is correct; the implementation collapsed it. Selftest layout oracle (`selftest.rs:83-107`) uses the correct canonical address and would report diffs != 0. Fix: `src_j = p.xq + ((4*tg+j)*p.blocks + kb)*40`, or `src + j*p.blocks*40`.

**B2 — Consumer's initial X load still reads the degenerate Xi[] under REGX_ON (GPUVM/out-of-bounds).**
`gemm_mmq_v5.comp:419-423` `LOAD_XV` unconditionally expands to `Xi[b][8*blk32+kk][tbase+…]`. Under `REGX_ON`, `Xi` is sized `[1][1][1]` (`:46-47`) and `stage_x_q` returns early (`:168`), so these reads are out of bounds; the first `DOT_WV` of each pass consumes garbage/possibly faulting X instead of `xrec`. Only the *advance* path uses `XIP` (which does handle REGX). Fix `LOAD_XV` to source from `xrec[kk]` when `REGX_ON` (v0=xrec[kk].x, …), mirroring `XIP`.

## MAJOR

**M1 — XQ2 arena over-allocated 4× vs plan (memory/spec drift).**
`engine.rs:961-968`: `XQ2_D_PLANE = NMAX*(D/32)*144` = 2048 groups, but XQ2 records are per 4-token group → 512 groups. Plan (`plan_impl… §4.1`) = 5,308,416 B/region and 23,003,200 B total; code asserts 92,012,608 B. No correctness fault (region mapping still in-bounds), but ~69 MiB wasted and contradicts the sealed-bundle spec. Align to `NMAX/4` groups (5,308,416 / 7,077,888) and update the assert to 23,003,200.

**M2 — `regx_region` mixes live `n` stride with NMAX-sized regions.**
`engine.rs:2451-2459`: stride uses `self.n` (live), region bases use `XQ2_D_PLANE` (NMAX). Works for the recorded bucket, but a replay whose `n` differs from recording (shouldn't, replay key includes nb) or n=0 would divide-by-zero/panic. Guard `n>0` and assert `i<3` already there; minor hardening only.

**M3 — In-group producer→consumer barrier relies on an explicit `rec.barrier` that is present, but the hoisted (`xq_pre`) path adds none.**
`engine.rs:2910-2919`: in-group path calls `xq2_transpose` then `rec.barrier`. Hoisted path (`xq_pre` Some) uses `regx_region` with no transpose and no barrier; relies on `x_quant_pf`'s transposes having been dispatched earlier in the same `Rec` (they were, with auto-barriers outside the group). Verify the L1071 group boundary does not reorder them; currently `x_quant_pf` runs before `group_begin_t("L1071")` (`engine.rs:4090`), so ordering holds. Not a fault today, but fragile—document or add a barrier in `gemm_inner`'s hoisted regx branch.

**M4 — Selftest misses the 128-token tail bucket and the K=3072 `o` path is never exercised in-engine.**
`selftest.rs:183-187` loops `[nb, 32, 80]` (nb=80), plan wanted {80, 128, 32}. Also `o` uses `mmv_l` (decode) in engine (`engine.rs:4782-4784`), not a prefill GEMM, so the REGX bit never fires for K=3072 in production; the selftest covers the shape but not a real dispatch. Minor/plan deviation.

## MINOR

- `xq2_transpose.comp` declares `K` in its push block but never uses it (only `blocks`); harmless.
- `gemm_mmq_v5.comp` REGX static gate omits `mmq_w32()` (host-side concept); host enforces wave32 via `mmq_pipe`/`supports_w32`. Plan's shader-level `mmq_w32()` can't be expressed in GLSL—acceptable, but the gate should be documented as host-enforced.
- Selftest poison check (`selftest.rs:176-178`) only requires `inside >= 1`; combined with B1/B2 fixed it is non-vacuous, but a stricter "exactly the 4 rows of token 0's group" would catch partial reads.
- `ensure_xq2(0)` guard test proves the Rust-side check, not a shader-side guard (shader dereferences unconditionally); plan already accepts this.
- OpSDot count 2304 confirmed on the compiled artifact (matches plan §1.3).
- Push sizes: 120 B (REGX v5) and 28 B (xq2_transpose) both correct and asserted.

## Required before GO
1. Fix B1 producer stride.
2. Fix B2 `LOAD_XV` REGX branch.
3. Re-run `selftest --filter gemm_mmq`; expect 0 FAIL including layout oracle over all buckets.
4. Re-run shaderstats gate (LDS ≤ 9,248 B, VGPR ≤ 160, 0 spills/scratch, subgroups ≥ 6).

**GO/NO-GO: NO-GO** (two blockers).