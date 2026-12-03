# Red-team Pass 1 — Control flow, barriers, subgroup/wave, NaN/zero & edge cases
Spec: `scratch/spec_pf_roi2_3.md` vs `bespoke-infer/cores/cherry-inkling2-vulkan` (commit 680e8c0).

## BLOCKERS

**B1. C1 baked for SWA visits is unsound under replay.**  
`segment_cb`'s replay key does not contain SWA `nch` (key = `(m,nb,ob,...,shallow,...)` + `(pfz,...)` with `pfz` derived from *full-attention* `maxkeys.0`; `engine.rs:4939-4950`). A CB recorded at shallow depth where SWA `nchs==1` can be replayed at a deeper depth where `maxkeys_full` stays in the same full-chunk bucket (e.g. 257..512 keys) but `maxkeys_swa` crosses a 256 boundary and `nchs` becomes 2/3 (`engine.rs:3359`, `w[6]/w[7]/w[12]`). With `C1=1` the shader then assumes one chunk and reads only chunk 0, dropping keys.  
Fix: gate `C1` on `which == 0` (full-attention visits only) in the host `c1` expression (`engine.rs:4146-4160`), or add SWA `nch` to the replay key. `attn_tick_chunk(..., which)` already carries `which`; require `which == 0 && nchm == 1`.

**B2. `C1=1` may not remove `cm[1024]`/`ce[1024]` LDS with the spec's proposed GLSL.**  
Spec §3.1 keeps the arrays declared unconditionally and gates only their uses. In a SPIR-V experiment, specializing `C1=1` and folding dead branches still left the `Workgroup` variable `%56 = OpVariable ... _arr_float_uint_1024` in the entry point (spirv-opt `--eliminate-dead-branches --eliminate-dead-code-aggressive` did not drop it). ACO likely still allocates ~8 KiB LDS, failing the §5.1 gate.  
Fix: make the array sizes specialization-constant expressions, e.g. `shared float cm[C1 == 0u ? 1024u : 1u];` (verified to lower to `_arr_float_uint_1_1` after specialization), or split into two shaders. Re-run shaderstats.

**B3. Division by zero in `attn_chunk` for `min == 0 && maxkeys == 0`.**  
`engine.rs:384-388`: `ck` can become 0 (0.div_ceil = 0, .max(0)=0, next_multiple_of(256)=0; budget term `want.min(0)=0`), then `maxkeys.div_ceil(ck)` divides by zero. `min` is never 0 in today's call sites, but the proposed unit test (`min ∈ {128,256,512}`) and any future caller are one step away.  
Fix: clamp the base chunk to at least 256: `.next_multiple_of(256).max(256)` (and handle `maxkeys == 0` by returning `(256, 0)`).

## MAJOR

**M1. 3-head loop H[128] reuse needs the between-head barrier exactly where the spec places it — and it must stay unconditional.**  
In the proposed loop, `H[128]` is written by the `rot&4` Hadamard (with its own barriers) and by the Q8_1 staging block (`H[d]=v; barrier();`), and the Q8_1 quantization reads `H[blk_loc*32+...]`. The extra `if (jj+1<HJN) barrier();` after the full per-head body (including the `if (p.xq_o)` block) is the only thing that keeps the next head's `H[d]=o`/`H[d]=v` from racing the previous head's quantization reads. It is currently guarded only by the loop counter (uniform), so it is safe; do not move it inside `if (p.xq_o)` or remove it in the `C1=0`/rot-off variant. Citation: `attn_merge.comp` rot&4 block and Q8_1 epilogue; spec §3.2.

**M2. `merge_3h` default `k.pf()` can enable G3H=1 on multi-row decode.**  
`K::pf()` is `n >= gemm_min() || multi` (`engine.rs:2020-2022`). A decode batch with `multi==true` but `n < 16` would take the `(n,8,1)` grid even though the spec's decode-safety table assumes 8 WGs/row underfills 80 CUs only for the `n<=8` decode path.  
Fix: default `merge_3h` to `k.pf() && k.n >= gemm_min()` (or `k.n >= 16`), keeping `CHERRY_ATTN_MERGE_3H=1` as the explicit override.

**M3. Uncached `segment_cb` path never computes `chunk_keyed`.**  
`engine.rs:4928-4931` calls `record_into(...)` directly on the `has_img/prof/emu/oracle` path without the `chunk_keyed = !cb_pfz_stable() || pf` value, so those CBs (and any `C1` eligibility) are decided without the key-safety predicate.  
Fix: pass `true` on the uncached path (the CB is not replayed, so baking `C1` from the current tick is safe) or compute `pf` there too.

**M4. `attn3` KMAX sizing uses actual `k.n` and could inherit the budget term.**  
`engine.rs:4093`: `attn_chunk(k.n, MAXPAGES*256, ...)` with `k.n <= 15` in practice, so the `n >= 128` guard is inert. If a future caller passes a larger `n` here, the budget would silently change KMAX/LDS sizing.  
Fix: assert `k.n <= SPARSE_ROWS` (or `<= 16`) at this site, or call with `k.n.min(16)`.

**M5. C1 fast-path bit-identity hinges on the written `+ 0.0`.**  
Spec §3.3 keeps `A = ldg(...) * e + 0.0` to reproduce the general path's `A = 0.0 + acc*ce[0]` for the `acc*e == -0.0` case. The `M = max(0.0, m)` and `L = exp(-M) + ldg(l)*e` terms are otherwise term-identical. Do not let a reviewer "simplify" the `+ 0.0` away. Also note `chunks == 0` never reaches C1 because host requires `ckm != 0` and `nk >= 1`.

## MINOR

**m1. `maxkeys == 0` produces `nch == 0`.**  
`attn_chunk` returns `(ck, 0)`; `attn_pf` dispatches `gz == 0` workgroups in Z and `attn_merge` sees `chunks == 0`. Not a correctness crash with `ck >= 256`, but untested; keep the `ck >= 256` clamp (B3).

**m2. SWA budget turn-on at `nb >= 128` (real `n >= 65`) changes `ck` from 256 to up to 1024.**  
Intended, but `attn_pf`'s empty-partial loop bound uses the tick's (possibly strided) `nch`; with `nch == 1` the loop never runs, which is the desired no-op. Verify `w[5]` (stride) stays equal to `w[7]` for prefill (`n >= 16` ⇒ stride inactive, `engine.rs:3363-3365`).

**m3. Selftest grid selection must track the spec constant.**  
For `spec=[1,0]`/`[1,1]` the fixture must dispatch `(n, 8, 1)`; for `spec=[0,*]` it must use `(n, 24, 1)`. Mixing them (e.g. C1 case on the 24-wide grid) would silently test the wrong variant.

**m4. `pf_chunk_budget()` panics on any value other than 0/1.**  
Acceptable as a loud boot error, but document it in the A/B runbook (§5.3).

**m5. `H[128]` is 512 B and survives in both variants** (it is needed for rot&4 and the Q8_1 epilogue), so the §3.6 "512-1024 B LDS" target is dominated by H, not cm/ce — the real gate is whether cm/ce (8 KiB) disappear (B2).

## Summary

The spec is mostly sound, but **B1 (SWA replay unsoundness) and B2 (LDS not guaranteed to drop) are real blockers** that must be resolved before landing ROI #3; B3 is a defensive clamp. M2/M3 are plumbing fixes required for the spec's stated decode-safety and C1-key-safety invariants.
