# Red-Team Pass 1 — dense Q8_0 prefill GEMM REGX spec

Spec reviewed: `scratch/spec_pf_dense_q8_regx.md`. Code reviewed: `gemm_mmq_v5.comp`, `x_quant.comp`, `engine.rs`.

## BLOCKER

### B1 — Specialization-constant id collision (`gemm_mmq_v5.comp`)
Spec places `REGX` at `constant_id = 11` and `DUAL` at 12, but `11` is already `SOA` (line 21). Host passes only constants 0..10, so SOA defaults 0; reusing 11 would silently repurpose SOA and corrupt fmt 9 paths.
Fix: keep SOA at 11; put `REGX` at 12 and `DUAL` at 13. Host `mmq_pipe` spec slice becomes 13 words: `[fmt,0,16,rn,tk,ks,wskip,0,ko,xq,4, 0 (SOA), regx, dual]`.

### B2 — XQ2 transposed indexing stride is wrong (`spec §4/§5.2`)
Record is `XD[8][4]` = 32 u32 (128 B), so a fixed `kk` spans 4 contiguous u32 at offset `16*kk`. Spec uses `8*kk`, which makes loads for adjacent `kk` overlap and reads the wrong tokens. Producer's `dst2 + 8*part` formula has the same factor-of-two error and doubles `+8*part` in `dst2`.
Fix: consumer `UV4(xr2 + 16u * kk)`; producer writes
```
U32(rec + 16u*(2u*part) + 4u*j) = pack4(q[0..3]);   // kk = 2*part
U32(rec + 16u*(2u*part+1u) + 4u*j) = pack4(q[4..7]); // kk = 2*part+1
```
with `rec = p.xq2 + (tg*(K/32)+blk)*144`, `j = row & 3`. Layout proof must use offset `16*kk + 4*j`.

### B3 — Push ABI: `xq2` collides with `soa_a/b/c` (`spec §5.3`)
`P` has `soa_a/b/c` after `acc`; appending `.p(xq2)` immediately after `.u(0)` (acc) aligns to 8 and lands at byte 104, overwriting `soa_b/c`. Spec's "108 B" ignores the 12 bytes of soa.
Fix: append `xq2` after all existing fields. Either shader order `..., acc, soa_a, soa_b, soa_c, xq2` with host push `.soa(t.soa).p(xq2)` (120 B), or `..., acc, xq2, soa_*` with push `.p(xq2).soa(t.soa)`. Keep `.p` 8-alignment; 120 B ≤ 256 B maxPushConstantsSize.

### B4 — XQ2 arena sizing is one region, but path uses up to three (`spec §4/§6.2`)
`x_quant_pf` uses `base + i*stride2` for up to 3 distinct norms on full layers. `NMAX*(D/32)*144` covers only one region; full-layer hoist would be disabled or overflow.
Fix: size `bufs.xq2` as `3 * max(NMAX*D/32, NMAX*3072/32, NMAX*hp.top_k*hp.ff/32) * 144`, and update the VRAM reserve/budget check accordingly.

### B5 — `x_quant` spec/dispatch indexing mismatch (`spec §6.2`)
Spec puts `REGX` at `constant_id = 4` but emits `pipe("x_quant", &[1])`, which sets constant 0, not 4.
Fix: either move `REGX` to `constant_id = 0`, or emit `pipe("x_quant", &[0,0,0,0,1])` (and default stays 0 for `&[]`).

### B6 — Duplicate canonical dispatch / producer contract (`spec §6.2`)
Spec says emit REGX dispatch "in addition to" canonical, but the REGX variant "additionally stores" XQ2 after computing canonical `q[]`, so it already writes `xq`. Running both duplicates canonical writes and risks ordering ambiguity.
Fix: define producer as one REGX=1 dispatch writing both planes; `x_quant_pf` emits only that dispatch when REGX is on (canonical dispatch only when off).

## MAJOR

### M1 — Tail-token safety: REGX has no `g_xok` masking (`spec §5.2`)
Canonical `stage_x_q` zeroes `Xs` for invalid tokens via `g_xok`. REGX reads `dx` directly from XQ2 and cannot mask per token. Missing rows in a 4-token group leave `dx` uninitialized.
Fix: zero-initialize the `xq2` arena at allocation (or producer writes `dx=0` for out-of-range rows), so invalid slots contribute zero.

### M2 — `x_quant` push must carry `xq2` for all variants (`spec §4`)
Push becomes 48 B (`x,xq,tick,xq2,K,ldx,n,xmul`). Host must push `xq2` (0 when REGX=0) for every dispatch to match the shader struct.
Fix: update `x_quant` push to `.p(x).p(xq).p(tick).p(xq2)...` and pass `0` on the non-REGX path.

### M3 — DUAL refactor is underspecified and high-risk (`spec §8`)
`dots_jg` currently owns one `iacc[RM][4]`, W prefetch registers (`wc/wn`), and X prefetch (`xc/xn`) in a single live range. Overlapping A's flush with B's dots requires two full sets plus both prefetch bundles live simultaneously; half-scale has two `h` iterations. The spec's `flush_iacc` helper alone does not capture the needed restructuring of `dots()`.
Fix: implement DUAL inside `dots()` with separate `iaccA/iaccB`, `wcA/wnA` and `wcB/wnB`, reset per blk32, and require `shaderstats` proof of ≤160 VGPR / 0 spills before enabling (reject otherwise).

### M4 — DUAL accumulation order must be explicit (`spec §8`)
`g_acc` must be updated in `q=0` then `q=1` order. Overlapping instructions are legal only if B's dots never touch `g_acc`; B's flush must run after A's flush completes.
Fix: gate B's `g_acc` updates behind A's flush completion (instruction-level overlap only, no reassociation).

### M5 — Host plumbing for `xq2_pre` / fused XQ (`spec §6.2`)
Spec mentions a parallel `xq2_pre` path for `gemm_prexq` and disarm when `xq_fuse_on()`, but no host selection logic is given.
Fix: compute `xq2` region in `gemm_inner` exactly like `xaddr` (pre-supplied vs. hoisted), and include `!xq_fuse_on()` in the `regx` predicate already present.

### M6 — Constant-id shift ripples into selftest/spec words (`spec §7/§10.1`)
Selftest "spec word 11 = 1" and host's 11-word slice assume old ids. With B1 fix, REGX is word 12.
Fix: update selftest to pass 13 words with REGX=1 at index 12 and DUAL at 13.

## MINOR

### N1 — Zero-init and 16-B alignment of `xq2` (`spec §4`)
Arena `ALIGN = 256`, so base is 16-aligned and `16*kk` offsets remain 16-aligned. Ensure the new slice is zero-filled (see M1).

### N2 — `kb` vs `blk32` discipline (`spec §5.2`)
Consumer must use global `kb = (k0>>5)+q` for XQ2 addressing and keep `blk32` only for W/Xs indexing. Spec states this; verify in implementation.

### N3 — LDS-size assertion for non-qualifying REGX (`spec §5.1`)
Spec asks selftest to assert old LDS size when REGX=1 on a non-qualifying tuple. LDS size is not queried by host currently; implement via offline shaderstats or a compile-time/feature probe.

### N4 — VRAM budget check (`spec §6.2/§10.2`)
With 3× sizing (B4), the ~21 MB figure becomes ~63 MB. Re-run reserve accounting at 1 and 2 resident slots.

## Verdict
The design is viable, but B1–B6 must be fixed before coding: constant-id collision, transposed indexing stride, push ABI collision, arena sizing, x_quant spec indexing, and producer dispatch duplication. M1–M6 are required for correctness/performance; N items are cleanup.
