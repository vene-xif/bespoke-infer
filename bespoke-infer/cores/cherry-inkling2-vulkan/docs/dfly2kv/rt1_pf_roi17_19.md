# Red-team Pass 1: ROI #17 + ROI #19 spec vs cherry-inkling2-vulkan

Read-only audit. Spec: `scratch/spec_pf_roi17_19.md`. Target: `bespoke-infer/cores/cherry-inkling2-vulkan`.

## BLOCKER

### B1 — Constant-id collision: DOT4 cannot be `constant_id = 5`
Spec §17.4 says "New spec constant `id=5` `DOT4`" and "ids 0–3 kv.glsl, 4 FP16". `attn_pf.comp:31` already binds `constant_id = 5` to `SRC32` (ROI #7), and `engine.rs:4151` pushes `[sp0..3, attn_pf_f16(), src32]`. Binding DOT4 to id 5 would clobber SRC32 and break the f32-row batch branch. Fix: allocate DOT4 as `constant_id = 6` (or fold into a new trailing slot) and update the pipe spec to `[sp0..3, attn_pf_f16(), src32, dot4]` plus all `g.pipe("attn_pf", &pspec)` call sites. Update spec text accordingly.

### B2 — LDS budget exceeded unless f32 `Ks/Vs` are sized out of the DOT4 build
Spec §17.2 table lists `Ku/Vu` as the i8 arrays but never accounts for the existing f32 staging arrays `Ks/Vs[KB][36]` (`attn_pf.comp:33-34`), which are live exactly when `FP16 == 0`. The spec also says "keep `FP16=0`", so with the current code those arrays cost ~18 KiB and push the Full build to ~43 KiB, violating the ≤28 KiB gate. Fix: size `Ks/Vs` to `[1][1]` when `DOT4 != 0` (and `Ks16/Vs16` already dead at FP16=0), or remove them from the DOT4 compile path. Re-run the §17.2 byte sum after.

### B3 — N=8 KVarN codes do not fit signed i8; "no offset/bias" is false
Spec §17.1 says `Ku/Vu` hold "raw N-bit code bytes zero-extended to i8" with "no offset/bias term", valid for `N≤6`. But `kvn_fmt` covers formats 12..18 (N=2..8) and `attn_pf` is used for full attention over all KVarN pools. For N=8, codes are 0..255 and cannot be represented as signed i8; `dotPacked4x8EXT` (signed×signed, `gemm_mmq.comp:7-10`) would mis-decode values ≥128. Fix: either restrict the DOT4 path to N≤7 (fallback f32 for N=8) or add an explicit 128 offset to both operands with a matching `beta` correction. Spec's "kvn_codes_q also handles N=2/3/7/8" must be narrowed to N≤7 or the offset term added.

### B4 — Fused epilogue computes `mx` without `abs`
Spec §19.4 pseudocode:
```
mx = max(max(v0,v1), max(v2,v3));
```
` s`itu_q8.comp:49-50` uses `mx = max(mx, abs(v[j]))`. Omitting `abs` makes `dx = mx/127` wrong for negative activations and breaks byte-exactness. Fix: `mx = max(max(abs(v0),abs(v1)), max(abs(v2),abs(v3)))` (and the `vp` half).

### B5 — Fused epilogue reduction stops at 8 dims, not 32
`situ_q8.comp:53-57` reduces `mx`/`sum` across four 8-dim parts with `subgroupShuffleXor(mx, 1)` and `(mx, 2)` (32 dims total). Spec §19.4 only does `subgroupShuffleXor(v, 1)` for the `vp` half and never combines parts 0..3, so `dx`/`sum` describe 8 dims, not the 32-dim Q8_1 block. This fails gate 2 even if KL passes. Fix: after the XOR-1 pair, also reduce with XOR 2 and XOR 4 across the 8 thread lanes of the 32-row block (matching situ_q8's 1/2 pattern), keeping the final `dx`/`sum` write on `(tx&7)==0`.

## MAJOR

### M1 — Register budget ≤80 is not substantiated
Spec §17.3 counts `acc[8]` (32) + `sc[16]` (16) + `qa[8]` (8) + `sq` (1) + addresses/loop/m/l/valid (15–20) but omits `rq[4]` (16 VGPR, `attn_pf.comp` loads `rq[4]` vec4) and the KVarN per-tile `la/lb/ba/bb` (16) plus `beta_q/beta_v` intermediates. Realistic live set is ~90–100 VGPR before any spill. Fix: either move `rq`/bias intermediates to LDS (`Rq8` is already per-query LDS) and measure with `RADV_DEBUG=shaderstats` on both wave sizes before claiming ≤80; if it spills, drop `qa` packing or the f32 `qv` reload.

### M2 — Zero-scale / all-zero-probability guards are missing
Spec §17.1 defines `sK = mx/127`, `sV`, `sW`, `sP`, `relbs`, `rqs` with no zero guard, and `p8_t = round(p_t/sP)`. An all-zero 32-dim slice, an all-zero-probability 16-key block, or a zero relb/rq vector yields `0/0` → NaN/Inf and poisons logits/acc. `x_quant.comp`/`situ_q8` guard `dx>0 ? 1/dx : 0`; attn #17 has no analogue. Fix: add the same `mx > 0 ? 1/mx : 0` guards for every scale and define `p8_t = 0` when `sP == 0`.

### M3 — Per-key tile-half selection is underspecified for code-domain arrays
Spec §17.6 warns that a KB block straddling two KVarN tiles must use per-key `Ck/Cv/Ak/Bk` half selection, but §17.1/§17.3 never state that `qa[q][h]`, `Qs`, `Qb` (and `beta_q`) are indexed by `h(t)` inside the 16-key dot loop. The `Qa[63][2][8]` layout implies it, but a naive implementation will use the block's `h` for all keys. Fix: make the phase-1/phase-2 loops select `h = (kpos>>7)==(kb>>7) ? 0 : 1` per key for `qa/Qs/Qb/Ck/Cv`, exactly like the existing `h` selection at `attn_pf.comp:161`.

### M4 — Replay key: `1<<11` collides with reserved future bits
Spec §17.4 proposes "arm bit `1<<11`" for the static relb table. The task/reservation notes bits 11..13 are reserved for ROI #9–#11, and `engine.rs:654-670` already consumes bits 0..10. Reusing 11 risks a later arm aliasing a DOT4-recorded CB. Fix: allocate the DOT4 bit from the free high range (e.g. `1<<14`) and add the constant in `arms_for()` mirroring `ARM_QSAK_LDS`, or reuse the pipe-name difference if the dispatch set is already distinguished by name.

### M5 — `RAW=0` fused tile inherits the A256 performance regression
Spec §19.1/§19.2 chooses `RAW=0, BUF=2` for the fused tile. In `gemm_mmq_v5.comp`, `RAW=0` is the plane-aware global-read path used by the opt-in A256 tile, and `mmq_a256()` (`engine.rs:593-596`) defaults to OFF with `CHERRY_A256=1` required; the kernel-kb note cited in the spec says A256 `RAW=0` lost +54 ms on gate_up. Promoting `RAW=0` to the default fused path without an A/B is unsafe. Fix: keep the fused toggle strict opt-in, measure paired `AUX_PROF` against the shipped `RAW=1` v4+LUT tile, and only adopt `RAW=0` if it wins; otherwise use `RAW=1` (but then BUF=1 and +1 barrier/step, per the spec's own fallback).

### M6 — Missing `RAW` in the fused pipe spec array
Spec §19.1 lists `[FMT=9, MOE=1, TX=16, RN=4, TK=32, KS=1, WSKIP, KO, XQ=1, RM=4, SOA=t.soa_flag()]` — 11 values — but `gemm_mmq_v5.comp` declares `constant_id = 7` as `RAW`. Omitting it shifts `KO/XQ/RM/SOA` by one slot. Fix: include `RAW` explicitly: `[9, 1, 16, 4, 32, 1, wskip(), 0, ko, 1, 4, t.soa_flag()]`.

### M7 — Epilogue needs the full 32-dim reduction, not just XOR-1
Beyond B5, the spec's pseudocode uses `subgroupShuffleXor(v,1)` only and writes `dx`/`sum` on `(tx&7)==0`. To match `situ_q8.comp:53-57`, the reduction must cover all four 8-dim parts of the 32-block; otherwise `dx`/`sum` are 8-dim quantities and the block is not byte-identical. Fix: reduce with XOR 1, 2, and 4 across the 8 lanes of the block before writing `dx`/`sum` on the first lane.

### M8 — Replay must distinguish the fused dispatch set
Spec §19.5 says "add a new arm bit only if the existing key does not already separate a changed indirect grid", and notes gu tiles stay 18. But the fused arm removes `gemm_moe(gate_up)` + `situ_q8` and adds `gemm_gu_situ_q8`, so the dispatch set changes even though the grid count does not. A recorded unfused CB would replay for a fused env. Fix: add a dedicated arm bit (from the free high range, see M4) and gate replay on it, mirroring `ARM_PF_NO_KVQ`.

## MINOR

### m1 — F32 staging arrays must be sized out (see B2) or LDS math is wrong
`attn_pf.comp:33-34` sizes `Ks/Vs` by `FP16==0`; the spec's "FP16 staging arrays are compile-time dead" refers to the f16 arrays only. Either condition on `DOT4` too (B2) or add 18 KiB to the §17.2 table.

### m2 — `relb8` staging shares a barrier but the table is per-row, not per-tile
`Rb8[ri][key][4]` is indexed by row `ri`, and `pos` (hence `dist`) differs per row even within one segment, so the "shared by the 3 heads" claim is correct but the table cannot be hoisted across rows. The spec's wording "for all 16 keys of the block" is fine; just ensure no cross-row reuse is implied. Barrier at `attn_pf.comp:225` covers it.

### m3 — `P8[63][16]` int is 4032 B and only valid for SWA
Spec §17.2 says "Full ≈ 25.0 KiB (no `P8`)" and "SWA ≈ 24.2 KiB (no `Qa/AV/BV`)". The compile-time sizing must dead-strip `P8` in the Full build and `Qa/AV/BV` in the SWA build; otherwise both footprints include both sets and exceed the gate. Add `DOT4`-conditional sizing for these too.

### m4 — `situ_act` must be applied after `sc`, as stated
Spec §19.4 says `situ_act(g_acc*sc, g_acc_u*sc, beta, lb)`, matching `b.gu` semantics. Ensure the fused epilogue does not fold `sc` into the accumulator earlier; keep `acc=0` (no `p.acc`) as in `gemm_moe`.

### m5 — Host assert must cover `ff <= 2048` and `ff % 32 == 0`
Already in §19.5; add the same assert to the fused arm's entry (currently only `situ_q8` has it) before dispatching `gemm_gu_situ_q8`.

## Summary
B1–B5 are hard blockers (constant-id collision, LDS overflow, N=8 mis-decode, missing `abs`, 8-vs-32-dim reduction). M1–M8 are correctness/performance risks that must be resolved or measured before landing. m1–m5 are sizing/wording fixes.
