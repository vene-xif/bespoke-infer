# Spec Red-Team Pass 1 — Control Flow, Barriers, Races, Bounds & Edge Cases

Spec: `scratch/spec_pf_gu_q8_bsoa.md` (implementation-ready, not yet applied)
Base: `main @ e80ab51`, core `bespoke-infer/cores/cherry-inkling2-vulkan`

Scope: every reader of fmt-9 `ffn_gate_up_exps`, BSOA pf2 prefetch bounds/barriers, decode mmv6 BSOA indexing (SITU 0/1, waves), boot repacker byte indexing.

---

## BLOCKERS

### B1. `mmv6_min_wgs` can undo the BSOA SITU `WAVES>=2` clamp
- **Where:** `engine/src/tune.rs::mmv6_min_wgs` (called from `engine/src/engine.rs::mmv_moe_situ` after `choice_s`), and the clamp snippet in spec §3.3.
- **Issue:** The spec clamps `wv = wv.max(2)` inside `mmv6_choice_s` *before* `wgs` is computed, but `mmv_moe_situ` then runs `mmv6_min_wgs(t, ch, pairs, dense_wgs_min())`, which is free to lower `waves` to 1 when the WG count is below `min_wgs`. A final `waves=1` SITU=1 BSOA wave covers only 4 gate + 4 up rows (16 B, half a 32-B sector); the next wave never arrives, so every `(bi,half)` load is a half-sector and the decode traffic doubles / results may still be bit-correct but the gate’s sector-identity proof is void. Worse, `mmv6_choice_situ` is called *after* `min_wgs`, so the grid is rebuilt from the reduced `waves`.
- **Fix:** apply the clamp *after* `min_wgs` in `mmv_moe_situ` (and in any other caller), e.g.
  ```rust
  let mut ch = crate::tune::mmv6_min_wgs(t, ch, pairs, dense_wgs_min());
  if t.soa.is_some_and(|s| s.c == SOA_BLOCK) && t.fmt == 9 {
      let wv = (ch % 100).max(2);
      ch = ch - (ch % 100) + wv;
  }
  ```
  before `mmv6_choice_situ`. Also pass a `min_waves` (2 for BSOA-SITU) into `mmv6_min_wgs` or guard the loop `for w in 2.max(1)..wv`. Remove the early clamp in `mmv6_choice_s` *or* keep both; the post-`min_wgs` one is mandatory.

### B2. Selftest `mmv6_spec_soa` callers must be migrated to the new `u32` kind
- **Where:** `engine/src/selftest.rs:842` and `:3420` (both call `gpu::mmv6_spec_soa(spec, true)`); spec §3.3 changes the signature to `mmv6_spec_soa(mut spec, soa_kind: u32)`.
- **Issue:** If these call sites are left passing `true` (coerced to `1`), the new `bsoa_check` would exercise the row-major SoA (kind 1) reader instead of the BSOA (kind 2) reader, so a broken BSOA decode could pass the gate. The existing `soa_check` (kind 1) must keep `1`.
- **Fix:** update every caller to pass `t.soa.map_or(0, |s| s.c)` (or the literal appropriate to the fixture): `soa_check` keeps `1`, `bsoa_check` uses `2`.

### B3. `soa_flag()` must return the layout kind, not a bool
- **Where:** `engine/src/model.rs::Tensor::soa_flag` (currently `self.soa.is_some() as u32`); all dispatch sites in `engine/src/engine.rs` that push `t.soa_flag()` / `gu.soa_flag()` into `gemm_mmq`, `gemm_mmq_v5`, `gemm_mmq_gu_q8`, `gemm2`, dedup specs.
- **Issue:** The BSOA path keys off `SOA == 2u` in `gemm_mmq_gu_q8.comp` and `mmv6.comp`. If `soa_flag()` stays boolean, a BSOA tensor dispatches with `SOA = 1`, so the BSOA pf2 arm is dead and the row-major SoA reader runs on BSOA bytes → silent corruption. The fused dispatch spec in §2.1 explicitly uses `gu.soa_flag()` expecting `2`.
- **Fix:** `self.soa.map_or(0, |s| s.c)` exactly as spec §1.3, and ensure `soa_layout`/`soa_plan` set `c = SOA_ROW (1)` for row-major SoA so existing SoA tensors keep flag `1`.

### B4. Boot repack byte indexing must be implemented exactly as specified (and asserted)
- **Where:** `engine/src/model.rs` (new `soa_layout_block` / `soa_plan_b` / `soa_repack_b` / `repack_expert_bsoa`), `engine/src/selftest.rs::bsoa_check`.
- **Issue:** Verified arithmetic is correct for the production shape:
  - `d = 2304 × 9 × 2 = 41,472` (offset 0)
  - `a = align32(41472) = 41,472`
  - `qs = 2304 × 9 × 64 = 1,327,104` → `b = 41,472 + 1,327,104 = 1,368,576`
  - `aux = 2304 × 9 × 32 = 663,552` → total `= 2,032,128` (== canonical `98 × 9 × 2304`)
  - host repack: `dst[(row*sb+s)*2]` for d; qs at `a + (((s*8+ib)*2 + h)*rows + row)*4`; aux at `b + ((s*8+ib)*rows + row)*4`, with `rows = 2304`.
- **Risk:** any off-by-one in `bi = sb*8+ib` or the `h` half index silently permutes bytes; the selftest’s permutation assertion + bit-for-bit decode gate is the only catch. Keep the host unit test `soa_plan_b(9, [2304,2304,128]) == (41472, 1368576, 2, 2032128)` and the multiset check mandatory, not optional.
- **Fix:** implement verbatim; assert `total == canonical` in `soa_plan_b`; fail boot if a fmt-9 tensor is armed for BSOA but `soa_plan_b` returns `None`.

### B5. Every fmt-9 gate_up reader must be unreachable or BSOA-aware; the spec’s inventory is mostly correct but has one unguarded hole
- **Where:** `engine/src/engine.rs` dispatch sites; shaders `gemm_mmq_gu_q8.comp`, `mmv6.comp`, `mmv6_moe_dedup.comp`, `gemm_mmq.comp`, `gemm_mmq_v5.comp`, `gemm2.comp`.
- **Verified coverage:**
  - Prefill fused `gemm_mmq_gu_q8`: BSOA pf2 arm (§2) — OK.
  - Prefill non-fused `gemm_moe`: runtime guard `ensure!(!BSOA, ...)` must be placed **before** the existing `ensure!(soa.is_none() || raw || a256, ...)`; otherwise a BSOA tensor fails with the wrong error or, if the ensure is skipped, reads plane bytes as canonical. Boot asserts also force fused + no A256/TN128.
  - Decode/spec==2 verify gate_up: goes through `mmv_moe_situ` → `mmv6` with SITU=1; BSOA reader added — OK, **but only if** B3 holds.
  - Grouped decode (`mmv7`): `g_gu = grouped && !soa_gu`, so BSOA gate_up never routes to `mmv7` (which has no fmt-9 branch) — OK.
  - `mmv6_moe_dedup` gate_up: boot assert `!moe_dedup_gu()` + runtime guard in §3.4 — OK. Down dedup untouched (fmt 10/11).
  - `mmv`/`mmv3`/`mmv4`: `mmv_moe` asserts `soa.is_none() || (3000..4000)` for SoA tensors — OK, and BSOA is `soa.is_some()`.
  - `gemm_mmq`/`gemm_mmq_v5`/`gemm2`: boot asserts (`mmq_active`, `!A256`, `!TN128`, `fuse_q8`, `mmq_xq`) make them unreachable for gate_up — OK.
  - Emu: `gate_up_bsoa_on()` panics if `AUX_EMU=1`, and boot asserts `!emu`-adjacent paths; OK.
- **Hole:** `mmv6_moe_dedup` is still compiled with `SOA != 0u` handling and, if a stale cached choice or a future config bypasses the boot assert, it would interpret BSOA bytes with the row-major SoA formula. The §3.4 guard is the only thing preventing it; make it a hard `ensure!` in both `mmv6_dedup_gate_up` *and* the dispatch site, and add a unit test that `CHERRY_GU_BSOA=1 CHERRY_MOE_DEDUP_GU=1` fails boot.
- **Fix:** keep the boot assert as primary, the runtime `ensure!` as second line, and add the boot-fail test.

---

## MAJOR

### M1. BSOA pf2 prefetch tail/OOB reasoning has one off-by-slice issue
- **Where:** spec §2.3 loop (`bsoa_load` / `xpre_load` prefetch).
- **Issue:** The initial prefetch guard is `if (kb + TK < end)`, but `kb` there is the **start offset** of the whole K span, not the current `k0`. That happens to be correct for the first prefetch (second block), but it is not the general per-iteration condition; the per-iteration guards `k0 + TK < end` and `k0 + 2*TK < end` are correct. A careless implementer copying the initial guard into the loop would prefetch OOB on the last iteration. Also, `bsoa_load(k0 + 2*TK, ...)` must only run when `k0 + 2*TK < end` (strict), which the spec does state — keep it strict; `<=` would read one block past the end.
- **Also:** `bsoa_load` has **no row-bounds guard** (unlike `raw_load`’s `row < (r < 64 ? p.M : 2*p.M)`). It is safe only because boot asserts `hp.ff % 64 == 0` and the dispatch returns when `m0 >= p.M`, so all 128 lanes map to valid rows. Document this invariant in the shader comment; do not “simplify” by removing the `m0 >= p.M` return.
- **Fix:** keep strict `< end` guards; add a comment in `bsoa_load` noting the invariant; add a selftest with `kspan` not a multiple of `2*TK` (e.g. a tiny K) to exercise the tail.

### M2. One-barrier loop publishes `nb` only after `dots(b)` — ordering must be preserved
- **Where:** spec §2.3 loop body.
- **Issue:** The sequence `decode nb → commit xpre nb → (optionally prefetch) → dots(b) → barrier()` is correct because `dots(b)` reads buffer `b` (published by the previous barrier) while `nb` is written to the other buffer. Reordering so the `barrier()` precedes `dots(b)`, or decoding `nb` *after* `dots(b)`, would make `dots(b)` read half-decoded weights. Also, on the final iteration `k0 + TK < end` is false so no decode occurs, but the trailing `barrier()` must still execute for uniformity (it does).
- **Fix:** implement the body in the exact order given; do not “optimize” the barrier placement. Keep the `if (KO != 2u && (WSKIP == 0u || wave_tok0 < g_n_tok)) dots(b);` before the barrier.

### M3. Decode `group_dot_bsoa` must receive `ridx`, not the local `row`
- **Where:** spec §3.3 call site (`group_dot_bsoa(wbase, ridx, g)`), function signature `group_dot_bsoa(uint64_t wbase, uint row, uint g)`.
- **Issue:** For SITU=1, `row` (local 0..p.M-1) differs from `ridx` (row or row + p.M). The function uses its `row` parameter for the d plane (`row * (K>>8)`) and for qs/aux plane indexing (`... + row`). If an implementer passes the local `row` instead of `ridx`, the up rows read gate weights → bit differences on SITU=1. The spec’s call site is correct, but this is the single most likely implementation slip.
- **Fix:** keep the call passing `ridx`; add a debug_assert-style comment; the `bsoa_check` SITU=1 arm (0 bit diffs) is the catch.

### M4. `mmv6_choice_s` clamp placement and `mmv6_spec_soa` migration
- **Where:** `engine/src/tune.rs::mmv6_choice_s` (the `let wv = c % 100;` line) and `mmv6_spec_soa` call.
- **Issue:** (a) The clamp must mutate `wv` *before* `wgs` is computed (spec shows it there); (b) `mmv6_spec_soa(spec, true)` must become `mmv6_spec_soa(spec, t.soa.map_or(0, |s| s.c))` so BSOA tensors get `SOA = 2` in the shader constant. Leaving `true` (1) silently runs the row-major reader.
- **Fix:** as spec §3.3, plus B1’s post-`min_wgs` clamp.

### M5. `gemm_moe` guard ordering and `raw` split
- **Where:** `engine/src/engine.rs::gemm_moe`, the existing `ensure!(soa.is_none() || raw || a256, ...)` and `raw` computation.
- **Issue:** The BSOA guard `ensure!(!BSOA, "BSOA gate_up must dispatch gemm_mmq_gu_q8 ...")` must be evaluated **before** the existing plane-aware ensure, otherwise BSOA (raw=0, a256=false) trips the wrong message or, if the existing ensure is removed, reads plane bytes as canonical. The `raw = if bsoa { 0 } else { ... }` split must also be done before `raw = raw && rm == 8`.
- **Fix:** add the guard as the first SoA-related check in `gemm_moe`, then compute `raw` with the split, then the existing ensure.

### M6. Boot asserts must actually enumerate fmt-9 tensors and their down fmts
- **Where:** `engine/src/engine.rs::Engine::new` (spec §1.4 block).
- **Issue:** “any fmt 9 gate_up exists” and “every fmt 9 gate_up has a mmq down fmt (10 or 11)” require iterating `card.w.layers`; a trivially-true assert (e.g. checking only layer 9) would let a misconfigured model through. Also `hp.ff % 64 == 0` must use the *runtime* `hp.ff`, not a constant.
- **Fix:** loop over all layers’ `ffn_gate_up_exps.weight` with `fmt == 9` and the matching `ffn_down_exps.weight` with `fmt in {10,11}`; bail with the offending layer name.

---

## MINOR

### N1. `bsoa_load` row-bounds invariant is implicit
- **Where:** spec §2.2 `bsoa_load`.
- **Issue:** Safe only via boot assert `hp.ff % 64 == 0` + dispatch `m0 >= p.M` return. If someone relaxes either, OOB reads in d/qs/aux planes.
- **Fix:** add a shader comment stating the invariant; keep the guard.

### N2. `bsoa_check` negative controls must use the *wrong* reader, not just wrong bytes
- **Where:** spec §5.2 negative controls.
- **Issue:** “canonical bytes fed to SOA=2 reader” and “BSOA bytes fed to SOA=0 reader” must actually dispatch with `SOA = 2` / `SOA = 0` respectively. If both use `SOA = 1` (row-major), the control is vacuous.
- **Fix:** the test harness must set the spec constant to 2 / 0 explicitly, not rely on `t.soa_flag()`.

### N3. `mmv6_spec_soa` debug_assert and array sizes
- **Where:** `engine/src/gpu.rs::mmv6_spec_soa`.
- **Issue:** `debug_assert_eq!(spec.len(), MMV6_SOA_IDX)` (13) then push makes 14. For BSOA the pushed value is 2, which fits in `uint`. No overflow. Fine, but the `mmv6` shader’s `layout(constant_id = 13)` must be declared (it is).
- **Fix:** none beyond the signature change to `u32`.

### N4. `xpre_load` / `xpre_commit` array sizing
- **Where:** spec §2.2.
- **Issue:** `uint xw0[TN / 64u]` etc. are sized for `TN = 64` or `128`. Production fused dispatch uses `RN = 4` → `TN = 64`, so size 1. If a future experiment sets `RN = 8` (TN=128) without resizing, OOB. Acceptable for this patch; document.

### N5. Tail (small-n / small-K) coverage
- **Where:** spec §6.3 selftest filters.
- **Issue:** The prefill selftest uses items `{96,64,32}` and `{128,100}` to cross the 64-token item boundary, but does not exercise a K smaller than 256 or a single-item expert. Add a `{1}`-count or K=256 case to catch `k0 + 2*TK` tail bugs.
- **Fix:** add one more item list with a 32-token item.

### N6. Replay arm bit 27 is free (verified)
- **Where:** `engine/src/engine.rs` const block (bit 27 unused; comment says so).
- **Issue:** none — `ARM_GU_BSOA = 1 << 27` is safe. Verified by grep: bits 23,24,25,26,28,29 used; 27 free.

### N7. Boot repacker must fail (not silently upload canonical) for non-repackable fmt-9 shapes
- **Where:** spec §1.3 `layout_of`.
- **Issue:** If `CHERRY_GU_BSOA=1` and `soa_plan_b` returns `None`, must `anyhow::bail!` rather than fall back to canonical bytes (which would then be read by the BSOA reader → corruption). The spec says this; implementers must not “gracefully” fall back.

---

## Summary

- The spec’s overall reader inventory is sound: the only production prefill reader is the fused `gemm_mmq_gu_q8` (BSOA pf2 arm), decode/spec==2 go through `mmv6` (BSOA reader + WAVES clamp), and all other paths are either unreachable under the boot asserts or explicitly guarded.
- The real risks are **implementation-order** risks: (B1) `min_wgs` undoing the waves clamp, (B3) `soa_flag()` staying boolean, (B5/M5) guard ordering in `gemm_moe`, and (B2/M4) `mmv6_spec_soa` callers not being migrated to pass the layout kind.
- The boot repacker arithmetic (d@0 = 41,472; qs@41,472 = 1,368,576; aux@1,368,576; total 2,032,128) is correct and matches the canonical expert size exactly. No padding, no VRAM delta.
- The BSOA pf2 prefetch loop is race-safe *as written* (one barrier per step, strict `< end` tail guards, two-buffer double buffering); the main hazard is a future edit reordering the barrier or relaxing a guard.