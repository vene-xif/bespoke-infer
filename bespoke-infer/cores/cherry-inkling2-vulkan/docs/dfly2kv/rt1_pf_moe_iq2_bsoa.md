# Red-Team Pass 1 — IQ2 (fmt 6/7/8) gate_up BSOA

Scope: NVFP4 down deferred. Focus is the IQ2_XXS/XS/S block-major BSOA path. Findings are against `spec_pf_moe_iq2_nvfp4_bsoa.md` (§1, §3, §4, §7) plus the base fmt-9 BSOA implementation in `bespoke-infer/cores/cherry-inkling2-vulkan`.

## BLOCKER

### B1 — `soa_layout_block` is still fmt-9-only
- File: `engine/src/model.rs` (function `soa_layout_block`, around the `if fmt != 9` guard).
- Spec §1.2 says "accept `6 | 7 | 8 | 9`", but the current code returns `None` for every IQ2 format. Without a per-format implementation, `soa_plan_b` returns `None` for all IQ2 tensors, boot fails closed, and no BSOA expert is produced.
- Fix: implement per-format plane sizes:
  - fmt 6: `d = rows*sb*2`, `a = align32(d)`, `qs = rows*sb*32`, `b = a + qs`, `total = b + rows*sb*32`.
  - fmt 7: `a = align32(d)`, `qs = rows*sb*64`, `b = a + qs`, `total = b + rows*sb*8`.
  - fmt 8: `a = align32(d)`, `qs = rows*sb*64`, `b = a + qs`, `total = b + rows*sb*16`.
  - fmt 9 unchanged: `qs = rows*sb*64`, `extra = rows*sb*32`.
- Keep the existing `total == canonical` gate; for the shipped shapes all four are exact (verified: 1,368,576 / 1,534,464 / 1,700,352 / 2,032,128).

### B2 — `group_dot_bsoa` is fmt-9-only and cannot be reused blindly
- File: `engine/shaders/mmv6.comp` (`group_dot_bsoa`, currently hard-coded IQ3_XXS tree).
- The spec §1.4 pseudocode lists field reads but not the full FP expression tree. The implementer must **not** reuse fmt-9's `(q & 255u) / (q >> 8u)` combined-16-bit logic for IQ2.
- Required branches:
  - fmt 6: `gq = u16(a, (bi*2)*rows+row) | u16(a, (bi*2+1)*rows+row) << 16`; `aux = u32(b, bi*rows+row)`; for `l = 0..4`: `gi = (gq >> (8*l)) & 255`; `s += gd(TB(2*gi), TB(2*gi+1), TB(KS_OFF + ((aux >> (7*l)) & 127)), xv(xo+2*l), xv(xo+2*l+1))`; return `d * (0.5 + float(aux >> 28)) * 0.25 * s`.
  - fmt 7: `q01/q23` as two u32, `sc = u8(b, bi*rows+row)`; for `l = 0..4`: `q = (l<2 ? q01 : q23) >> (16*(l&1)) & 0xFFFF`; `gi = q & 511`; `v = gd(TB(2*gi), TB(2*gi+1), TB(KS_OFF + (q >> 9)), ...)`; split `s0` (l<2) / `s1` (l>=2); return `d * 0.25 * ((0.5 + float(sc & 15)) * s0 + (0.5 + float(sc >> 4)) * s1)`.
  - fmt 8: `qs = (a0 & 0xFFFF) | ((a1 & 0xFFFF) << 16)`; `sg = (a0 >> 16) | ((a1 >> 16) << 16)`; `hxsc = u16(b, bi*rows+row)`; `qh = hxsc & 255`; `sc = hxsc >> 8`; for `l = 0..4`: `gi = ((qs >> (8*l)) & 255) | ((qh << (8 - 2*l)) & 0x300)`; `v = gd(TB(2*gi), TB(2*gi+1), (sg >> (8*l)) & 255, ...)`; split `s0/s1`; return `d * 0.25 * ((0.5 + float(sc & 15)) * s0 + (0.5 + float(sc >> 4)) * s1)`.
- Missing any of these branches makes the IQ2 BSOA decode path return fmt-9-shaped garbage.

### B3 — d-plane indexing differs between fmt 9 and IQ2 BSOA
- `engine/shaders/mmv6.comp` (`group_dot_bsoa`) and `engine/shaders/gemm_mmq_gu_q8.comp` (`bsoa_load`).
- fmt 9 BSOA keeps `d` **row-major**: `row * (K >> 8) + sb`.
- IQ2 BSOA makes `d` **block-major**: `sb * rows + row`.
- The spec states this, but it is the single most likely copy-paste error. If fmt 9's formula is reused for fmt 6/7/8, every weight scale is read from the wrong row and the output is silently wrong.
- Fix: branch on `FMT`: fmt 9 uses `row * (p.K >> 8u) + sb`; fmt 6/7/8 use `sb * rows + row`. Rust repack must keep `dst[(s * rows + row) * 2] = p[0..2]` (block-major) for IQ2, while fmt 9 keeps `dst[(row * sb + s) * 2]` (row-major).

### B4 — SITU wave clamp must be updated in two places, not one
- Files: `engine/src/tune.rs` (`mmv6_choice_s`, line `if situ && t.fmt == 9 && ...`) and `engine/src/engine.rs` (post-`mmv6_min_wgs` clamp, line `... && t.fmt == 9`).
- Spec §1.4 mentions only `tune.rs`, but `engine.rs` contains the same predicate. Leaving either as `fmt == 9` means IQ2 BSOA under SITU=1 can run at `WAVES == 1`, reading half-populated 32-B sectors.
- Fix: change both predicates to `matches!(t.fmt, 6 | 7 | 8 | 9) && t.soa.is_some_and(|s| s.c == SOA_BLOCK)`.

### B5 — BSOA decode selftest does not yet cover IQ2
- File: `engine/src/selftest.rs` (`bsoa_check`, currently fmt 9 only).
- The spec §1.5 / §4 gates require canonical-vs-BSOA `to_bits` parity for fmt 6/7/8, but the existing `bsoa` filter only instantiates the fmt-9 fixture. Without extending it, the new `group_dot_bsoa` IQ2 branches ship unverified.
- Fix: generalize `bsoa_check` to iterate fmt 6/7/8/9 (or add a per-format helper), using `soa_repack_b(fmt, ...)` and `mmv6_spec_full(fmt, ...)` with the correct `g_tlo`/table loads. Keep the mutation negative control (below).

### B6 — Non-vacuity mutation offsets are fmt-9-specific
- File: `engine/src/selftest.rs` (`bsoa_check` mutation block: `h0 = sp_b.a`, `h1 = h0 + rows * 4`).
- That offset assumes the first plane is a 4-byte fmt-9 qs half. For IQ2:
  - fmt 6 q plane element is 2 bytes; swap two adjacent 2-byte (or 4-byte) q entries, e.g. `h0` and `h0 + 2`.
  - fmt 7/8 q plane element is 4 bytes; swap `h0` and `h0 + 4`.
- The control must still assert `d1 > 0`, `d2 > 0`, `dm > 0`, finite output. Otherwise a no-op mutation can make the gate vacuous.
- Fix: make the mutation offset depend on `fmt` (2 bytes for fmt 6, 4 bytes for fmt 7/8/9) and keep the swapped-halves assertion.

## MAJOR

### M1 — Boot assert "fmt 9 existence" is stale
- File: `engine/src/engine.rs` (boot assert loop, `fmt_of(...) == Some(9)`).
- With IQ2 BSOA adopted, the assert should accept `6 | 7 | 8 | 9` so a model whose gate_up is all IQ2 (or mixed) does not fail boot, and the error message should say "fmt 6/7/8/9".
- Fix: `matches!(crate::model::fmt_of(di.unwrap().ty).ok(), Some(6) | Some(7) | Some(8) | Some(9))`.

### M2 — Production decode must stay row-major/canonical; do not route the BSOA twin to decode
- Files: `engine/src/engine.rs` (prefill uses `gu_bsoa_name`; decode uses `ffn_gate_up_exps.weight`); `engine/shaders/mmv6.comp`.
- The BSOA twin is prefill-only. Decode and `spec == 2` verify keep the row-major/canonical tensor, so they use `group_dot_soa` / `group_dot`, not `group_dot_bsoa`. `group_dot_bsoa` exists for selftest and future use only.
- Risk: if an implementer routes `SOA == 2` into the production decode path, grouped decode (n ≥ 2) and dedup behavior change and the fmt-9 "pos 62" class of mismatch returns.
- Fix: keep `moe_dedup_gu` refusal for BSOA (`engine.rs` already has this) and keep decode on the original tensor. The IQ2 BSOA selftest must exercise `group_dot_bsoa` in isolation, as `bsoa_check` does for fmt 9.

### M3 — Spec wording conflates `soa` and `bsoa` filters
- Spec §1.5 says "selftest `soa` arms for fmt 6/7/8 ... and the mmv6 reader", but `soa_check` tests row-major SoA only. BSOA decode is the `bsoa` filter.
- Fix: update the gate to explicitly require both `--filter soa` (row-major, fmt 6/7/8/9) and `--filter bsoa` (block-major, fmt 6/7/8/9) with zero `to_bits` diffs.

### M4 — `repack_expert_bsoa` dispatch must be added
- File: `engine/src/model.rs` (`soa_repack_b` calls `soa_plan_b`, then `repack_expert_bsoa`).
- `repack_expert_bsoa` is currently fmt-9-only. The spec's proposed `repack_expert_bsoa_iq2` must be wired behind `match fmt { 9 => old, 6|7|8 => new }`; otherwise `soa_repack_b` either panics (`unreachable!`) or returns the wrong bytes.
- Fix: implement the dispatch and delete the old single-format function name in favor of the matched one.

### M5 — Prefill `bsoa_load` d read must stay block-major for IQ2
- File: `engine/shaders/gemm_mmq_gu_q8.comp` (`bsoa_load`, line `dd = uint(U16(... sb * rows + wrow) ...)`).
- This is correct as written in the spec, but it differs from fmt 9's `wrow * (p.K >> 8) + sb`. A refactor that "unifies" the d read across formats will silently break IQ2 scales.
- Fix: keep `FMT`-branched d addressing: IQ2 uses `sb * rows + wrow`; fmt 9 uses `wrow * (p.K >> 8) + sb`.

### M6 — Prefill IQ2 decode must not reuse fmt-9's combined q addressing
- File: `engine/shaders/gemm_mmq_gu_q8.comp` (`bsoa_decode_w`).
- The spec's IQ2 branches are correct as written, but they must be implemented as separate branches, not as "fmt 9 plus a few offsets". In particular:
  - fmt 6: `qd` is two u16 grid bytes per `h`; sign indices come from `aux`, not from `qd >> 8`.
  - fmt 7: `gi = q & 511`, sign index `q >> 9`.
  - fmt 8: `qs`/`sg` are assembled from two u32 halves; `qh`/`sc` come from the u16 aux.
- Fix: copy the spec branches verbatim and run shaderstats + hash gates per format.

## MINOR

### N1 — `soa_layout_block` alignment is exact for the shipped shapes
- All four totals are exact multiples of 32 and equal canonical bytes (checked above). No padding is introduced for `rows = 2304`, `sb = 9`. The `align32` calls are still required for generality and must remain.

### N2 — `SM[16]` init is already present
- `engine/shaders/gemm_mmq_gu_q8.comp` already has `if (FMT <= FMT_IQ2_S && t < 16) SM[t] = sign_mask4(t);`. No change needed; do not remove it when adding IQ2 branches.

### N3 — Fused dispatch word 7 is already BSOA-aware
- File: `engine/src/engine.rs` (fused spec array, `if gu.soa.is_some_and(|s| s.c == SOA_BLOCK) { 0 } else { 1 }`).
- No change needed for IQ2; the BSOA twin already selects `RAW = 0`.

### N4 — Prefill tail-K handling is already safe
- `engine/shaders/gemm_mmq_gu_q8.comp` BSOA loop guards initial prefetch with `kb + TK < end`, commits only when `k0 & 255 == 224`, and runs `dots(b)` on every wave including skipped ones before the barrier. No change needed for IQ2; keep the same structure.

### N5 — Prefill `HALF_SCALE` / `Ws` indexing is correct as specified
- fmt 6: `HALF_SCALE == false`, so `Ws[b][0][r]` receives the single scale.
- fmt 7/8: `HALF_SCALE == true`, so `Ws[b][h][r]` receives the per-half scale.
- Do not "simplify" this to `Ws[b][0][r]` for all IQ2 formats.

### N6 — Tune key already separates BSOA choices
- `engine/src/tune.rs` already appends `-bsoa` when `soa.c == SOA_BLOCK`. No change needed beyond the clamp predicate.

## Verification requirements (must pass before default leaves 0)

1. `cargo test -p bespoke-cherry-inkling2 -- --filter soa` and `--filter bsoa` both report 0 `to_bits` diffs for fmt 6/7/8/9.
2. `bsoa_check` mutation control must show `d1 > 0`, `d2 > 0`, `dm > 0` for every SITU (0/1) and every fmt (6/7/8/9).
3. Shaderstats cold cache: gu fmt 6/7/8 BSOA ≤ 128 VGPR, 0 spills, scratch 0, LDS 14,336 / 15,360.
4. `--spec-check --widths 0,1,3,7` with 0 mismatches on the IQ2 BSOA decode path (in isolation, not production decode).
5. Boot with `CHERRY_GU_BSOA=1` on a mixed IQ2 + fmt-9 model: no panic from the fmt-6/7/8/9 existence assert.

## Summary

The layout arithmetic in §1 is correct and byte-exact. The real risks are implementation traps: `soa_layout_block`/`repack_expert_bsoa` still reject IQ2, `group_dot_bsoa` still assumes fmt 9, the d-plane addressing flips from row-major to block-major, and the SITU wave clamp exists in two files. Fix those six blockers before any IQ2 BSOA code lands.