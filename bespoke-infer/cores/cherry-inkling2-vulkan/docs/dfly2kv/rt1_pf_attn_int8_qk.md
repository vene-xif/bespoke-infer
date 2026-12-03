# Spec Red-Team Pass 1 — `attn_pf` INT8 QK + Packed-FP16 PV

Scope: `/home/vene/.gemini/.../scratch/spec_pf_attn_int8_qk.md` vs
`engine/shaders/attn_pf.comp` and `engine/src/engine.rs`. Focus: packed-FP16 PV
(`FP16=5` / PV-f16, projected 241.8→191.2 ms, 6.94e-4 PV relL2, 128 VGPR/0 spills)
and int8 QK on full/KVarN visits (~187 ms combined).

## BLOCKERS

**B1. Zero-scale division by zero in the int8 quantizer.**
Appendix A quantizes `q8[e]` with `round(clamp(qv[e][j] / q8s, -127, 127))`
after setting `q8s = mx > 0 ? mx/127 : 0`, and the K staging does the same with `sc`.
When a 32-dim block is all zero, `sc/q8s == 0` and the division is `0/0` → NaN,
then `int(NaN)` is undefined; the selftest's "zero-scale guard" (`kfix = 0`)
expects finite partials. Fix: guard every quantization site:
`if (q8s > 0.0) { ... } else { q8[e] = 0; }` and `if (sc > 0.0) { ... } else { q0/q1 = 0; }`.
Cite: spec Appendix A lines 488-513.

**B2. `Ks16` out-of-bounds shared write for `FP16 >= 3`.**
Appendix A sizes `Ks16` to `1×1` for `FP16 >= 3` (line 485) but the staging
fallback is `else if (FP16 != 0u)` (line 515), which writes `Ks16[key][...]`
for every key when `FP16 ∈ {3,5}`. That is an OOB shared-memory store on a
kernel already at 128 VGPR. Fix: split the fallback:
- stage `Ks16` only when `FP16 == 1 || FP16 == 2`;
- stage `Vs16` for every `FP16 != 0` (V stays f16 for all arms, including 5).
Cite: spec Appendix A lines 482-515, `attn_pf.comp` lines 43-44.

**B3. Replay-bit collision.**
Spec assigns int8 to bits 27/28 and packed-PV to bit 26, but bits 26 (`DENSE_I8`)
and 27 (`MOE_I8`) are already owned (per the supplied allocation note) and
22/23/24/25 are owned by QKVG/PKFMA/REGX/QKVR. Fix: use
`ARM_ATTN_PF_PV16 = 1 << 28` and `ARM_ATTN_PF_I8 = 1 << 29`, and renumber
the spec's `ARM_ATTN_PF_I8_FULL` to a genuinely free bit (15 or 30) — one bit
cannot distinguish mode 1 vs mode 2, so either keep two bits or accept
replay-cache misses across modes. Cite: spec §6.1 lines 313-317, §8 lines 423-425,
`engine.rs` lines 1027-1035.

**B4. `spec == 2` clamp leaves a separate PVF16 toggle armed.**
If PVF16 stays an independent toggle, `attn_pf_f16_eff_word`'s `arm.min(1)`
only clamps the `FP16` word; a separately armed PVF16 would still flip the
verify pipeline. Fix: either (a) drop the separate toggle and use combined
`FP16=5` (preferred — see M1), or (b) add `if (spec == 2) pvf16 = 0` at every
call site and in `arms_for`. Cite: `engine.rs` lines 966-971.

**B5. Non-uniform subgroup op in int8 K staging.**
Appendix A's `subgroupShuffleXor(mx, 1/2)` (lines 504-505) sits inside the
`if (kpos < khi)` staging guard (original `attn_pf.comp` line 161). For a block
whose tail keys are invalid, some lanes skip staging entirely, so the shuffle is
not executed uniformly within the wave → undefined behavior. Fix: compute `mx`
and run both shuffles for *all* threads (v is zero for invalid keys), and only
gate the store: `if (kpos < khi) { Ki8[...] = ...; if ((l8 & 3)==0) KSi8[...] = sc; }`.
Cite: spec Appendix A lines 501-514, `attn_pf.comp` lines 155-220.

## MAJORS

**M1. `FP16=5` combined vs. separate `PVF16` constant — pick one.**
§3's shaderstats rows and the §4 probe use the combined value `5` (int8 QK +
block-promote PV), and §8's snippet keys everything on `FP16 == 5`. But §8 also
proposes a *sixth* specialization constant `PVF16` (id 6) and a 7-word `pspec`.
These cannot both ship: the measured rows would no longer match the pipeline key.
Fix: keep combined `FP16=5` (no new spec constant, `pspec` stays 6 words) and
expose PVF16 as an engine env toggle that upgrades arm 3→5; replay bit 28 tracks
that toggle. Drop the "sixth spec constant" paragraph. Cite: spec §3 lines 170-177,
§6.2 line 338, §8 lines 423-427.

**M2. `pa` f16 accumulator ordering / precision.**
The §8 snippet accumulates `l += pp` and `pa[e] = fma(pf, Vs16, pa[e])` in the
same phase-2 loop, which is correct only if `m` has already been updated in
phase 1. A naive paste into the existing phase-2 loop (which runs *before* the
`m = m_blk` assignment in some readings) would use the stale `m` and overflow
`pa`. Fix: keep the two-phase structure of `attn_pf.comp` lines 251-291 —
phase 1 computes `m_blk`, rescales `l/acc`, sets `m = m_blk`; phase 2 then
accumulates `pa` with `pp = exp2((sc[key]-m)*LOG2E)`. Also zero `pa[8]` per
block and promote only after the key loop (`acc[e] += vec4(pa[e])`). Note the
f16 `pa` holds ≤16 terms of `pp·V` (`pp ≤ 1`, `|V| ≲ 6` → ≤96), so no
overflow, but subnormal `pp` for keys far below the block max silently vanish —
acceptable (measured 6.94e-4) but must be a stated, tested bound, not an
assumption. Cite: spec §8 lines 405-416, `attn_pf.comp` lines 251-291.

**M3. Engine wiring missing for the PV arm.**
`attn_pf_arm` (spec §6.1) has no PVF16 input and never returns 5; `attn_pf_f16()`
parsing accepts only 1/2/3. Fix: add `attn_pf_pv16() -> bool` (env
`CHERRY_ATTN_PF_PV16`), upgrade `attn_pf_arm`'s int8 result `3 → 5` when it is
on, and gate `arms_for` with `if pf_visit(k) && k.spec != 2 && attn_pf_pv16() { a |= ARM_ATTN_PF_PV16; }`.
Cite: spec §6.1 lines 295-305, `engine.rs` lines 4806-4807.

**M4. `pf_ref` has no quantization-aware mode.**
The selftest's "strong gate" (relL2 ≤ 2e-4 on `acc`) requires a CPU mirror that
applies the per-32 `amax/127` round-half-away to q and k. The current `pf_ref`
(`selftest.rs:6346`) is exact f32. Fix: add `quant: bool` to `pf_ref` and, when
set, quantize q/k per 32-dim block with `f32::round` before the softmax, then
compare with the 2e-4 band. Cite: spec §7 item 1, `selftest.rs` lines 6346-6402.

**M5. Non-vacuous selftest gating.**
`pf_pkfma_case` returns `Ok(0)` unless `CHERRY_ATTN_PF_F16=2` is set, so the
int8/PV paths are never exercised in a default `cargo test`. Fix: add
`pf_i8_case`/`pf_pv16_case` that call `pf_run(..., 3, ...)` and `pf_run(..., 5, ...)`
unconditionally (guarded only by `f16_supported()`), compare against the
quantization-aware mirror, and include the zero-scale (`kfix = 0` and `kfix = 4096`)
and KVarN boundary (`kb = 112, 240`) cases. Cite: spec §7 items 1-3,
`selftest.rs` lines 6439-6440.

**M6. `attn_pf_f16_eff_word(3, 2) == 1` and `attn_pf_f16_eff_word(5, 2) == 1`.**
The spec only lists the `3` case. With combined `FP16=5`, verify must also clamp
5→1. Fix: extend the unit test at `engine.rs:8801-8809` with the 5 case.
Cite: spec §6.1 line 311, `engine.rs` lines 966-968.

## MINORS

- **Int8 QK on KVarN pool keys pays one extra rounding** (6-bit → f32 → int8);
  the spec's "+6 % output relL2" claim is a simulation result, not a tested
  bound. Keep the marginal-error selftest case.
- **`round()` half-away agreement**: GLSL `round()` and Rust `f32::round` both
  round half away from zero; document this in the mirror so a future change to
  `rint`/`floor(x+0.5)` is caught. Cite: spec §9 "round() mismatch" row.
- **Invalid keys leave `Ki8`/`Vs16` uninitialized**; stage zeros for
  `kpos >= khi` so the (uniform) score dot stays finite. Harmless today but
  cheap insurance.
- **`KSi8` indexing** `KSi8[key][sl]` with `sl ∈ 0..3` matches the 4-lane
  block map; keep the `(l8 & 3) == 0` store guard.
- **Bit 11 and 15 are free**; if a second I8 mode bit is needed, use 15 (not 26/27).
- **`CHERRY_ATTN_PF_I8` and `CHERRY_ATTN_PF_F16=3` overlap**: spec says I8
  wins when both are set; make `parse_attn_pf_f16` reject/ignore "3" when I8
  is active to avoid double-arming. Cite: spec §6.1 lines 308-309.

## Recommended application order

1. Fix B1, B2, B5 in the shader (correctness, no perf change).
2. Adopt combined `FP16=5` (M1) and add the engine toggle + bit 28/29 (M3, B3).
3. Add `quant` mirror + non-vacuous selftests (M4, M5) and run `cargo test`.
4. Then measure shaderstats (expect 112/128 VGPR, 0 spills, LDS 11,264/14,336)
   and KL before deciding `I8=1` default.
