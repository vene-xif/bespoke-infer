# Pass 3 Red-Team: Wave B attn_pf LOWREG (uncommitted diff)

Scope: attn_pf.comp, engine.rs, selftest.rs vs plan_impl_pf_attn_lowreg.md. Static + cargo check/test + glslc/spirv-val. No GPU run.

## BLOCKER
None found statically. Candidate hazards below do not break compilation or the CPU mirror; GPU gate still required.

## MAJOR

- **M1 — Selftest extent mismatch vs production (coverage, not correctness).** Fixture uses EXT=16 / push extent=16, but production `attention.relative_extent = 1024` (verified via gguf_dump on Inkling-2-Mini-UD-IQ3_XXS). Staging window logic is exercised only for dist 0..15; the 40-row / 520-vec4 capacity and the `< 40u` guard are never stressed at production extent. The bit-identity gate at extent=16 cannot catch an off-by-one in the extent-clamped dlo/dhi path. Recommend a second fixture or larger extent before flipping default.

- **M2 — Mutation-control CPU model is off.** `wave_b_mutation_control` computes `bias(dlo) = Σ rq · relb[(dlo+dist)*16]`, but the shader stages row `dlo+rr` and reads `dist` via `rr = dist-dlo`, i.e. relb[dist], not relb[dlo+dist]. The control still trips on a shift, so it proves non-vacuity weakly, but it does not faithfully model the staging index. The real proof must be the throwaway `dlo+1` GPU build (plan §4.6), which has not been run.

- **M3 — `dist - dlo < 40u` underflow is only "slowdown, never wrong" if the fallback reads rq from LDS.** In the global-fallback branch (variant 2) and the variant-1 else branch, rq is read from `LRL[qi*5+i]` (LDS) while relb is global. If rq staging (sl==0 write) were stale, fallback would be wrong, not just slow. The write is gated on `sl == 0u && live` and visible after the kb-loop top barrier, so it is safe today, but the span-guard's safety claim ("never wrong logits") depends on that invariant. Add a comment or assert at both read sites.

- **M4 — Bit 23 in TIER2_ARMS keys off rounded `rec_n`, not raw `n`.** For n=9..15, `pf_visit(kp)` is false but `pf_visit(kt)` (rec_n=16) is true, so the replay key carries bit 23=1 while dispatch `pf_lowreg(k)` (raw n) returns 0 and the attn_pf block is skipped. Harmless for correctness (bit is key-only, pspec lr unused on non-pf visits) but inflates CB count and contradicts the comment "matching the dispatch's pf_visit(k) predicate." Either gate the bit on raw n in arms_for, or document the churn.

## MINOR

- **m1** — `rq[LOWREG == 0u ? 4u : 1u]` leaves an unused `rq[1]` in variants 1/2 (acknowledged plan m5).
- **m2** — dead 5th vec4 slot per LRL row (stride 5, only 4 used) wastes 1,040 B of the 8,320 B table; keep per plan (bank stride).
- **m3** — staging comment claims "≤35 rows" but dhi is clamped to extent-1; with extent=1024 the window can still be ≤35 due to segment span, but the comment should state the invariant depends on `pos_last-pos_first ≤ RT-1`, not extent.
- **m4** — `pf_lowreg_case` CPU mirror uses a single chunk (ksplit assumed false); for KVarN formats ksplit is true at production scale but gz=1 in selftest, so chunk 0 covers all keys. Fine for n≤8.
- **m5** — `pf_lowreg_sweep` KVarN format (14,14,7,7) skips src32 but runs lr=0/1 only (lr=2 clamped). Coverage of variant 2 on f16+KVarN remains untested by selftest; GPU shaderstats covers it.
- **m6** — KB bookkeeping: `records/2026-12-01_attn-pf-lowreg_attempt01.md` claims "98/98 shaders validate" and "35 tests pass"; verified cargo test (35 pass) and glslc+spirv-val on attn_pf.comp (pass) but not the full 98-shader sweep.

## Static verification performed

- `cargo check` (engine crate): pass.
- `cargo test --release` (bespoke-cherry-inkling2): 35 passed, including `wave_b_mutation_control`.
- `glslc -O --target-env=vulkan1.3 ... attn_pf.comp` + `spirv-val`: pass.
- Production extent confirmed 1024 (gguf_dump); relative_length 16.
- No GPU run performed (no hardware access in this pass).

## Verdict: GO for GPU gate

Static code is sound; no blocker prevents running §7. Address M1/M2 before claiming the gate is non-vacuous, and M4 before relying on CB-replay churn numbers. Default stays 0 (HEAD) until the gate passes.