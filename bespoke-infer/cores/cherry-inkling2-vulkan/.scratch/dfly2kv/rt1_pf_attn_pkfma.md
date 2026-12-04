# Spec Red-Team Pass 1 — `CHERRY_ATTN_PF_F16=2` (pkfma)

Target: `scratch/spec_pf_attn_pkfma.md` vs `engine/shaders/attn_pf.comp`, `engine/src/engine.rs`.

## BLOCKER

### B1 — Replay-key predicate does not match visits that actually dispatch `attn_pf`
- **Where:** spec §4.3, `arms_for` snippet (`engine.rs` ~5629–5645).
- **Issue:** The spec gates `ARM_ATTN_PF_PKFMA` on `pf_arm = k.pf() && k.spec != 2`. But `attn_pf` is dispatched for any `pf_visit` (`engine.rs` `pf_visit`: `k.pf() || k.n >= 2 && pf_fam("attn")`), including small `pf_fam("attn")` batches where `k.pf()` is false. Those command buffers would be recorded with `FP16 = 2` but get a bit-clear replay key, so a later toggle could replay an `FP16 = 1`/`0` pipeline. This directly contradicts the spec's own comparison to `ARM_PF_NO_KVQ`, which correctly uses `pf_visit`.
- **Fix:** Gate the bit on `pf_visit(k) && k.spec != 2 && attn_pf_f16() == 2`, exactly like `ARM_PF_NO_KVQ`. Keep it out of `TIER2_ARMS`. Update §4.3 text and the `pf_arm` justification.

## MAJOR

### M1 — `gpu.rs` hard-error gate must accept the parsed value, not only the literal `"1"`
- **Where:** spec §4.4 (`gpu.rs` ~210–225); current code checks `== "1"` only.
- **Issue:** With the new parser, `"2"` must be a hard error on a non-f16 device. The current gate misses `"2"` and would silently downgrade. Whitespace/junk (`"2 "`, `"02"`) is also inconsistently treated as 0 by the parser but not hard-errored.
- **Fix:** In `gpu.rs`, set `wanted` from `CHERRY_ATTN_PF_F16` when the trimmed value is `"1"` or `"2"`; apply the same trim in `parse_attn_pf_f16` so the two sites agree.

### M2 — Future/out-of-window keys still execute the packed FMA before the causal guard
- **Where:** shader §3.2 score block (`attn_pf.comp` ~249–264).
- **Issue:** `d` (and the `subgroupShuffleXor` reduction) is computed for every staged key, including keys with `kpos > pos` or `kpos < lo`, before `sc[key]` is discarded. If such a key has a huge dequantized K, the f16 accumulator can overflow to Inf even though the result is unused; on RDNA2 this does not trap, but it makes the `non-finite rows` gate and the overflow case less trustworthy and can interact with NaN propagation in the shuffle.
- **Fix:** Keep the subgroup-uniform structure (do not branch before the shuffle), but clamp the FMA inputs for keys that fail `kpos >= lo && kpos <= pos` to zero, or compute `d` only after confirming the key is in range while retaining a uniform dummy shuffle. Document that staging already zeroes keys with `kpos >= khi`.

## MINOR

### m1 — Overflow-bound prose overstates the safe full-lane magnitude
- **Where:** spec §2.4.
- **Issue:** The text says the full 32-dim lane dot "may be up to 4× that (2.1e6)" with no f16 overflow. Each component accumulator is bounded by 65504, so the promoted f32 sum is bounded by `4 × 65504 = 262144`, not `4 × 524032`. The hard bound `qmax·kmax < 524032` is correct; only the 2.1e6 figure is wrong.
- **Fix:** Change to "up to `4 × 65504 = 262144`".

### m2 — Q f16 conversion can overflow independently of the product bound
- **Where:** spec §2.3/§2.4; shader `q16[e] = f16vec4(qv[e] * PKFMA_QSCALE)`.
- **Issue:** The bound constrains `qmax·kmax`, but if `kmax` is very small, `qmax` can exceed `64 × 65504 ≈ 4.19e6` and the scaled Q overflows to Inf during the f16 conversion even though the product bound holds.
- **Fix:** Either state the additional guard `qmax < 4.19e6` (true for all realistic activations) or clamp the scaled Q to the f16 range before conversion. No change needed for the shipped model.

### m3 — K staging has no pre-scale; overflow is caught only by the non-finite gate
- **Where:** spec §2.4/§7 risk register.
- **Issue:** Only Q is pre-scaled. A dequantized K above 65504 stages as Inf in both `FP16 = 1` and `FP16 = 2`, so the PK arm adds no new exposure, but the overflow case does not exercise a huge K.
- **Fix:** Rely on the existing `non-finite rows == 0` KL gate; optionally add one fixture row with a large K to `pf_pkfma_overflow_case`.

### m4 — `pf_pkfma_case` only exercises `f16` staging on two fixtures
- **Where:** spec §5.2 call sites (`kv_check`).
- **Issue:** The PK gate runs on `(kf,vf) == (1,1)` and KVarN `nf == 16` only. The non-f16 block formats and other KVarN widths are covered only by the (clamped) `pf_case`, so a format-specific staging bug in the PK arm would not be caught.
- **Fix:** Either extend `pf_pkfma_case` to the representative `(2,2)` and `(7,7)` fixtures, or document that `(1,1)` and KVarN6 are the only measured recipes and that `pf_case`'s clamp covers the rest.

### m5 — K.arms doc comment still claims bit 23 is free
- **Where:** `engine.rs` ~868 and ~2405.
- **Issue:** The comment must be updated to "bit 23 = attn_pf PK-FMA" so future work does not reuse it.
- **Fix:** Apply the comment edit from spec §4.3.

### m6 — `relb` table size in the old fixture was 4× too small (already fixed by spec)
- **Where:** old `pf_case`: `arena.alloc(g, 16 * 16)` bytes vs shader's `extent × 16` floats.
- **Issue:** The shader reads up to 1024 bytes; the old allocation was 256 bytes, so the test read uninitialized memory. The refactor fixes this; ensure the new `pf_run` keeps `relb.len() * 4 == 1024` and that `max_bias >= 0.05` actually trips when `rr`/`relb` are zeroed.
- **Fix:** Keep the non-zero `rr`/`snk`/`relb` fixture and the `max_bias < 0.05` guard; do not revert to zeroed buffers.

## Non-vacuity verdict

The refactor is substantially non-vacuous: it fixes the 4× undersized `relb` buffer, makes `rr`/`sink`/`relb` non-zero, adds an explicit bias-degeneracy guard, and the mutation controls (wrong RSCALE, dropped `.w`, missing pre-scale, removed RSCALE with overflow case, zeroed bias) all produce failures. One remaining gap is that the gate runs on only two fixtures (m4); the replay-key predicate gap (B1) is the more serious omission because it affects production command buffers rather than test coverage.
