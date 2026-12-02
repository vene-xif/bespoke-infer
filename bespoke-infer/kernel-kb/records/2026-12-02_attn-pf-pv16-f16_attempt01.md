---
task: cherry gfx1030 prefill attention `attn_pf`, 21-row x 24-head tiles over 128-d q/k/v with f16 KV staging; packed-f16 QK plus a block-local f16 PV accumulator promoted once per 16-key block (`CHERRY_ATTN_PF_F16=5`, spec id 4 = 5)
platform: gfx1030
stage: refine
state: unknown (no ABBA/shaderstats run in this pass; plan projects an occupancy-limited 128-VGPR / 0-spill shape)
action: Keep the shipped `v_pk_fmac_f16` QK path (PKFMA_QSCALE = PKFMA_RSCALE = 1.0) and replace the per-key f32 PV FMAs with an f16 `pa[8]` accumulator over the 16-key block, promoted to `acc[8]` after the online-softmax rescale; add the arm-5 env word, replay bit 28, shaderFloat16 gate and a wave32 5-vs-1/2 selftest.
compiled: yes (99/99 `.comp` files: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout; cargo build --release --bin cherry-inkling2-vulkan clean)
correct: yes for the new arm on both GPU fixtures (arm 5 vs 1 and vs 2, fmt 1/1 and KVarN fmt 16: 0 mismatches); overall `--filter kv` still exits 1 on pre-existing QSA / attn3 verify / f16 CPU-mirror failures
tolerance: dm <= 2e-2, dl <= 8e-2, rel_l2 <= 2e-2, nonfinite == 0 (per r/g/hj, both comparisons); bias guard max_bias >= 0.05
latency_ms: unknown (owner ABBA pending; plan projection -50.6 ms on attn_pf at 4k)
speedup_vs_baseline: unknown
verifier: glslc + spirv-val 99/99; cargo build --release --bin cherry-inkling2-vulkan; cargo test --release -p bespoke-cherry-inkling2 (38/38); MESA_SHADER_CACHE_DISABLE=1 CHERRY_ATTN_PF_F16=5 cherry-inkling2-vulkan selftest --filter kv (two `pv16` lines, 0 mismatches each)
verdict: inconclusive (strict default 0 until the owner's shaderstats, KL, spec-check and ABBA gates pass; no deploy, no service touched)
---

**Evidence:** the whole f16 PV body is under `if (FP16 == 5u)`; the QK dot and q staging now branch on `FP16 == 2u || FP16 == 5u`, so arms 0/1/2 keep their prior GLSL and arm 5 stages Ks16/Vs16 exactly like arm 2 (no new LDS, no push change, `pspec` stays 6 words). `attn_pf_f16_eff_word(5, 2) == 1`, so spec=2 verify keeps arm-1 staging; replay bit 28 is ORed only for `pf_visit(k) && spec != 2 && arm == 5`. Host: 99/99 shaders compile+validate, release binary builds, 38/38 tests pass (including strict `5` parsing and the 5->1 spec clamp). GPU (RX 6900 XT, cold shader cache): `pv16 fmt 1/1 ... mismatches 0 ok` and `pv16 fmt 16/16 ... mismatches 0 ok`; the same run's 73 other failures are the known f16 CPU-mirror band, `qsa_union`, `qsa_cache` and `attn3 verify-shape` failures already documented in `engine/LOG.md` L-060; they do not touch arm 5.

**Why it should work:** the QK dot was already the packed `v_pk_fmac_f16` path; PV previously converted each f16 V slice to f32 and did 8 f32 FMAs per key, which dominated the instruction count. Accumulating the (<=16) `pp*V` terms in f16 cuts those f32 FMAs to 8 vec4 adds per block. `pp <= 1` and |V| stays small enough that 16 terms cannot overflow f16; the online-softmax rescale stays exact on the f32 `acc`, with only the intra-block sum rounded to f16. Keys far below the block max can lose subnormal `pp` terms (plan measurement 6.94e-4 relL2), which is inside the selftest band.

**When to apply:** cherry prefill (`spec != 2`) visits that already take the wave32 f16 pipeline, only after shaderstats confirms <=128 VGPR / 0 spills and LDS 11,264 / 14,368 B for specs 7,7,7,7,5,0 and 16,16,7,7,5,0, and after paired ABBA + KL/spec-check gates land. `CHERRY_ATTN_PF_F16=5` is the strict opt-in; replay bit 28 isolates cached CBs.

**When not to apply:** decode, spec=2 verify (clamped to 1), wave64 twin, hardware without `shaderFloat16`, or any deployment whose bundle was recorded without bit 28. Default stays 0 when the env is unset.

**Pending owner evidence:** no shaderstats table, ABBA timing, KL or logit parity was measured here; the 241.8 -> 191.2 ms / -50.6 ms numbers in the plan are projections, not measured results.
