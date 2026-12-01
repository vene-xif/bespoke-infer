---
task: attn_qsa load-path overhaul (ROI #11, CHERRY_QSA_LOAD bitmask 1/2/4/8)
platform: gfx1030
stage: refine
state: memory-bound (137 GB/s on the host-pool QSA gather, roadmap figure)
action: BK block-key hoist, BW one-probe-per-block dedupe, optional unroll-16 cached-K, one-key f16 V lookahead
compiled: yes (glslc + spirv-val incl. specialized QLOAD=15 and QCACHE=1/QLOAD=15)
correct: unknown on card (kv/qsa_cache/spec-check gates pending)
tolerance: bit-exact with QCACHE=0; existing trunc16 tolerance with QCACHE=1
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: spirv-val --target-env vulkan1.3 --scalar-block-layout attn_qsa.spv (+ spirv-opt specialization); cargo build/test; selftest kv/qsa_cache + spec-check + shaderstats pending
verdict: inconclusive
---

**Evidence:** BK/BW are scaled to `KMAX/4` from `qsa_kmax()` (ROI #9). The pre-pass writes BW's
0xFFFFFFFF miss sentinel for every block slot in `[0,nk)` before phase 1, and tests `raw >= 0`
before shifting so a -1 sel id never aliases the exact window. Mode 2 and VSC sentinels are never
prefetched; a staged f16 chunk is consumed only when slot, mode, scale and address still match.
`qsa_cache.glsl` remains an include, never a glslc input.

**Why it worked or failed:** the three per-key sel[] reads and two per-key tag probes per dispatch
collapse to one block-first read/probe; the V lookahead overlaps the next 16-B load with the current
key's accumulation. Register-only lookahead keeps the 0-spill budget plausible (measure it).

**When to apply:** only the individual bits that win a paired interleaved A/B on the real 32k workload.

**When not to apply:** QCACHE=0 parity path (new cache code dead-strips), any bit that spills or
loses ≥0.10 ms/step at W=0; keep those bits opt-in and record the dead end.
