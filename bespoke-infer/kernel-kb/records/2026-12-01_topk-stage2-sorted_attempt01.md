---
task: topk stage-2 32-round tail via a register-only sorted hand (ROI #10-D, CHERRY_TOPK_S2)
platform: gfx1030
stage: refine
state: unknown (profiles pending; roadmap attributes 0.072 ms to both dispatches)
action: spec id 1; mode 1 bitonic-sorts 8 packed keys once per thread, offers the head to the unchanged best_pair reduction
compiled: yes (glslc + spirv-val incl. specialized S2MODE=1)
correct: unknown on card; selftest both modes pending
tolerance: exact id + raw value bits vs CPU top-32 oracle (ties, NaNs, 2 rows)
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: spirv-val --target-env vulkan1.3 --scalar-block-layout topk.spv (+ spirv-opt specialization 1:1); cargo build/test; selftest --filter topk pending
verdict: inconclusive
---

**Evidence:** key = `(sortv(v)<<32)|(0xFFFFFFFF-id)` is exactly the value best_pair compares. The
6-stage network was checked on 10,000 random 8-key permutations. Exhausted threads offer
`0xF0000000+t` (high junk id, never 0), so they rank below every real key including NaN partials.

**Why it worked or failed:** 8 sortable-value computations and 8-way scans per round become 24
compare-exchanges once plus one shift of the winning thread; the cross-wave reduction is untouched.

**When to apply:** only if paired A/B and shaderstats show a win with 0 spills.

**When not to apply:** stage 0 (unchanged), CHERRY_NO_TOPK host path, any default flip before A/B.
