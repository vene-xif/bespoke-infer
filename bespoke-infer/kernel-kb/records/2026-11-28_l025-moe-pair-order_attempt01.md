---
task: stable ascending-expert MoE pair permutation (moe_pair_order.comp + mmv6 SORTED constant_id 11), gfx1030 batch-1 decode and spec=2 verify
platform: gfx1030
stage: refine
state: unknown
action: dispatch a 64-thread permutation kernel after the router and have mmv6 stream experts in ascending id order via ids[64+z]
compiled: yes
correct: yes
tolerance: bitwise (forward f32 compare + spec-check 0 mismatches)
latency_ms: 15.0 -> 15.6 ms per decode step (net loss)
speedup_vs_baseline: 0.96 (rejected)
verifier: selftest --filter moe (2 permutation cases), AUX_PROF=1 bench-depth 3x, forward bitwise vs baseline, spec-check widths 0,3
verdict: rejected
---

**Evidence.** The permutation writes `ids[64+rank] = slot` with ties in router order; selftest passes distinct
and duplicate-id cases, mmv6 output is bitwise identical (`forward` compare, spec-check 0 mismatches). At n=1
(8 pairs) and n=4 verify (32 pairs), `moe_gate_up` 2.32 -> 2.40, `moe_down` 1.70 -> 1.76, depth-0 step
15.0 -> 15.6, GPU sum 12.71 -> 13.16; 32k step 16.8 -> 17.3. `CHERRY_MOE_SORTED` stays 0.

**Why it failed.** Each pair list is only 8/32 entries; reordering cannot amortize the extra dispatch and the
coherent scratch write/read, and the weights are already warm enough that expert locality does not pay.
The ungrouped MoE path is bandwidth/latency bound, not cache-miss bound at these shapes.

**When to apply.** Revisit only with >=64 pairs per visit (larger top_k) or measured cross-expert reuse in a
profiler. `tune_one` must keep `sorted=false`: its synthetic ids buffer has no `ids[64+]` scratch.

**When not to apply.** Batch-1 decode or W3 verify on this model; never with grouped mmv7 MoE (it ignores SORTED).
