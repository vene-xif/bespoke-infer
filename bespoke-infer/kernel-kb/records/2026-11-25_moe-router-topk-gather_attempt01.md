---
task: Inkling 2 MoE routing, 128 experts top-8 per row, F32 logits + bias, one 128-thread workgroup per row
platform: gfx1030
stage: refine
state: sync-bound
action: replaced thread 0's serial 128-step top-k scan with a rank-write gather (winners write (rank -> expert, prob) into shared memory, lanes e < k sum and normalize in parallel)
compiled: yes
correct: yes
tolerance: bit-identical ids and weights (same rank comparison, same summation order); engine G2 KL 0.0030-0.0059 vs golden, G3 / G4 bit-identical
latency_ms: router stage (mmv + gather) 1.23 -> 0.63 ms/token ungrouped profile (gather is the delta; the F32 mat-vec stayed on mmv)
speedup_vs_baseline: ~2 on the router stage
verifier: cherry-inkling2-vulkan bench-depth, AUX_NO_GROUPS=1 AUX_PROF=1 per-kernel profile, forward + cmp_logits.py, multi-check / decode-check / state-check
verdict: adopted
---

## Evidence
Ungrouped depth-0 profile: the `router` label dropped 1.23 -> 0.63 ms/step (96 dispatches/token) after the gather
rewrite alone (the autotuner kept `mmv` for the F32 `ffn_gate_inp` mat-vec, so the mmv6 experiment is not part of
this delta). Full step 12.9 -> 12.3 ms at depth 0.

## Why it worked or failed
127 of 128 lanes idled while thread 0 walked 128 LDS elements with a dependent branch; at ~121 router visits per
token the serial scan cost several microseconds per visit. The rank of each expert is independent
(`rk = sum_o(sel[o] > sel[e] || tie)`), so the k winners can scatter themselves into shared memory; ties resolve
identically and float ops keep their order, so the result is bit-identical.

## When to apply
Tiny top-k over N <= workgroup-size values inside one workgroup, dispatched many times per token (launch-latency
regimes): scatter-by-rank instead of single-thread gather.

## When not to apply
N >> workgroup size (needs a real selection network), or when downstream wants the full sorted order.
