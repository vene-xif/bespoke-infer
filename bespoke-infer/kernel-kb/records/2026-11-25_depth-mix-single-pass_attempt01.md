---
task: Inkling 2 depth mix (6 states + 1 query, D = 2304, RMS-normed output, rows = 1 at decode), ~120 mixes per token
platform: gfx1030
stage: refine
state: launch-bound
action: single-pass mix_fused - one 256-thread workgroup per row loads all 9 slices of all state vectors into
registers (float vs[9][6], qv[9][4]), accumulates the 60 Gram / query-dot sums across slices in registers, reduces
once across the workgroup, computes the softmax coefficients and writes the outputs (half the dispatches, half the
VRAM reads, one barrier per mix)
compiled: yes
correct: yes
tolerance: G2 KL 0.0035 (short k6v6) - different summation order, inside the gate; G3 / G4 bit-identical
latency_ms: mix stage 2.22 ms/step vs mix_a + mix_b 0.98-1.09 (ungrouped profile, depth 0); full step 13.0 vs 12.4
speedup_vs_baseline: 0.45 (loss)
verifier: cherry-inkling2-vulkan bench-depth (CHERRY_NO_MIX_FUSED=1 A/B), AUX_NO_GROUPS=1 AUX_PROF=1
verdict: rejected
---

## Evidence
120 dispatches/token of ONE workgroup each (256 threads) vs 120 x (9 + 9) workgroups for the two-phase mix: on a
60-CU card one workgroup per row cannot hide the 9-slice load + 60-value LDS-reduction latency, and the ~150 live
floats pressure registers (spill). Halving dispatches and VRAM reads did not pay because the kernel was neither
dispatch- nor bandwidth-bound at batch 1, it was latency-bound with too little work in flight.

## Why it worked or failed
Fewer-than-SM workgroups is the classic wrong fusion direction at batch 1: the win of fusing two passes only
exists when the passes are bandwidth- or dispatch-bound. The old split parallelizes each row over 9 slices x 2
passes = 18 workgroups, which is exactly the parallelism the fused version threw away.

## When to apply
The two-phase mix stays (mix_a + mix_b). Re-test only for batch >= ~8 rows (prefill-sized grids already have
enough workgroups) or on a card with far fewer CUs.

## When not to apply
Batch-1 decode mixes on many-CU GPUs; also any "hold N x wide rows in registers" fusion without checking register
pressure (kernel-kb dead-ends on gfx803 already warn about private-memory spill).
