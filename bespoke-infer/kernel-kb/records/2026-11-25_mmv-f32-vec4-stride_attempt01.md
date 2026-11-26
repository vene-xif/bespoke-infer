---
task: Inkling 2 decode F32 dense mat-vec (mmv): the router ffn_gate_inp K = 2304 M = 128 and the loop-control
ctrl_down K = 4608 M = 64 rows - 64 lanes stride the weight row and x by vec4 (16 B coalesced loads, exactly
K/256 iterations per lane, no idle half-subgroup on the 8-unit tail round at K = 2304)
platform: gfx1030
stage: refine
state: memory-bound
action: VF4 spec-constant fast path in mmv.comp for dense F32 with K % 256 == 0, engine-side toggle
compiled: yes
correct: yes (fp32 reassociation: different order from the unit loop - would have broken bit-exact G3 if adopted)
tolerance: selftest dense-F32 rows ok with the branch on
latency_ms: isolated paired A/B with forced tuner choices (n=3 blocks, k6v6, n=64): V4 mmv 10.9 / 20.5 vs legacy
unit-loop mmv 10.9 / 20.4 ms at depths 0 / 250000 - indistinguishable; side effect: the vec4 kernel measured slower
than legacy in tune_one's 8-warm-repeat loop, so the (re-keyed v16) autotuner handed both shapes to mmv6-wave2, and
that choice cost 11.7 / 21.2 ms in the engine (+0.8 ms/step)
speedup_vs_baseline: 1.00
verifier: cherry-inkling2-vulkan bench-depth paired blocks with forced tune files (tA/tB/tC/tD seeds)
verdict: rejected
---

## Evidence
hardware/gfx1030/membw_and_matvec_baseline.md already said vec4 staging loses at low workgroup counts (274 vs
507 GB/s); these shapes are 64-128 workgroups over 0.5-2 MB tensors that live in the 128 MB Infinity Cache. The
vec4-strided kernel tied the scalar dword unit loop on the engine (both Infinity-Fabric-speed from cache) and lost in the warm tuner loop,
which then made a cold-cache-worse choice (mmv6 LDS staging) win the key. Full revert including the CANDIDATES_VERSION
bump, so the cached v15 choices stay.

## Why it worked or failed
RDNA2 buffer loads issue per-dword regardless (scalar 4 B x 32 lanes coalesces to full wavefront transactions);
vec4 only reduces instruction count, which is not the limit here, while the extra V4 addressing math and 4-lane
granularity cost real time at these low occupancy shapes.

## When to apply
Nothing on gfx1030: dword strides stay.

## When not to apply
Low-workgroup-count mat-vecs / streaming loads on this card (see membw_and_matvec_baseline.md); any kernel where the
autotuner's warm-loop ranking decides adoption - isolate kernel speed from tuner choice before adopting.
