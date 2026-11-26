---
task: inkling2 decode mat-vec autotuner (tune.rs, RX 6900 XT): candidate set for dense/moe shapes where mmv6 applies;
the motivating observation was attn_k 0.66 ms/step vs attn_v 0.15 ms/step with identical [2304 -> 1024] Q8_0 shape
platform: gfx1030
stage: refine
state: memory-bound
action: REJECTED attempt - excluded the whole-row LDS staging candidates (mmv3, mmv4) wherever mmv6 was available,
because tune_one times 8 back-to-back dispatches and the 128 MB Infinity Cache flatters staging kernels; kept the
winning half: added codebook-through-cache (TLDS = 0) mmv6 candidates 3100 + waves for the IQ formats, CANDIDATES_VERSION 15
compiled: yes
correct: yes
tolerance: G2 gate (KL <= 0.0188, top-1 >= 96 %, dNLL <= 0.02); G3 / G4 bit-identical (both with and without the filter)
latency_ms: paired A/B n=6 x 64 steps k6v6: filtered 11.10 / 12.20 / 13.10 / 16.50 / 20.60 vs open candidates 10.80 / 12.00 / 12.85 / 16.20 / 20.40 ms/step at depths 0 / 8k / 32k / 131k / 250k - the filter is 0.2-0.3 ms/step SLOWER
speedup_vs_baseline: 0.98 (rejected)
verifier: bench-depth paired interleaved blocks (CHERRY_TUNE_DIR per variant); AUX_NO_GROUPS=1 AUX_PROF=1 stage times
verdict: rejected
---

## Evidence
(1) The k-vs-v asymmetry that motivated the filter is not a kernel-choice effect at all: attn_k and attn_v share one
tune key (`f2-k2304-m1024-rb2448-dense-nb1`), so they always ran the same kernel - v was never faster because it
picked mmv6. Ungrouped profile: k 0.64-0.69, v 0.12 with the same choice; switching k's pick to mmv6 (the filter
made the tuner do it) did not move k. [INFERENCE] The gap is positional: k is the first large consumer of the conv /
norm output stage in the recorded command buffer and absorbs the pipeline bubble; the profiler timer starts at
dispatch, not at first load.
(2) With the filter the engine was consistently 0.2-0.3 ms/step slower at every depth (n=6 paired blocks); the open
candidate set's picks (mmv4 R4 for k / rel again, mmv6 3004 for o) measure faster in the engine than the
streaming-only picks. mmv4's LDS staging is per-dispatch (rows are read once from DRAM per workgroup either way),
so the warm-cache tuning bias does not transfer to real decode the way the plan assumed.
(3) The TLDS = 0 candidate addition (3100 + waves) is kept: the tuner takes it for both IQ4_NL and NVFP4 expert
tensors (choice 3102); those stages measure at 0.11-0.12 ms/step.

## Why it worked or failed
Bench-loop warm-up bias is real for cross-dispatch reuse patterns (the membw baseline documents cached tensors at
771 GB/s) but mmv3/mmv4 do not exploit cross-dispatch reuse inside one decode step, so flattering them in the tuner
did not make them wrong for the engine - removing them made the tuner's choice space worse, not better. The
remaining tuner weakness is near-tie noise (o projection flipped mmv / mmv6 between runs; mmv6 wins in-engine).

## When to apply
For a warm-bench bias to justify restricting candidates, the candidate must actually profit from cross-dispatch
warmness at runtime. Verify with an in-engine stage timer, not with the tuner's own numbers.

## When not to apply
Do not restrict candidate sets from a bench-loop cache story alone; do not read per-kernel stage times of adjacent
identical-shape dispatches as kernel speed (the first consumer inherits the previous stage's bubble).
