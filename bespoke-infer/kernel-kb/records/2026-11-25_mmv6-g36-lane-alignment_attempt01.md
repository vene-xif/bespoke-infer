---
task: Inkling 2 decode expert mat-vecs ffn_down_exps, [1152 -> 2304] per expert, IQ4_NL (rb 648) and NVFP4 (rb 648),
128 experts top-8; batch-1 mmv6; G = K/32 = 36 groups per row; also dense K % 256 != 0 multiples of 128
platform: gfx1030
stage: refine
state: memory-bound
action: mmv6 rows-per-wave 16 / lanes-per-row 4 when G % 8 != 0 && G % 4 == 0 (RPW now a host-side specialization
constant so grid and shader can never disagree, ledger toggle CHERRY_NO_MMV6_G36=1); only for the per-group-decode
formats (F32/BF16/Q8_0/IQ4_NL/NVFP4 - the byte-oriented K-quant/IQ2/IQ3 decode splits one superblock over 8 lanes)
compiled: yes
correct: yes
tolerance: selftest (83/83) mmv6 expert cases on the real NVFP4 / IQ4_NL ffn_down tensors, max rel err < 2.1e-8 vs CPU dot; G2 short/long k8v8/k6v6 inside the gate; G3 multi-check / decode-check and G4 state-check bit-identical
latency_ms: moe_down stage 0.17 -> 0.11 ms/step (AUX_NO_GROUPS=1 AUX_PROF=1, depth 0); step-level paired A/B (n=3 x 64 steps, k6v6): neutral at the 0.1 ms step resolution (12.00 vs 12.00 at 8k)
speedup_vs_baseline: stage 1.55, step ~1.00
verifier: cherry-inkling2-vulkan selftest; bench-depth --depths 0,8192,32768,131072,250000 --steps 64 paired blocks; AUX_NO_GROUPS=1 AUX_PROF=1
verdict: adopted
---

## Evidence
G = 36 with LPR = 8 lanes per row: lanes 0..3 do 5 group iterations (g = ib, ib+8, ... 32), lanes 4..7 do 4 and sit
idle on the 5th - 1/9 of the lane work wasted plus divergent loop exit. With LPR = 4 (RPW = 16 rows/wave) every lane
does exactly 9 iterations and half the waves decode the tensor. Selftest passes with the new layout on the real
expert tensors; the stage timer shows moe_down 0.17 -> 0.11 ms/step. The plan's expectation (1.59 ms/step before
the change) did not reproduce today: with the toggle off the stage is 0.17 at RPW 8, so 1.4 of the planned 1.5 ms
belonged to something else in the pre-change build, see the cold-cache-filter record.

## Why it worked or failed
The 32-weights-per-lane group decode is superblock-aligned, so LPR != 8 needs no decode change for these formats;
only the wave partition changes. Exact-iteration loops also drop the divergent-exit cost. The win is small because
at batch 1 the stage is latency- and DRAM-bound, not lane-throughput-bound.

## When to apply
mmv6-style lane-per-group decode whenever G % 8 != 0 && G % 4 == 0 (K = 1152 here; any K = 128 * odd / 32), for
formats whose per-lane decode is self-contained per group.

## When not to apply
Never for byte-oriented formats (Q4_K / Q5_K / Q6_K / IQ2_* / IQ3_XXS): their lanes co-decode one superblock and
require LPR = 8. Do not expect big step-level wins from lane alignment alone on a DRAM-bound batch-1 decode.
