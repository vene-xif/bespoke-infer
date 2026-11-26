---
task: grouped-MOE decode (mmv7_moe + moe_route_dec) vs speculative-verify bit fidelity, inkling2 expert GEMMs (IQ3_XXS/Q5_K, K 2304/1152, 128 experts x top-k), gfx1030
platform: gfx1030 (RX 6900 XT, cherry)
stage: refine
state: memory-bound
action: exempt speculative verify batches (spec=2) from the grouped-MOE dispatch; verify rows run the ungrouped per-row expert kernel, like the dense mmv_l nb=1 chunking already does for spec passes
compiled: yes
correct: yes — spec-check widths 0,3 on deep.tokens (prompt 300, steps 64): 2/64 committed positions mismatched before (max |dlogit| 2.49 at the deciding rows), 0 mismatches / bit-identical after
tolerance: bitwise (G3: committed spec stream == plain greedy stream, every position)
latency_ms: verify W=3 greedy stream 16.2 -> 14.1 ms/step on cherry (ungrouped wins at these row counts; the grouped grid is hardcoded waves=4, untuned)
speedup_vs_baseline: positive (the exemption is the faster arm at 2..4 verify rows)
verifier: spec-check --widths 0,3 (deep + long tokens); serve live ladder n=1..4
verdict: adopted (mmv7 / MOE7 stay default ON for genuine multi-request decode batches; spec=2 runs ungrouped)
---

## Evidence

- L-012 gate run: `spec-check ref/deep.tokens --prompt 300 --steps 64 --widths 0,3` (mmv7+MOE7 default ON,
  tune dir pinned): W=3 stream mismatched the W=0 greedy stream at gen positions 62/63 (near-tie argmax flips:
  top-1 dlogit 0.13 flips a 0.05 margin). Same on long.tokens. `CHERRY_MOE7=0` -> bit-identical;
  `CHERRY_MMV7=0` alone -> still mismatched. Bisects cleanly to the grouped-MOE dispatch.
- Mechanism: the grouped kernel runs the expert GEMMs with the mmv7 (multi-lane) reduction; one-row decode runs
  them with the tuned nb=1 (mmv6-3002) reduction. Different summation order -> ~1e-1 logit noise on verify rows
  -> greedy acceptance compares against logits that a solo step would not have produced. The dense path already
  avoided exactly this (mmv_l forces chunk=1/nb=1 for spec passes, comment L-006); the MOE grouped dispatch
  (added in L-011) missed the same guard.
- Why L-011 missed it: its gates compared batch shapes only against the *same* batch shape (decode-check reps,
  mixed-check) or against prefill-size microbatches (multi-check, >= gemm_min rows -> gemm family). The only
  cross-shape test (spec-check) passed on the texts it ran with; near-tie density decides whether a reduction
  difference becomes a token flip, so it is text- and margin-dependent luck.

## When to apply

Any batched decode kernel that changes the summation order of a GEMM family: keep it off the speculative verify
and committed spec passes (bit-fidelity invariant, LOG L-006), keep it on genuine multi-request decode batches
(throughput). On cherry: verify rows (2..4) are faster ungrouped anyway at CANDIDATES_VERSION 19 choices.

## When not to apply

Genuine multi-sequence serve batches (n=2..8 rows): grouped MOE stays on. If the grouped kernel is ever made
bit-identical to the per-row kernel for all row counts (same reduction), the exemption can go.
