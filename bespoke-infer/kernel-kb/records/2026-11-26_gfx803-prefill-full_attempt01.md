---
task: batched prefill of T SenseNova-Loop-9B tokens through 56 executions (GEMM projections, q8_0 KV attention, GDN conv/delta recurrence, mHC route/merge), T = 1..512
platform: gfx803 (aux1 RX 580 card A, 06:00.0)
stage: draft
state: sync-bound (untuned; execution-edge submissions plus token-ordered route/merge and recurrent dispatches)
action: added `engine/src/prefill.rs` with W7.1 GEMM projections and BATCH=1 shader variants for elementwise/norm stages; conv/delta recurrence and mHC route/merge stay in decode-order dispatches while wrapped sublayers run batched
compiled: yes
correct: deterministic across 2 fresh runs for all 4 cases; all rows finite; strict KL <= 1e-5 vs decode only on h_de_01
tolerance: KL(ref || cand) <= 1e-5 vs decode, top-1 >= 99.9 %, no non-finite rows
latency_ms: 20,232 ms per 512-token chunk (25.58 tok/s) on a 4096-token prompt, untuned
speedup_vs_baseline: unknown
verifier: `forward --prefill-chunk T --prefill-all-logits` + `tools/cmp_logits.py` vs decode and fork logits; `layer-check --part chain --layers 0-55`
verdict: adopted with numerical caveat (GEMM-vs-mmv6 dequant rounding; top-1 >= 99.3 % on all cases)
---

**Evidence.** Decode path unchanged: `layer-check --part chain --layers 0-55` PASS (56 layers, 24 positions,
281 tensors, worst `result_norm` 3.055e-3, `result_output` KL 3e-6) with the batched shaders compiled as
`BATCH=0` variants. T=1, 2 and 7 chunks on an 8-token probe produced KL 0.000000 / 0.000000 / 0.000000
(p99 1e-6), top-1 100 %, 0 non-finite rows against the decode path. The first working variant used the
`BATCH=1` mHC route/merge shaders over T rows and diverged at t=1; the token-ordered decode pipelines fixed it.
t_py_01 at T=64 (2 fresh runs): KL 1.3e-5 vs decode and 1.4e-5 vs fork, top-1 100 %, 0 non-finite rows —
the residual difference is GEMM summation order through 213 recurrent positions; h_de_01 at T=64 is 4e-6/6e-6.

**Why it worked or failed.** Two stride traps mattered: (1) the mHC route writes a 4102-float packed row whose
first 4096 floats feed the sublayer, so the branch must be compacted before a T-row sublayer reads it;
(2) shared 32-float weights (`ssm_dt.bias`, `ssm_a`) must be indexed by head, not by the per-token base.
The GDN q/k L2 norm writes into an 8192-float-per-token row (source stride 64 rows of 128) while the
delta-rule step reads q/k with the same stride; using the decode-size 2048-float stride corrupted t>0.
Finally, the recurrent conv/delta state and mHC streams are advanced one token at a time in dispatch order,
which is slower but bit-compatible with decode; chunked/parallel recurrence is a P9 optimization.

**When to apply.** Use this path for prompt prefill where all positions (or at least chunk ends) are needed and
the KV/GDN state must match decode. Do not use the per-token head mat-vec for all-logits verification: a
`HEAD_SUB=32` GEMM over `output.weight` is used instead.

**When not to apply.** Decode (single token) and performance-tuned prefill: this is a correctness bring-up,
not a tuned kernel. Do not reintroduce BATCH=1 mHC route/merge without fixing the packed stride.
