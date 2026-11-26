---
task: Inkling 2 decode loop-control pre-norms + the three attention control gates, D = 2304: each token rmsnorms the
same depth-mixed input three times (once per attention control) and dispatches three identical ctrl mode-0 kernels
platform: gfx1030
stage: refine
state: launch-bound
action: ctrl mode 2 — one dispatch computes all three attention controls (grid.y = 4 when the three slots share one
cur row: cur normed once and broadcast to the three gates; grid.y = 6 with three distinct cur rows, workgroup y
norms cur_y and owns gate y) into three control slots; rmsnorm gains a 3-output batch mode (one dispatch for up to
three norms of one input, shared by the post-ctrl norms and pass-1 input norms); decode-only (gated with the
ctrl_post fusion), toggle CHERRY_NO_BATCH_NORM=1
compiled: yes
correct: yes (attempt 0 as written was NOT: with three distinct cur rows the cur-norm workgroups all wrote gate 0
(gi came from ci, which is 0 for norm halves), leaving gates 1/2 with stale cg rows - caught by the G2 logits
compare (KL 0.0059 -> 0.0136, top-1 96.6 -> 94.4 %), not by any consistency gate; fixed by mapping gi = y for the
ncur = 3 cur halves, after which candidate and legacy paths are bit-identical)
tolerance: G2 long k6v6 KL 0.005934 / top1 96.59 % with mode 2 on == toggle off == L-004, bitwise; G3 multi-check /
decode-check and G4 state-check bit-identical at k8v8 and k6v6; G1 85/85
latency_ms: ungrouped depth 0: ctrl stage 0.31 -> 0.17 ms/token (768 dispatches, was 1152), total dispatches/token
1715 -> 1621; step-level paired A/B (n=3 blocks, k6v6, n=64, pre-fix binary - timing is insensitive to the fix):
toggle-off 10.8 / 12.0 / 12.9 / 16.3 / 20.4 vs on 10.8 / 12.0 / 12.9 / 16.2 / 20.4 ms at depths 0 / 8k / 32k / 131k
/ 250k - step-neutral, the saved kernels overlap with other stages' tails
speedup_vs_baseline: 1.00 step (1.8 on the ctrl stage)
verifier: G2 cmp_logits vs the golden references (this is what caught the mapping bug), selftest 85/85,
multi-check, decode-check, state-check, bench-depth paired blocks, AUX_NO_GROUPS=1 AUX_PROF=1
verdict: adopted
---

## Evidence
Per token, three attention control gates (q / loop-q / kv) rmsnorm identical rows and run identical 64-row mode-0
ctrl work; the fused ctrl_post (L-004) had already shown this family was launch-bound. mode 2 packs them into one
dispatch. Stage timer: ctrl 0.31 -> 0.17 ms/token; the step timer does not move (paired n=3 at five depths) - with
grouped command buffers the removed dispatches sit inside bubbles.
The ncur=3 mapping bug is a precision-trap worth its own line: gates 1/2 of every first-pass attention (prefill
chunk 1, decode pass 1) read the previous visit's cg rows - plausible, deterministic-looking values, so every
timing / self-consistency gate passed and only the logits-vs-reference comparison exposed it (a 2 pt top-1 loss).

## Why it worked or failed
Batching the shared input staging (norm once, broadcast) and fanning outputs in one dispatch is a clean win when
the per-output arithmetic is untouched - the danger is index bookkeeping in the merged write map, which needs a
reference compare, not a consistency check, to catch.

## When to apply
Several kernels per token that (a) normalize or transform the same input rows and (b) differ only by output slot.

## When not to apply
Prefill and emu keep the split stages (ctrl_post gating; the split-K GEMM race L-020 still applies to the
downstream stages). Do not expect a single-sequence step win once grouped replay hides the launches - measure the
stage with AUX_NO_GROUPS=1 and verify the step separately. Any merged-dispatch kernel MUST be validated with a
logits / output compare in the same session that adopts it.
