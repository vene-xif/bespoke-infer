---
task: Inkling 2 decode attention attn3 phase 3 (V accumulation), 256 threads, chunks of <= 512 keys; short chunks
(nk <= 64: first chunk of the context, SWA tails); 8 full-attention + 40 sliding-window slots per token
platform: gfx1030
stage: refine
state: sync-bound
action: phase 3 branch nk <= 64: attn3_v0's shape - one output dim per thread, 2 parity halves streaming the V rows
(key V addressing staged once per key into small LDS tables VA64 / VC64, 8 keys issued per step), final merge one
vec4 per dim; nk > 64 keeps the L-003 16-group 8-dims-per-thread coalesced loop and its shuffle + acc2 reduction
compiled: yes
correct: yes
tolerance: G3 multi-check / decode-check and G4 state-check bit-identical (the branch is deterministic, compared
within the new binary); G2 (prefill) unchanged; attn3 covered by decode-vs-decode and the 250k run
latency_ms: attn3 stage depth 0: 0.47 (16-group) -> 0.41 ms/step (2-group short path; attn3_v0 was 0.37, its LDS
address tables cost the rest); 250k: 9.06 (unchanged vs L-003 9.04); step A/B n=3 depth 0: on 10.80 vs
CHERRY_ATTN_V1=1 (full v0 kernels) 10.80
speedup_vs_baseline: 1.13 on the stage at depth 0, ~1.0 step
verifier: bench-depth paired blocks 0/8k/32k/131k/250k; AUX_NO_GROUPS=1 AUX_PROF=1 stage times
verdict: adopted
---

## Evidence
The 16-group scheme amortizes its two-step final reduction (3 shuffles + acc2 [8][16][24] LDS merge + 48-thread
fan-out) over long streams; with nk <= 64 a group holds 4 keys on average and the reduction dominates the loads.
The 2-group form reduces in one vec4 write per dim. At depth 0 attn3 0.47 -> 0.41 ms/step; at 250k the big-chunk
path is untouched (9.06 vs 9.04 ms/step, run-to-run band).

## Why it worked or failed
Per-thread work for nk/2 keys with dword + u16 loads is latency-covered by the 8-keys-per-step issue pattern copied
from attn3_v0; the per-key address staging (16 + 8 threads, one barrier) reproduces v0 without paying its full-size
KMAX LDS tables (2 KiB + 0.75 KiB here vs 6 KiB).

## When to apply
Split-K / split-reduce attention or streaming reductions when the per-chunk trip count drops to the same order as
the thread count.

## When not to apply
Long chunks: the 16-group coalesced 8-dim load path wins from ~64+ keys on (keep both, branch on the chunk length).
The short path's 1-dim-per-thread loads are not coalesced - never use it as the only path.
