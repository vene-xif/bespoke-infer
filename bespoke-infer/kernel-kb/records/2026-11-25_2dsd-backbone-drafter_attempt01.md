---
task: 2DSD drafter (5-layer qwen3 backbone, fc+hidden_norm 5-tap fusion, vanilla Markov bias head) as an alternative speculative drafter for the Inkling-2-Mini engine (L-006 6B); safetensors->Q8_0 GGUF conversion + in-engine variant
platform: gfx1030 (RX 6900 XT)
stage: draft
state: sync-bound
action: implemented and measured head-to-head vs the stock DSpark chain drafter on short and long context, all widths
compiled: yes
correct: yes
tolerance: spec-check bit-identical streams, 0 mismatches (verify path is drafter-independent)
latency_ms: 2DSD W=1 short 12.9 / long 16.6; stock W=1 short 11.1 / long 12.6 (baseline 13.2 / 13.9)
speedup_vs_baseline: 2DSD wins nothing: acceptance short 80.6 % vs stock 93.9 (W=1), long 46.6 % vs 77.8; W=7 long 15.0 % vs 38.1
verifier: spec-check short.tokens/long.tokens --widths 0..7 both drafters
verdict: adopted (loader variant kept, selectable via --draft), rejected as default
---

## Evidence

The 2DSD drafter (minseo25/2dsd-inkling-2-mini-varloop-dspark-drafter) was trained on the *variable-loop*
research cousin of the target (TML-d24-varloop, loop-context inputs: loop-R features of committed tokens +
loop-d features of in-flight tokens; taps flatten to the unrolled visit indices [2,31,36,41,46] of the 48-slot
schedule). A 1D port is input-consistent when drafting after a full-commission pass (empty-span case = standard
DFlash), and it runs: bit-exact streams via the unchanged verify path, 5 full-attention layers with per-layer
q8_0 context KV, markov_w2 bias added per slot after one shared head pass (the head is ONE 5-layer block forward
+ per-slot (head + 54 MB w2 GEMV), structurally cheaper per token than the stock autoregressive chain).

Measured (RX 6900 XT, k6v6, greedy, spec-check):

| ctx | W | stock ms/step (accept) | 2DSD ms/step (accept) |
|---|---|---|---|
| short(100) | 1 | 11.1 (93.9 %) | 12.9 (80.6 %) |
| short(100) | 3 | 10.3 (78.9 %) | 12.0 (71.4 %) |
| short(100) | 7 | 12.0 (60.4 %) | 15.8 (42.9 %) |
| long(3300) | 1 | 12.6 (77.8 %) | 16.6 (46.6 %) |
| long(3300) | 3 | 12.3 (65.9 %) | 20.7 (29.0 %) |
| long(3300) | 7 | 17.3 (38.1 %) | 32.4 (15.0 %) |

Both axes lose: acceptance is lower (feature-space mismatch to the unsloth single-schedule target) AND the draft
cost is higher (5 layers x linear KV planes; on the 16 GiB card the drafter's context window shrinks to ~5.5k
positions vs the stock 131k). 2DSD falls below the no-spec baseline at long context.

## Why it worked or failed

Faithful drafter transfer needs the exact target execution schedule, not just the architecture: the 2DSD
backbone consumes hidden states of a particular loop traversal (its loop-R/loop-r feature convention flattened
to 48-visit taps); our engine's fixed 3-pass Inkling-2-Mini schedule lands close enough to draft 47-81 % but
not enough to pay. The vanilla bias head is a genuinely better per-token draft structure than the chain
(one block pass + a 0.2 ms GEMV per slot vs a full chain step per slot) - the loss is entirely backbone
acceptance + context-KV footprint.

## When to apply

If the target ever runs the true varloop schedule (per-loop KV, dynamic depth), this drafter becomes a prime
candidate again, and the bias-head draft loop is the template.

## When not to apply

Single-schedule engines on 16 GiB cards: five linear context-KV planes cost 5x the KV of the stock chain's
one, and acceptance does not compensate.
