---
task: speculative verify pass (1+W rows through the main forward) must reproduce the W=0 decode stream bit-exactly: mmv/F32/BF16 GEMMs at batch n = 1+W vs n = 1
platform: gfx1030 (RX 6900 XT)
stage: draft
state: compute-bound
action: run every verify-pass GEMM (mmv_l layers and the head) in per-row chunks of nb = 1 when the pass is a spec pass (spec == 2), keeping the dispatched kernel shape identical to decode
compiled: yes
correct: yes
tolerance: exact bit equality (token + top-32 candidate bits)
latency_ms: verify cost = (1+W) x decode GEMM cost (no batching win taken)
speedup_vs_baseline: none for the GEMMs (the win comes from acceptance); without nb=1 chunking the streams mismatch and speculative decoding cannot ship
verifier: cherry-inkling2-vulkan spec-check short/long.tokens --widths 0,1,2,3,4,7 -- 0 mismatches, max |dlogit| 0.0e0
verdict: adopted
---

## Evidence

Running the 1+W-row verify batch as one n-row dispatch changed logits bits vs the n=1 decode path (the L-005
"batched" shapes pick different kernels / tile reductions for n > 1, and F32 accumulation order is not
associative). Forcing chunk nb = 1 per row (spec == 2 flag) made 0 mismatches across both token files and all
widths.

## Why it worked or failed

Bit-identical speculative decoding (no acceptance-rate quality drift, reproducible bundles) constrains the
verify pass to exactly the decode kernel shapes; batch efficiency is bought back through acceptance instead.
This is a ledger fact for the toggle design: spec mode pays (1+W) decode-shaped GEMMs per step.

## When to apply

Any speculative/self-verify path that must be bit-exact against a serial baseline.

## When not to apply
Approximate/speculative sampling with resampling correction (quality gate is KL, not bits): batch normally.
