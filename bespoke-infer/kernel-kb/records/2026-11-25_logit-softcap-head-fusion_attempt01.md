---
task: final logit softcap y = cap * tanh(x / cap) over vocab 201,024 rows, logits buffer in Place::Readback (host RAM), Inkling 2 head mat-vec Q5_K [2304 -> 201,024], batch 1
platform: gfx1030
stage: refine
state: memory-bound
action: fused the softcap into the head mat-vec epilogue (push-constant mode acc = 2, alpha = cap in mmv / mmv3 / mmv4 / mmv6 / mmv7) and deleted the separate softcap.comp pass
compiled: yes
correct: yes
tolerance: bit-identical logits for rows < vocab_used (same tanh_s, same input bits, alpha = 1.0 keeps every other epilogue unchanged); G2 KL 0.0030-0.0059, G3 / G4 bit-identical
latency_ms: 0.13 ms/token GPU time removed (softcap row); step 12.4-12.5 -> 12.3 ms paired (0.1-0.2 ms, PCIe round trip included)
speedup_vs_baseline: 1.01-1.02 on the decode step
verifier: cherry-inkling2-vulkan bench-depth (paired A/B CHERRY_NO_FUSED_SOFTCAP=1), AUX_PROF, forward + cmp_logits.py
verdict: adopted
---

## Evidence
The `softcap` row disappeared from the ungrouped profile (was 0.13 ms/token, 256 dispatches reading and writing
800 KB of readback memory each); head stayed at 0.64 ms. Paired bench-depth blocks: fused 12.3 / 21.9, unfused
12.4-12.5 / 22.0-22.3 ms at depth 0 / 250k.

## Why it worked or failed
The logits buffer lives in host-visible memory behind PCIe 3.0 x16: the separate pass cost 1.6 MB of PCIe traffic
per token on top of the compute. In the epilogue each result is capped exactly once on its way to memory, with the
identical float operations, so correctness is bit-level.

## When to apply
Any final per-element transform of a mat-vec output whose output buffer is slow to re-read (host memory, or simply
large): put it in the epilogue behind a push-constant mode.

## When not to apply
Transforms needing neighbours (softmax, clip+renorm) or applying to only part of the rows (the epilogue caps the
whole padded vocab; the padding is unread, so this is free here but would be wasted work if the buffer were on
VRAM and bandwidth-limited).
