---
task: KVarN 2..6-bit KV cache tiles (128-token x 128-channel, Sinkhorn dual-axis RMS balancing, per-column(K) /
per-row(V) affine codes) for Inkling 2 Mini on the RX 6900 XT: is a token-tile balanced quantizer competitive
with per-32-block formats at the same bit width?
platform: gfx1030
stage: measured
state: correct (byte-exact seal/loader round-trip, engine KL tables below) but rejected on quality
action: implemented the full path (kvarn_seal kernel + tail ring + loaders in all three attention kernels) and
measured it against the golden logits
compiled: yes
correct: yes (selftest kv_check byte-exact decode; engine numbers reproduced by a standalone numpy model of the
same algorithm)
tolerance: n/a - rejected before tuning
latency_ms: seal 16 Sinkhorn iterations/tile ~launch-bound at decode (not the bottleneck); attention read path
within noise of the block loaders
speedup_vs_baseline: n/a
verifier: cherry-inkling2-vulkan forward + cmp_logits.py vs golden, short + long token refs
verdict: rejected
---

## Evidence (RX 6900 XT, Inkling 2 Mini, q8_0 SWA rings, KVarN in the 8 full slots)

| config | short KL / top1 | long (3462) KL / top1 |
|---|---|---|
| k6v6 (q6_0, rotate) | 0.0052 / 97.8 % | 0.0059 / 96.6 % |
| k4v4 (q4_0) | 0.0142 / 97.2 % | 0.0166 / 94.1 % |
| kvarn6 t256/t128/t1040 | 0.0381 / 96.1 % | 0.4729 / 71.0 % |
| kvarn5 | 0.0442 / 95.0 % | 0.4717 / 70.8 % |

The error floor is ~0.46 KL from 6 bits down to 2 bits (measured), and a numpy reimplementation of the exact
shader algorithm (16 RMS-Sinkhorn iterations, RTZ f16 rounds, per-column min/max affine, round-half-away)
reproduces the signature on outlier-heavy synthetic rows (rel-err 0.46 at 6 and at 4 bits). The engine is
faithful; the format is the problem.

## Why it dies

Per-column affine codes price the column by its MIN/MAX over 128 tokens. RMS-Sinkhorn balances second moments -
it cannot fix range: after balancing, the range/RMS ratio of an outlier-dominated channel is unchanged, so the
typical value still lands in the bottom one or two of the 2^N steps and the bit width stops mattering. Real K/V
channels are outlier-dominated (the same reason rotation pays for q4/q6), and tiles have 4x the sample count of
a q6_0 block, so the extremes are worse, not better. The model-error signature (bit-width-independent) is the
fingerprint: quantization noise that is not noise but clipping of the whole bulk into one step.

## What would need to be true (for a future attempt)

- price columns with a robust range (percentile / sigma-clipped minmax) plus an explicit outlier channel list, or
- quantize in the rotated domain (rotate then tile-balance; rotation shrinks range/RMS), or
- per-token-per-half affine (GPTQ-style group scales) instead of one affine per column.
Until then: block formats with rotation (q6_0 default, q8_0 for K) own this model.

## When to apply

Any tile/panel-wise cache quantizer design: balance SECOND moments does not help a min/max-priced quantizer.
Price the quantizer by range-over-typical, not by bit width, before writing kernels.

## When not to apply

Weights quantization (channel ranges are static and can be calibrated offline) or formats with per-group scales
already (q4_0-style).

## Postscript (speculation)

KVarN also refuses to coexist with speculative decoding on this engine: the verify pass stages every candidate
row (committed or not) into the bf16 tail ring, and the first reject leaves ghost rows in the slots of live
positions (spec-check diverges exactly at the first reject; width 0 passes). The block formats are immune by
construction (no write path exists for uncommitted full-slot rows). The engine's spec_attach now rejects KVarN
cards; the shadow-slot fix was judged not worth paying for a format rejected on quality.

## Postscript (L-008, 2026-11-26): rotation and gauge renorm re-test - rejection stands

The deadend noted rotation was untested at the time. Re-checked with both candidate fixes on the
engine (long.tokens, chunk 64, KL vs same-engine bf16-KV reference):
- `CHERRY_KV_ROT=7` (Hadamard tile rotation, already in the loaders) and/or the new
  `CHERRY_KV_GAUGE=1` (Sinkhorn gauge renorm before the f16 axis casts, `kvarn_seal.comp`,
  shipped off-by-default): kvarn6 t256 KL = 0.1039 (r0/g0), 0.1050 (r0/g1), 0.1055 (r7/g0),
  **0.1046 (r7/g1)**; ppl 8.56-8.57 vs 7.79 (bf16-KV). Neither fix moves the plateau.
- The seal plumbing is not a bug and was re-explained: `seal_after` seals every tile fully covered
  by committed positions regardless of `tail_cap`, so 181-token short always seals tile 0 and
  t128/t256/t1040 give identical logits.
Mechanism confirmed unchanged: min/max affine pricing over 128-token columns clips
outlier-channel bulk into one step; rotation does not shrink tile range/RMS enough. Do not reopen
for these two fixes again.
