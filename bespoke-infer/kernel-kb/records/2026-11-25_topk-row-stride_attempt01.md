---
task: topk.comp two-stage exact top-32 (L-005) — stage 1 row addressing: logits_dev row stride 201024 (padded) vs vocab_used 200058; draft chain writes row s at (s-1)*201024 and reads need rows past row 0
platform: gfx1030 (RX 6900 XT)
stage: draft
state: memory-bound (was: silently wrong at rows >= 1)
action: added an explicit `stride` push field (row stride) separate from the slice width `vocab`; stage 1 addresses logits + row*stride
compiled: yes
correct: yes
tolerance: exact (ids + bits)
latency_ms: unchanged
speedup_vs_baseline: n/a (correctness)
verifier: selftest topk rows (tie-dense + NaN row) — row 1 fails deterministically (gpu returns id 1500+k, val 5.0 from misaligned row) whenever any push site omits the stride field
verdict: adopted
---

## Evidence

With the stride field added, every push site must pass it: the selftest push initially kept the pre-L-006 shape
(no trailing `.u(stride)`) and `selftest --filter topk` failed only on **row 1** (row 0 reads offset 0 and is
unaffected; row 1 read at stride 0/garbage -> the tie cluster ids shifted, GPU returned ids 1500+k at 5.0). A
one-field push drift is otherwise invisible in the engine (its main path passes stride correctly) — the synthetic
two-row selftest is what pins it.

## Why it worked or failed

vocab (slice width) and stride (row pitch) are different numbers; conflating them only shows up at rows >= 1.
Any push-struct growth must grep all call sites, and a multi-row selftest case (row >= 1) is the only cheap
detector.

## When to apply

Any kernel whose row pitch != row width (padded vocab, padded hidden), and every push-constant layout change.

## When not to apply

Single-row kernels.
