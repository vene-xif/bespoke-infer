---
task: Inkling 2 decode head epilogue, vocab 200,058, 64 output rows per microbatch: replace the full-logits PCIe
readback + host top-k/sort with an on-device exact top-32 reduction (engine + serve consume (id, value) pairs)
platform: gfx1030
stage: refine
state: host-bound (readback + per-row host sort)
action: topk.comp, two stages in one pipeline: stage 0 grid (64 wgs, rows) - each workgroup 256 threads keeps an
exact ordered top-32 of its 3,126-value vocab slice (u64-packed (sortable f32, inverted id) lexicographic max,
NaN -> sentinel), writes per-slice partials to VRAM; stage 1 grid (1 wg, rows) merges 64 x 32 to the final ordered
32 with a 256-thread bitonic-style tournament in LDS; logits stay in a VRAM-only buffer (no host stage) unless
CHERRY_NO_TOPK=1 / emu
compiled: yes
correct: yes
tolerance: exact by construction (disjoint partitions, total tie order id-ascending matches the CPU sampler's
ties-by-lower-id); G1 selftest rows (tie-dense + NaN) match the CPU top-32; greedy streams identical with and
without the toggle; G3 multi-check / decode-check (full-logits path) unchanged
latency_ms: 0.06 ms/token for the 2 dispatches; 8 seq k6v6: 40.6 -> 37.7 ms/step at depth 0, 51.3 -> 48.4 at
32768 (+7.7 / +6.0 % throughput); 1 seq step time unchanged (bubbles absorb it); cost +51.5 MiB VRAM logits buffer
(scratch 652 -> 660 MiB, k6v6 pool 1260 -> 1251 pages, 256k budget still met)
speedup_vs_baseline: 1.08 (8 seq) / 1.00 (1 seq)
verifier: cherry-inkling2-vulkan selftest 85/85, bench-depth seqs 8 paired blocks, serve token-id stream equality
(CHERRY_DBG_TOKENS=1) between the candidate and CHERRY_NO_TOPK builds incl. seeded samples, logprobs fallback, G2/G3/G4
verdict: adopted
---

## Evidence
Each decode step read 800 KB per output row over PCIe and the host sorted 200k floats per row after the fence -
serialized behind the GPU wait, so it showed up in step time only when many rows land in one microbatch (1 seq:
neutral; 8 seq: 2.9 ms/step saved). Stage 0 needs ~13 registers per thread; the merge stage is launch-dominated.

## Why it worked or failed
Reading the logits never leaves VRAM and the host touches 32 pairs per row; the removed work sat on the critical
path between fence and next-tick submit. Exactness comes from partitioning the vocab into disjoint slices - each
workgroup's local top-32 is exact, so the 64-way merge sees a superset of the global top-32; ties resolved by
lower id reproduce the CPU sampler bit-for-bit, making greedy and `cands_exact` sampling (temp > 0, top_k <= 32,
only non-positive biases, no penalties) identical to the full-row path.

## When to apply
Wide-vocabulary heads whose logits are only consumed by a bounded top-k sampler; batch > 1 rows per dispatch.

## When not to apply
n_probs > 0 (logprobs need the full row), grammar-constrained decoding, penalties or positive logit biases - the
serve path checks per request and falls back to the full-logits command buffer (extra 51 MiB VRAM is paid either
way). Emu/oracle mode must read true logits.
