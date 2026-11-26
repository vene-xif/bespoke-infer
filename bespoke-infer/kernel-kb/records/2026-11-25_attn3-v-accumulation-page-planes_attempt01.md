---
task: Inkling 2 long-context decode attention attn3, 256 threads per (chunk of <= 512 keys, kv head, row), k6v6 KV
(96 B data + 8 B scales per 128-dim row), V accumulation phase at 250k depth
platform: gfx1030
stage: refine
state: memory-bound
action: dropped the phase-1 per-key V-address staging in LDS (shared uint64 VA[512] + uint VC[512], 6 KiB) -
phase 3 recomputes the plane (page-aligned cached chunks: one uint64 plane per 256 keys in shared VPL, idx = key &
255) - and remapped phase 3 from (128 dims x 2 key-parities, 8-byte-per-key redundant loads) to (16 groups x 8
dims per thread, 16 keys in flight per workgroup, one dword + one u16 per thread per key, cross-group reduction
via shuffleXor(16[,32]) + LDS)
compiled: yes
correct: yes
tolerance: G2 KL 0.0047-0.0059 vs golden (V accumulation order across keys changes with the thread remap),
G3 / G4 bit-identical with itself
latency_ms: attn3 9.45 -> 9.04 ms/step at 250k depth (grouped); at depth 0 the new kernel is slower (0.47-0.48 vs
0.39 ms/step ungrouped, tiny chunks: one key per thread per iteration, no prefetch, reduction phase fixed cost) but
the paired depth-0 step is unchanged (12.2-12.3 vs 12.3 ms)
speedup_vs_baseline: 1.045 at depth; ~0.82 on a short-context step (below noise)
verifier: cherry-inkling2-vulkan bench-depth paired blocks (CHERRY_ATTN_V1=1), AUX_PROF=1 250k, forward + cmp_logits.py
verdict: adopted
---

## Evidence
The attn3 stage at 250k is within ~2x of the KV DRAM floor (~330 B/token/layer x 250k x attn-layers / 9 ms), so
only the small per-element overheads were left: it gave 4.3 % kernel / ~0.4 ms step. LDS per workgroup dropped
from ~15.5 to ~13.5 KiB (KMAX 512).

## Why it worked or failed
The old phase 3 had 8 lanes loading the same V dword (d >> 3) and processed 16 keys per workgroup; the remap
processes 16 keys with one distinct dword per lane and 24 register accumulators. It did not become much faster
because the stage is bandwidth-bound and the redundant loads already coalesced - the win is occupancy (6 KiB
less LDS per workgroup) plus one cache_loc page-table walk per key instead of a staged LDS round trip; the
page-alignment shortcut removes it almost entirely for cached chunks.

## When to apply
Attention / streaming kernels where per-element address metadata can be recomputed from a small page table
instead of staged per element in LDS.

## When not to apply
Where address computation is truly irregular (no page alignment) - keep the per-key table; and do not expect
bandwidth-bound stages to give more than a few percent from load-count reductions.
