---
task: Inkling 2 decode attention partial merge, 128 threads per (row, query head), chunks <= 512 partials of 392
floats each (max / sum / 128 accumulator dims), k6v6 KV, up to 489 chunks at 250k depth
platform: gfx1030
stage: refine
state: latency-bound
action: parallel chunk reduction - each thread loads ceil(chunks/128) maxes into shared, wg_max once, exp in shared
ce[], wg_sum once, accumulator rows streamed once per head with shared weights (was: every thread walked all
chunks serially twice with dependent coherent loads)
compiled: yes
correct: yes
tolerance: G2 KL 0.0047-0.0059 vs golden (different summation order than the old kernel, still inside the gate),
G3 / G4 bit-identical
latency_ms: attn_merge 2.23 -> 1.25 ms/step at 250k (grouped profile); 0.13 at depth 0 (unchanged)
speedup_vs_baseline: 1.78 on the merge kernel
verifier: cherry-inkling2-vulkan bench-depth (paired CHERRY_ATTN_V1=1 blocks, 64 steps), AUX_PROF=1 at 250k,
forward + cmp_logits.py, multi-check / state-check
verdict: adopted
---

## Evidence
Grouped profile at 250k depth: attn_merge 2.23 -> 1.25 ms/step; full step 23.2-23.6 -> 21.9 ms (the attn3 change
in the same toggle is worth 0.4 of that). Floor argument: the partials read (489 x 512 B x 24 per row) are ~2.3 MB,
so 1.25 ms is already at the memory floor of the data; the old serial walk was latency chains: 489 dependent
uncached scalar loads per thread.

## Why it worked or failed
The old kernel parallelized over output dims only, so the scalar max / sum of each head was recomputed by all 128
threads with an O(chunks) serial dependent-load chain each. Splitting chunk ownership over the workgroup and
reducing once removes both the redundancy and the long dependency chains; the A row stays coalesced across the
128 lanes. Kept GF32 (coherent) loads: the kernel's own comment records a stale-scalar-cache bug this engine
actually hit (pipelined decode), and coherent vector glc loads cost nothing here since the loads are bandwidth-
shaped, not latency-shaped, after the parallelization.

## When to apply
Reductions over a per-workgroup array of small chunk records (merge / combine kernels) where thread count is much
smaller than the chunk count.

## When not to apply
Tiny chunk counts (the shared staging adds barriers); or partial arrays large enough that shared ce[] must go
(kept a serial fallback above 1024 chunks, unreachable with the engine's >= 512-keys chunking).
