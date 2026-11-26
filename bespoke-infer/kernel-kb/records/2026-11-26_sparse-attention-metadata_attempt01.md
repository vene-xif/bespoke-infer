---
task: attn_meta GLSL comp - per 32-key KV block metadata (mean / per-dim variance / min / max of K, mean of V, 4x 8-key centroids), f16 records 768B/1024B/512B per (slot*8+g, block), inkling2 8 full KV slots q5_0..q6_0, 128-dim heads
platform: gfx1030
stage: draft
state: memory-bound
action: one workgroup per (page, kv head): 256 threads = 8 blocks x 16 dim-groups x 2 key-halves, streams 16 keys x 8 dims each through the existing kv_row8 page decode, reduces mean/var/minmax/centroids in registers, writes three f16 tables
compiled: yes
correct: yes
tolerance: metadata is heuristic input, not checked numerically; consumers validated end-to-end by an exact-mass oracle (KL vs dense = 0 at 25 % budget)
latency_ms: ~0.1 per decode step at 32k (one dispatch per committed frontier segment, 8 blocks/page/workgroup)
speedup_vs_baseline: enables the sparse decode path (see sparse-attn-apply record)
verifier: sparse-probe (engine) + tools/sparse_eval.py; oracle mode (host masks from exact mass) isolates metadata correctness
verdict: adopted
---

**Evidence.** Written incrementally per (slot, kv head, page); GPUVM-faulted until push constant types matched the engine (u64 page_bytes/slot_off - see dead-end line); after fixes the oracle test (masks from exact mass, masks applied) reproduced dense logits exactly, and method A scores from these tables select blocks whose exact-mass overlap with the oracle top-25 % is high enough for KL ~0.006 at 12k depth (top-1 100 %).

**Why it worked or failed.** Metadata is written once per block when the committed frontier first covers it (sparse_meta_after, mirroring seal_after's rollback safety: blocks below the frontier are never rewritten by committed tokens; truncate/attach clamp meta_end). Cost is O(keys) total, amortized to <= one page segment per decode step. f16 records halve bandwidth; the mean/var/minmax/centroid layouts serve all four score estimators from one pass. The three tables must all be allocated at full size even when a method reads only one: the writer writes all three unconditionally, and aliasing the unread tables onto m1 overran m1 by 135 MB and silently corrupted decode logits (deadends.md line).

**When to apply.** Any block-sparse attention that scores (q . mu)-style estimates: build the metadata with one linear pool pass per block, driven by the same frontier the KV cache commits, so speculative rollback needs no invalidation logic.

**When not to apply.** KVarN-tiled or bf16-tail-backed slots (rejected at init: metadata granularity/tail aliasing); SWA rings (window slots never go sparse).
