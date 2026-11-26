---
task: attn_score / attn_topk / attn_bg / attn3-masked reads - per-32-key-block block-sparse decode attention for inkling2 on gfx1030 (8 full KV slots, 8 kv heads x 3 q heads, 128 dims, f16 metadata, per-step top-K at frac of mid units, 8-key mask granularity)
platform: gfx1030
stage: draft
state: memory-bound
action: score four estimators (Gaussian mean+var, mean-only, 8-key centroids, Quest bbox) into (l_hat[3], lse3) rows; deterministic 10/10/12-bit histogram top-K with ties-inclusive and forced sink; attn3 reads only mask-selected 8-key sub-blocks below kme, whole-zero chunks skip, optional mean-V bg partial
compiled: yes
correct: yes
tolerance: selection path validated by oracle mode (host masks from exact mass): KL vs dense = 0.0, top-1 1.0 at 25 % budget
latency_ms: sparse decode 17.2/21.6/27.1 ms at 32k/131k/250k vs dense 15.0/18.4/22.4 (method C, frac .5, donor 0, 16-step medians)
speedup_vs_baseline: 0.83x / 0.85x / 0.83x - SLOWER than dense at every depth
verifier: sparse-probe + tools/sparse_eval.py (KL/top-1); bench-depth (synthetic, mask density fixed by frac)
verdict: rejected
---

**Evidence.** The apply path is mechanically correct: oracle masks (host, from exact per-block mass) give KL 0.0 vs dense at 25 % keep - masking, the exact tail (keys >= kme), the forced sink page and the merge integration all behave. The failure is economic, and two-sided: (1) Concentration is too weak to buy a big skip: exact-mass coverage at 12k depth needs 44.7 % of blocks for 90 % of mid mass (top-25 % block share mean 0.764, not the 0.9-in-0.1 of long-range retrieval streams), so a KL-safe budget cannot skip more than about half of the mid reads. (2) The selection machinery costs about what it saves: even vectorized (16B f16x8 loads; a scalar-f16 first cut cost +14 ms/step at 131k) the score pass reads 512 B of metadata per (slot, kv head, 32-key block) per step - bandwidth in the same ballpark as the 8-slot K/V it would skip - and the serialized score -> topk -> bg dispatches add ~2-3 ms at any depth. A 100 %-keep degenerate run (method C at 12k: bbox scores tied in the histogram's boundary bin, ties-inclusive selected everything) quantifies the floor: pure overhead, zero savings.

**Why it worked or failed.** On this GPU effective KV bandwidth (~16-18 GB/s) makes attention read volume the decode cost; training-free block selection must read a fraction of that volume to score. With per-slot metadata (no cross-step reuse), score bytes/step ~= metadata_bytes x units x 64 sg approaches the skipped K/V bytes before any KL margin. The oracle result proves no estimator of this class can pass both gates: even PERFECT selection only halves attention at ~0.002 KL cost, and the selector itself consumes the win.

**When to apply.** Only with cross-step score reuse (a score cache keyed to block staleness like IndexCache's calibration, where scoring amortizes over many steps) or when attention is not the depth cost. Deterministic histogram top-K (10/10/12 bit, ties inclusive) is reusable anywhere a GPU-side selection must be replay-identical.

**When not to apply.** Single-socket consumer GPUs with bandwidth-bound attention and per-step scoring; any method whose metadata read is O(keys x heads) per step against a skip rate below ~75 %.
