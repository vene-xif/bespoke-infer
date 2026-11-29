---
task: QSA trained-indexer decode chain (KB block-key, KT tail, Q qsa_q, score, sel, mask + attn3 masked reads) for inkling2 unsloth UD-IQ3_XXS on gfx1030: 8 indexers (layers 5,11..47), wq f16[512x2304] + wk f16[128x2304] each, block 256 keys, budget K 256/512/1024 blocks, local 64, sink 4
platform: gfx1030
stage: refine
state: memory-bound
action: fixed the +13-15 ms/step chain overhead - qsa_q rewritten from a single-workgroup GEMV to a grid-(8,1,1) parallel GEMV (thread = slot x e-quarter, quad folded by two subgroupShuffleXor, RAW qi stored, per-(row,head) RMS scale folded into qsa_score w_head via relu(c x) = c relu(x)); qsa_k KB switched to in-dim-major dword-pair loads off a transposed wk (QSAT v2 file via engine/tools/qsa_transpose.py, wk only - wq stays row-major)
compiled: yes
correct: yes
tolerance: raw qi dump bit-exact vs numpy (L7 0.00000); kc blocks match to f16 quant 0.0019; KL/top-1 unchanged after rewrite (131k top-1 1.000)
latency_ms: chain ~1.9 ms/step total (qsa_q 13.36 -> ~0.2, KB 0.56, score 0.29, sel 0.14, mask 0.01, KT <= 0.1); qsa decode 16.85/16.93/17.01 vs dense 18.34/18.37/18.40 at 131k (K 256/512/1024)
speedup_vs_baseline: 1.09x vs dense decode at 131k (0.92x at 32k - chain exceeds the read saving there)
verifier: sparse-probe (steps 12/16 warm 4) + tools/sparse_eval.py kl; decode-only AUX_PROF after clearing the prefill profile
verdict: adopted
---

**Evidence.** Decode-only AUX_PROF attributed 13.36 ms/step to qsa_q alone (48 dispatches, one workgroup per indexer streaming 2.36 MB f16 at wave-latency speed); KB lane-strided wq-row f16 reads cost 128 sectors per wavefront. After the rewrite the whole chain is ~1.9 ms/step and QSA decode is strictly faster than dense from ~64k depth (131k: 16.93 vs 18.37).

**Why it worked or failed** A GEMV this small (512 x 2304) is latency-bound if one workgroup owns it: parallelize over the row (output) dimension and fold the tiny reduction into the consumer kernel. Transposing wk made the KB dot in-dim-major (lane = output dim, adjacent waves = adjacent 128 B); the RMS of q is a per-(row, head) constant c > 0 and relu/cos gates are positively homogeneous, so the scale can move from the producer (qsa_q, which would need a cross-WG reduction) to the consumer that already has q in shared memory.

**When to apply** any small-GEMV indexer head feeding a scoring kernel: store raw projections, fold diagonal scalings into the consumer weights. Transpose weights for the kernel whose lane mapping matches the reduced dim; leave the streaming kernel's copy row-major (transposing wq too cost 44 ms/step by striding its row reads).

**When not to apply** do not chase sub-ms chain wins below ~64k depth: at 32k attention reads (~2.5 ms) are smaller than the chain and dense wins. Budget K has near-zero decode cost delta (K 256->1024: +0.16 ms) but monotonically better KL - the budget is free depth, not free speed.
