---
task: QSA indexer decode chain roofline rework (inkling2 unsloth UD-IQ3_XXS, gfx1030): replace attn3-mask reads + qsa_mask with attn_qsa compact block-ID gather attention (grid (nch,8,rows), KMAX 512 keys/split, nch constant per visit), slice the decode qsa_k block dot 8-ways over grid.z into a partials buffer + finalize, vec-load qsa_q/qsa_score/qsa_sel
platform: gfx1030
stage: refine
state: memory-bound
action: attn_qsa reads exactly sel-blocks-below-kme union the exact [kme,pos] window (kme = (pos+1-1024)&~31 = attn3's spm read set) through sel[] block ids - depth-independent work O(K+1024) per step and zero reads of unselected rows; qsa_k decode split KBs(+grid.z=8)+KBf finalize; qsa_q 16-lane slot groups x 16 B f16x8 loads; qsa_score wavefront per 4 blocks x 16-lane dim groups; qsa_sel vec4 walks + per-wave histogram slices
compiled: yes
correct: yes
tolerance: KL vs dense at 32k (rebuilt rotated corpus): mean 0.66 med 0.147 top-1 0.9375 @K=512 (vs the L-017 binary on the SAME corpus: mean 1.37 med 1.00 top-1 0.75 - L-017's indexer path was scoring NaN, see Why); sel lists bit-replayable from the score dumps modulo threshold-bin atomic order
latency_ms: 32k decode qsa 16.37 vs dense 16.60 (warm-machine drift day: baseline cells moved +14 %); per-kernel (AUX_PROF inflated scale): attn_qsa 0.26 + merge 0.02 replacing attn3-masked 1.10 + attn_merge 0.29, qsa_k 0.88 -> 0.18, qsa_q 0.87 -> 0.09, qsa_score 0.32 -> 0.09, qsa_sel 0.37 -> 0.29, qsa_mask gone
speedup_vs_baseline: chain 3.06 -> 0.93 ms/step (AUX_PROF scale); QSA decode goes faster-than-dense at 32k for the first time on this corpus
verifier: sparse-probe --modes dense,qsa + tools/sparse_eval.py kl; qsa_sel_replay.py (offline replay of the histogram select from score dumps); K=16384 all-block-selection probe isolates the gather attention from the selection (KL 2e-6 vs dense - attn_qsa reproduces dense attention exactly)
verdict: adopted
---

**Evidence.** With all blocks selected (CHERRY_QSA_K=16384) attn_qsa reproduces dense attention to KL 2e-6 / top-1 1.0 - the gather attention itself is exact; the read-set formula (sel below kme + exact window) matches attn3.spm. Score dumps isolated two latent bugs inherited from L-017's qsa_score: `SQR[t >> 6u * 4u]` (GLSL binds `*` tighter than `>>` -> all waves wrote slots 0..3, slots 4..15 read uninitialized) and the RMS pair-loop reading `Q[e + 256]` past the 512-float LDS array (reads neighboring LDS garbage, double-counts the pair). Together they made the per-head weight `wh = w * inversesqrt(garbage)` NaN per workgroup randomly - every non-forced block score became NaN, and the select degenerated to forced sink/local + first ~444 blocks by (wrongly) key-0 bin fill. L-017 still passed its 32k/131k top-1 gates because the 1024-key exact window plus sink/local carry short-range quality. Fixed in-place in the rewrite.

**Why it worked or failed** Gather attention over a compact block-id list beats the mask-scan structurally: the work per step is O(K + window) with perfect 256 B coalescing per block row, while attn3-spm pays full-context index walks whether or not keys are read (and the host-pool variant would pay PCIe for every skipped row). Latency-bound small GEMVs (decode qsa_k: <= 3 blocks, ~8 workgroups) need the *reduction axis* split across workgroups too (grid.z E-slices + finalize) - splitting only the output axis was already saturated at 34 GB/s.

**When to apply** any top-K sparse attention with a block granularity >= the load width: gather by block id directly instead of materializing a bitmap over the context; keep the always-read recent window separate and dedup by a boundary key (keys < kme via ids, >= kme via the window). For LDS reductions, parenthesize shift-vs-multiply index arithmetic and bounds-check pair loops; RADV never faults on LDS OOB.

**When not to apply** below ~16k depth the chain still costs more than the saved reads (same as attempt02); do not use the K=16384 debug configuration in production (it reads every block, no select).
