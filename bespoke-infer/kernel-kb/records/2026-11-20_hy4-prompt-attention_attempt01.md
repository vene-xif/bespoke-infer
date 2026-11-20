---
task: Hy4-Flash prompt-path MLA attention (MQA over a shared 576-wide latent, 32 or 64 heads, SWA window 512 or indexer-selected keys), micro-batches of 64 tokens, q8 latent cache
platform: sm86
stage: refine
state: compute-bound
action: Replaced the per-token CUDA-core attention (a warp per head, f32 FMAs) with two tensor-core GEMMs per micro-batch (S = Q K^T, O = P V on Flash Next's hg7) and a masked softmax with sinks between them.
compiled: yes
correct: yes
tolerance: end-to-end KL vs Maya's prompt path within Maya's own floor (0.243 measured; floor 0.25-0.27)
latency_ms: about 200 (attention kernels for a 3,775-token prompt, from 3,430)
speedup_vs_baseline: 17 (attention kernels); 1.45 end to end (385 -> 557 tok/s)
verifier: vene-hy4-cuda bench --prompt-file p4k.txt --raw (prompt tok/s); nsys cuda_gpu_kern_sum; vene-hy4-cuda kld --chunks 1
verdict: adopted
---

## Evidence
nsys before: hy_attn 3.43 s of ~6 s kernels (57.6 %) for 3,775 tokens. After: hy_attn_softmax 0.11 s, hy_kv_f16 0.05 s,
the two GEMMs inside hg7's total (66 TFLOPS on the dense shapes). Prompt 385 -> 557 tok/s; KL 0.243.

## Why it worked or failed
MLA's latent K / V are shared by all heads (MQA), so the (token, head) rows of a micro-batch form one tall GEMM against
the window's latent rows: tensor-core friendly. The per-token kernel re-read the same 576-wide rows per head group on
CUDA cores. Masking (SWA window, indexer picks as a mask) wastes ~11 % of the S columns for SWA.

## When to apply
MLA / MQA prompt attention where keys per token are a contiguous range or a subset of a range up to ~16k positions.

## When not to apply
Indexed layers at long context: S over every position grows with depth (8x the gathered cost at 16k); gather the
selected keys per token instead (next attempt).
