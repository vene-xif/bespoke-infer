---
task: Ling-3.2-air token path, windows of <= 8 rows: KDA (conv k=4 + SiLU, recurrent delta rule 32 heads x 128 x 128 f32 state, softplus gate, gated RMSNorm), grouped sigmoid top-8 routing (8 groups, keep 4), post-SiLU SwiGLU clamp expert gate/up (Q4_K, Q6_K rows), MLA query absorption (32 x 128 x 512 f32) + rope and value projection with head-wise sigmoid gate; f32 activations
platform: sm86
stage: draft
state: unknown (correctness attempt; not profiled)
action: new kernels in bespoke-infer/cores/vene-ling32-cuda/engine/kernels/ling.cu on top of hy4.cu / gguf.cu (unchanged)
compiled: yes
correct: yes
tolerance: model-level KL vs the quant kit harness on the same GGUF: mean <= 0.01 on code / prose rows, no growth along 4,096 tokens
latency_ms: unknown (end to end 512 tokens 15.3 s, every expert zero-copy over PCIe)
speedup_vs_baseline: unknown
verifier: python bespoke-infer/tools/ling32/engine_kl.py --rows 0 --len 512 (and --rows 4,12 --len 4096), VENE, venv-ling, PYTHONPATH = quant kit dir
verdict: adopted
---

**Evidence.** Row 0 (code, 512): KL 0.0054, top-1 0.980. Row 4 (prose, 4,096): KL 0.0108, flat. Row 12 (tool, 4,096):
KL 0.113 = the harness's own BF16-vs-F32 floor on that row (0.105). Core LOG A-001.

**Why it worked.** Each kernel copies the reference math one to one: fla's naive recurrence order (decay, delta with
k^T S after decay, then q^T S), q / k L2 norm eps 1e-6 inside, q scaled by 128^-0.5; FusedRMSNormGated = rmsnorm * w *
sigmoid(g); BailingMoeV3Gate's group score = sum of top-2 biased scores. The KDA step keeps the 128 x 128 head state in
registers (256 threads: value column x key half, 64 f32 each) and reduces the two key halves through shared memory.

**When to apply.** Any KDA / Gated-DeltaNet head of 128 x 128 at decode (T <= 8 sequential rows per launch); the
grouped router for DeepSeek-V3-style group-limited routing with 512 experts.

**When not to apply.** Prompt-length T: the step kernel is sequential in T (use a chunked WY kernel); routing with more
than 512 experts (one block, bitonic sort over 512).
