---
task: Hy4-Flash prompt path, chunks of 2,048-4,096 tokens: dense Q8_0 GEMMs (K 192..16,384, N 128..16,384) via f16 dequant + gg_hg7; routed experts (IQ3_XXS / IQ4_XS, 1,536 x 1,536, 16 of 512 per token) via gg_moe_hg8 grouped GEMM; MLA attention via the token-path kernels in micro-batches
platform: sm86
stage: draft
state: unknown
action: Built the GEMM prompt path from Flash Next's hg7 / hg8 kernels with Hy4's own glue (per-head k_b / v_b GEMMs, clamp-SwiGLU, combine) and DMA-streamed experts.
compiled: yes
correct: yes
tolerance: component rel err vs host f64 <= 1e-3 (f16 GEMMs); end-to-end KL vs Maya's prompt path within Maya's own path-to-path KL (0.25-0.27)
latency_ms: 5200 (2,048-token prompt)
speedup_vs_baseline: 2.6 (vs Maya's 148 tok/s on the same machine)
verifier: vene-hy4-cuda selftest; vene-hy4-cuda kld --base refs/hy4/base-4x4096.kld --ref refs/hy4/maya-c4096.kld --chunks 1
verdict: adopted
---

## Evidence
selftest: hg7 2.749e-4, hg8 gate|up 2.075e-4, hg8 down 2.041e-4. KL chunk 0: 0.272 (CPU tier off) / 0.222 (on).
2,048-token prompt 5.2-5.6 s (372-392 tok/s). A first run gave KL 2.2-3.0: the cause was not the prompt path but an
adaptive-cache fetch grid (see the expert-cache record / dead ends) that both paths shared — component tests that
compare two paths reading the same corrupted state cannot see it.

## Why it worked or failed
Reusing proven GEMM kernels (hg7 dense, hg8 grouped experts) made the new path correct at the component level on the
first build; the end-to-end failure came from shared state. The bisection that found it: KL of each path against the
external reference with features toggled (prompt path off, cache static), not path-vs-path comparisons.

## When to apply
New prompt paths: validate components against an f64 host reference and the whole path against an external
reference; when two internal paths agree but the reference disagrees, suspect shared state (caches, tables).

## When not to apply
Speed: v1 is unprofiled (per-head GEMM launches, f32 GEMVs over thousands of rows for F32 weights, attention on CUDA
cores, host-side item building with syncs per layer).
