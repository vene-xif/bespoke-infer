---
task: cherry prefill GEMM (dense Q8_0/Q6_K/Q4_K, grouped IQ3_XXS); TM=128 x TN=64, TK=32, 256 threads, i8 x i8 dot4
platform: gfx1030
stage: draft
state: unknown
action: add gemm_mmq.comp (signed dotPacked4x8EXT, double-buffered 9-int padded i8 LDS, on-the-fly activation quantization, exact integer weight expansion) and an opt-in CHERRY_MMQ=1 dispatch with Vulkan 1.3 shaderIntegerDotProduct feature gating
compiled: yes
correct: unknown
tolerance: relative L2 < 0.025 and 0 nonfinite outputs vs gemm2 (selftest --filter gemm_mmq, GPU run pending)
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Ishaders + spirv-val --target-env vulkan1.3 + spirv-dis; cargo test --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/engine/Cargo.toml --lib; cargo build -p cherry-inkling2-vulkan --release; selftest --filter gemm_mmq (not run: :8088 live, no GPU binaries)
verdict: inconclusive
---

**Evidence** — `gemm_mmq.comp` compiles and validates under Vulkan 1.3; `spirv-dis` shows one static
`OpSDot ... PackedVectorFormat4x8Bit` inside the K loop plus `OpCapability DotProductInput4x8BitPacked`
and `SPV_KHR_integer_dot_product` (no scalar FMA in the dot chain). LDS with the shipped specs
(TX=16, RN=4): Wi 2x128x9x4 = 9216 B, Ws 2x128x2x4 = 2048 B, Wm 2x128x4 = 1024 B,
Xi 2x64x9x4 = 4608 B, Xs 2x64x4 = 512 B, Xsum 2x64x4 = 512 B => **17,920 B (17.5 KiB)**.
One barrier per 32 K values (vs 16 for gemm2 at TK=16); WSKIP is wave-uniform via
`subgroupBroadcastFirst` and staging always runs, so skipped waves cannot deadlock the barrier.

**Why it worked or failed** — compile/static gates green; correctness and wall not measurable here because
the live service owns the GPU. gfx1030 accelerates only signed i8 x i8 packed dots, so every format is
expanded to signed bytes (Q4_K's `dmin*m` is folded through `Xsum`, Q6_K/IQ3_XXS keep two 16-element
scales). Activation i8 quantization (`d_x = max|x|/127`, `q_x = clamp(round(x/d_x), -127, 127)`) is the
only new error source; the A/B selftest uses gemm2 on identical bytes and weights as the oracle.

**When to apply** — after an actual GPU run clears `--filter gemm_mmq`, the 32k KL/top-1 gate and
T=512/1024 wall measurements; only then consider flipping CHERRY_MMQ default. The V13 feature gate
keeps gemm2 on drivers without `shaderIntegerDotProduct`.

**When not to apply** — no GPU measurement exists, so no speedup claim is made. IQ4_NL / NVFP4 / Q5_K /
F32 / BF16 are intentionally not routed (fractional codebooks or no exact signed-i8 expansion). Never
enable mixed-signedness `dotPacked4x8EXT` on gfx1030; never remove the wave-uniform guard or let a
skipped wave skip staging/barriers.
