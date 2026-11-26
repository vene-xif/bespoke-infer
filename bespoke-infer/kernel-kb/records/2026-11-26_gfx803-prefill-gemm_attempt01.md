---
task: SenseNova-Loop-9B v3 prefill GEMM Y[T][M] = W[M][K] · X[T][K], Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS, 15 distinct shapes (M up to 248320, K up to 12288), T = 1/7/64/512
platform: gfx803
stage: draft
state: compute-bound (43.23 % of the measured 5.39 TFLOPS v_mac ceiling at T=512; per-shape 1.4-57.6 %)
action: ported inkling2 gemm2's dense 128x128x16 tiling into our engine with token-major X/Y push constants, added our mmv6 IQ4_XS decode with its 16-value codebook staged in LDS, fixed the dq8 IQ4_XS nibble/part addressing, and built a CPU-oracle selftest
compiled: yes
correct: yes
tolerance: max |y_gpu - y_cpu| / max |y_cpu| <= 1e-4, y_cpu = SDK GGUF dequant + f64 dot; worst observed 5.36e-6
latency_ms: 1.75-396.82 ms per dispatch at T=512 (32x4096 .. 248320x4096); decode-weighted 5762.91 ms per 435 GEMMs/token
speedup_vs_baseline: unknown (no prior prefill GEMM in this engine; inkling2's grouped GEMM was ~0.9 TFLOPS on a different workload)
verifier: `cargo build --release -p aux-sensenova-vulkan` (clean); AUX1 card A, 3 fresh runs of `~/sensenova/bin/aux-sensenova-vulkan-gemm selftest-gemm --device 06:00.0 --model ~/sensenova/models/SenseNova-Loop-9B-8GB-v3.gguf --t 512` (15/15 shapes PASS each); `RADV_DEBUG=shaders` ISA dump of the same run at --t 1; `selftest-mmv` unchanged (15/15 PASS, 47.42 % of 229.6 GB/s)
verdict: adopted
---

## Evidence
Three fresh processes, 15/15 shapes PASS at T ∈ {1, 7, 64, 512}; worst relative error 5.36e-6 (Q4_K
4096x12288), typical 1.1e-6 - 4.1e-6, i.e. f32 accumulation noise against the f64 CPU oracle. At T=512
the per-shape throughput is 76 GFLOP/s (32x4096, launch-bound) to 3103 GFLOP/s (IQ4_XS 12288x4096,
57.5 % of ceiling); the head (248320x4096, Q4_K) reaches 2629 GFLOP/s (48.8 %). Decode-weighted
(per-token execution counts from `budget.md`, 435 GEMMs/token): 13439.5 GFLOP / 5767.81 ms (median run) =
2330.1 GFLOP/s = **43.23 % of 5.39 TFLOPS**; three runs 43.27 / 43.19 / 43.23 %, spread 0.18 %.
`selftest-gemm --t 8` reaches only 2.47 % of ceiling: a 128-token tile fed 8 tokens wastes 15/16 of the
token lanes; this is the expected tail regime, not a regression.

`RADV_DEBUG=shaders` on AUX1 (5 gemm2 pipeline specializations): every final ISA dump contains one
basic block with **1024 `v_mac_f32_e32`, 0 `v_mul_f32`, 0 `v_add_f32`, 0 `v_fma_f32`** (16 K steps ×
8 rows × 8 tokens per workgroup); the same block appears for Q4_K and IQ4_XS. Setup/address arithmetic
outside the hot loop has 2-9 `v_mul_f32` and no fp32 adds. The `acc += a * b` form is therefore the
emitted instruction, matching `2026-11-25_gfx803-fma-vs-mac-peak`.

The first run failed IQ4_XS with err ~1: `dq.glsl`'s dq8 IQ4_XS branch used `q = blk + 8 + 4*part`
and `sh = 4*(part&1)`, but the GGUF layout puts values 0..15 in low nibbles of bytes 0..15 and values
16..31 in high nibbles of those same bytes (SDK `gguf_dequant.rs`). Correct addressing is
`q = blk + 8 + 16*sub + 8*(part&1)`, `sh = 4*(part>>1)`; mmv6's hand-written path already had it.

## Why it worked or failed
The weight unit (8 values) is decoded once per 128-row tile into LDS and reused by 128 tokens, so at
T=512 the kernel is compute/FMA-bound rather than streaming weights. The 16-value IQ4 codebook is
staged in LDS once per workgroup (same reason as mmv6: a dynamically indexed const array spills to
scratch). K-quants pay extra decode ALU per unit (Q5_K 34-38 %, Q6_K 39 %, Q4_K 45-53 %, IQ4_XS
57 %), Q8_0 41-43 %; small M leaves most row tiles idle. No tuning performed (P9's remit).

## When to apply
Prefill chunks with many tokens (T >= 128; the model layer path is the remaining integration), f32
activations in token-major layout, K a multiple of 256, and one of the five formats above.

## When not to apply
Batch-1 decode (use mmv6), or formats outside the five; this port has no MoE routing, dq16 expert
formats, split-K or tick-driven batching — those remain in inkling2's gemm2.
