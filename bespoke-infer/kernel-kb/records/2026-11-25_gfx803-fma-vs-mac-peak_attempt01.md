---
task: fp32 FMA peak probe — 8 independent chains × 4096 multiply-adds per invocation (GEMM accumulator shape), fp32
platform: gfx803
stage: refine
state: compute-bound
action: compared GLSL fma(), acc = acc*x + y and acc += x*y, then dumped RADV ISA to identify the emitted instructions
compiled: yes
correct: yes
tolerance: n/a (throughput probe; no numerical reference output; timing from GPU timestamp queries)
latency_ms: unknown (throughput measured instead: median 3042.4 / 3040.9 / 5386.2 GFLOP/s for fma / mad / mac)
speedup_vs_baseline: 1.77x (mac 5386.2 vs fma 3042.4 GFLOP/s)
verifier: RADV_DEBUG=shaders ISA dump on AUX1 card A (06:00.0); engine fma-peak --device 06:00.0; source cores/aux-sensenova-vulkan/engine/shaders/fmapeak*.comp
verdict: adopted
---

## Evidence

`fma` and `mad` inner loops contain 65538 `v_mul_f32_e32` + 65566 `v_add_f32_e32` and **no** fused op
(`v_fma_f32`, `v_mac_f32`, `v_mad_f32`, `v_fmac_f32`); median 3042.4 and 3040.9 GFLOP/s (49.3 % of
6.17 TFLOPS theoretical). `mac` emits 65536 `v_mac_f32_e32` (32768 per shader) and reaches 5386.2
GFLOP/s = **5.39 TFLOPS, 87.3 % of theoretical**. Clock stayed at 1360 MHz; board power 35–59 W of a
100 W cap. Raw data: `cores/aux-sensenova-vulkan/engine/ceilings.md` (2026-11-25, 3 fresh processes,
5 GPU-timestamped submissions per config, best config 256 threads/wg × 1024 workgroups).

## Why it worked or failed

ACO on gfx803/RADV lowers GLSL `fma()` and `acc*x+y` to separate `v_mul_f32` + `v_add_f32`; the
addend in those forms is `y`, not the accumulator, so `v_mac_f32` (`dst = dst + src0*src1`) cannot be
used. GCN issues one 64-lane VALU op per cycle: two instructions for 2 FLOPs cap throughput at ~3.04
TFLOPS, while one `v_mac_f32` delivers both FLOPs and reaches 5.39 TFLOPS. The extra `v_add_f32` per 8
MACs needed to vary the multiplicand accounts for most of the remaining gap (~6.06 TFLOPS scaled).

## When to apply

GEMM/prefill kernels: write the inner loop as `acc += a * b` with the accumulator as the addend, and
verify with the ISA dump. Budget prefill at 5.39 TFLOPS (85 % target 4.58 TFLOPS).

## When not to apply

Do not budget 6.17 TFLOPS theoretical for a GLSL expression that does not lower to `v_mac_f32`;
`fma()`-style expressions and `acc = acc*x + y` cap at 3.04 TFLOPS on this stack.
