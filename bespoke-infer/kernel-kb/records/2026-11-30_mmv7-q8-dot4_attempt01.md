---
task: Inkling2-Mini verify dense projections as batched mat-vec; Q8_0 weights (34 B blocks) x Q8_1 activations (40 B blocks, repo x_quant layout); q 3072x2304, o 2304x3072, kv 1024x2304; NB = 4/8 batched rows per lane set
platform: gfx1030 (cherry, RX 6900 XT, RADV NAVI21)
stage: refine
state: memory-bound (cold DRAM: 441-442 GB/s = 87 % of the 507 GB/s baseline at NB = 4; 399-414 GB/s = 79-82 % at NB = 8; LDS traffic per block cut ~3x vs mmv7, zero dequant ALU)
action: replace mmv7's per-weight dequant + f32 dot with 8x dotPacked4x8EXT (v_dot4_i32_i8) over the packed i8 weights and packed i8 activations, one fma(float(int_dot), d_w * d_x, acc) per token, chunk Q8_1 blocks staged in LDS (SG = 64, RPW = 4, XLD = 1)
compiled: yes
correct: yes
tolerance: relL2 8.1e-8 vs an independent CPU Q8_1 oracle (gate 1e-5); vs the mmv7 FP32 gold the diff is the intended Q8_1 activation quantization (not bit-parity - the promotion gate is engine spec-check + KL); row0 bit-identical n = 1..8 (0 bit-diffs), 0 NaNs
latency_ms: -0.95 ms/verify at n = 4, -2.40 ms/verify at n = 8 vs the mmv7 Q8_0 baseline (GPU timestamps, medians over a 2 s DPM-settled loop, 1 GiB distinct cold-DRAM weight pools, x_quant inside the timed region)
speedup_vs_baseline: ~1.31x at NB = 4, ~1.22-1.26x at NB = 8 (bandwidth-ratio basis; per-verify ms from the harness bench)
verifier: /tmp/mmv7_q8_dot4_compile.sh (glslc -O --target-env=vulkan1.3 + spirv-val, static gates OpSDot >= 8); cc -O2 -std=c11 /tmp/mmv7_q8_dot4_test.c -lvulkan -lm; flock /tmp/cherry-inkling2-gpu.lock /tmp/mmv7_q8_dot4_test diff|bench
verdict: adopted
---

## Evidence

- Prototype `task-6382`: `/tmp/mmv7_q8_dot4.comp` (spec constants 0 NB, 1 G = K/32, 2 RPW, 3 WGS = SG * WAVES,
  4 SG, 5 WAVES, 6 XLD, 7 DBG; standard mmv7 128-B push prefix with `p.tick` = Q8_1 X base, `p.x` unused;
  grid ceil(M / (RPW * WAVES)), requiredSubgroupSize = SG). Winner config SG = 64, RPW = 4, WAVES = 4,
  WGS = 256, XLD = 1: RADV ISA 0 spills, 3 KiB LDS at NB = 4 (6 KiB at NB = 8), `v_dot4_i32_i8` in the loop,
  two WG barriers per chunk (XLD = 0 control: zero barriers, zero LDS - slower than XLD = 1 at the verify shapes).
- Diff run (CPU-only oracle): vs the independent CPU Q8_1 oracle relL2 8.1e-8 PASS (< 1e-5); vs mmv7 FP32 gold
  finite, 0 NaNs; row0 bit-identical across n = 1..8 on the NB = 8 pipeline (bitdiff 0) - the kernel clamps
  stores to `b < min(NB, n - b0)`, so an NB = 8 build serves any batch 1..8 unchanged.
- Bench run: 1 GiB distinct rotating weight pools (> Infinity Cache), DPM-settled, GPU timestamps:
  441-442 GB/s at NB = 4 and 399-414 GB/s at NB = 8 across the three verify shapes, with the repo
  x_quant dispatch inside the timed region (the quantization cost is already paid in those numbers).
- Repo integration (zero-GPU): `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mmv7_q8_dot4.comp`
  compiled by build.rs; glslc/spirv-val green, OUT_DIR .spv byte-identical to the standalone output,
  8 OpSDot + 2 OpControlBarrier; `cargo build --release -p cherry-inkling2-vulkan` 0 warnings.
  Wiring (engine L-037): opt-in CHERRY_MMV7_Q8_DOT4 = 1; dense fmt 2, rows >= 512, n in 2..=8 (q, k, v,
  kdyn, vdyn, o); x_quant hoisted once per distinct norm input before the L1071 group (3 quantizations -> 1),
  o quantizes itself with x_quant's double barrier; in-group dispatches without a hoisted region stay tuned.

## Why it worked or failed

The Q8_0 weight block already holds the 32 weights as packed signed i8; mmv7 spent its per-element budget on
unpacking + int->float + f32 FMA and only hit ~60-65 % of DRAM at the verify batch. Q8_1 activations (the
existing x_quant blocks) put the same 32 values as packed i8 with a block scale, so one `v_dot4_i32_i8`
covers 4 weights in one cycle and 8 of them cover a whole block; the per-token cost collapses to one fma.
The residual traffic is weights + 40 B/block activations; staging the chunk's blocks in LDS (NB * SG/RPW * 3
uvec4) removes the global re-reads mmv7 did per row while keeping 16-B coalesced loads. Staging reads for
tokens b >= n read stale xq bytes inside the buffer and are discarded by the store guard - never a NaN source.

## When to apply

Dense Q8_0 (fmt 2) GEMV/GEMM with >= ~512 rows and batch 2..8 (verify); activations already available as
Q8_1 blocks; reduction split per row over SG/RPW lanes with the xor-shuffle subtree restricted to LPRW lanes
(subgroupAdd over the whole wave sums several rows - the same trap mmv7 documents).

## When not to apply

Rows < 512 (grid cannot fill 80 CUs; mmv/mmv3 win - tune v23 lesson); batch 1 (single-row kernels);
non-Q8_0 formats (packed-i8 weight precondition); prefill (gemm_mmq already consumes x_quant blocks);
AUX_EMU oracle runs (must stay on the format-faithful kernels). Engine gates (spec-check widths 0,1,3,7 + KL)
decide promotion over mmv7: outputs carry Q8_1 activation quantization, they are NOT bit-identical to mmv7.
