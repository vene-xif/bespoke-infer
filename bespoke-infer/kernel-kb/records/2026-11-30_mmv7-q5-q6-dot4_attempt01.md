---
task: Inkling2-Mini verify/head dense GEMVs for the K-quant weights; Q5_K (176 B / 256 weights) and Q6_K (210 B / 256 weights) x Q8_1 activations (40 B blocks, repo x_quant layout); head 201024x2304, q 3072x2304 (12 visits), o 2304x3072; NB = 4/8 batched rows per lane set
platform: gfx1030 (cherry, RX 6900 XT, RADV NAVI21)
stage: refine
state: memory-bound (cold DRAM: Q5_K head 480.5 GB/s = 94.8 % of the 507 GB/s baseline at NB = 4, 464.3 GB/s = 91.6 % at NB = 8; Q6_K q 19.6 us at NB = 8, 16.3 us at NB = 4, both cold)
action: one lane per 32-value group extracts packed i8 weight bytes straight from the GGUF block (Q5_K: low nibble | high-bit-plane<<4 -> 0..31; Q6_K: low nibble | 2-bit-plane<<4 then -32 without borrow), 8 (Q5_K) / 4-per-half (Q6_K) dotPacked4x8EXT against the LDS-staged Q8_1 blocks, one fma per block (Q5_K adds the -dmin*mn*xsum term from the x_quant sum field), xor-shuffle reduce over the LPRW lanes
compiled: yes
correct: yes
tolerance: relL2 < 1e-6 vs an independent CPU Q8_1 dequant oracle for both formats; vs the mmv7 FP32 gold finite, 0 NaNs; row0 bit-identical n = 1..8 (0 bit-diffs) - the kernel clamps stores to b < min(NB, n - b0), NB = 1 legal (768 B LDS)
latency_ms: Q5_K head (201024 x 2304, 1.21 GiB distinct pool): 1105 -> 687 us at NB = 8 (-0.418 ms/verify), 760 -> 664 us at NB = 4 (-0.097); Q6_K q (3072 x 2304, 12 visits): 37.0 -> 19.6 us at NB = 8 (-0.209 ms/verify), 24.1 -> 16.3 at NB = 4 (-0.093), zero extra x_quant when q shares the q4_pf region (GPU timestamps, medians, 2 s DPM-settled loops, x_quant inside the timed region)
speedup_vs_baseline: 1.61x head / 1.89x q at NB = 8, 1.14x head / 1.48x q at NB = 4 (mmv7/mmv6 FP32 baselines)
verifier: /tmp/mmv7_q5_q6_dot4_test.c (cc -O2 -std=c11 -lvulkan -lm); flock /tmp/cherry-inkling2-gpu.lock /tmp/mmv7_q5_q6_dot4_test diff|bench; glslc -O --target-env=vulkan1.3 + spirv-val
verdict: adopted
---

## Evidence

- Prototype `task-6414`: `/tmp/mmv7_q5_q6_dot4.comp` (spec constants 0 NB, 1 G = K/32, 2 RPW,
  3 WGS = SG * WAVES, 4 SG, 5 WAVES, 6 XLD, 7 DBG, 8 FMT; standard mmv7 128-B push prefix with
  `p.tick` = Q8_1 X base, `p.x` unused, acc = 2 fused-softcap epilogue for the head;
  grid ceil(M / (RPW * WAVES))). Winner config SG = 64, RPW = 4, WAVES = 4, WGS = 256, XLD = 1,
  same LDS staging as mmv7_q8_dot4 (kernel-kb 2026-11-30_mmv7-q8-dot4_attempt01).
- Diff run (CPU-only oracle): both FMTs relL2 < 1e-6 vs the independent CPU Q8_1 dequant oracle,
  finite vs-mmv7 diffs, 0 NaNs, row0 bit-identical across n = 1..8 (bitdiff 0).
- Bench run: 1.21 GiB distinct rotating head pool / per-shape pools > Infinity Cache, cold DRAM,
  x_quant inside the timed region. Q5_K: 91.6 % (NB = 8) to 94.8 % (NB = 4) of the 507 GB/s
  baseline. Q6_K q: the 12 per-verify visits halve (37.0 -> 19.6 us at NB = 8) with the q4_pf
  hoist sharing one x_quant per distinct norm input (zero extra quantization).
- Repo integration (zero-GPU): `engine/shaders/mmv7_q5_q6_dot4.comp` compiled by build.rs
  (glslc -O --target-env=vulkan1.3 + spirv-val green); wired in engine L-038: dense fmt 4 / 5,
  rows >= 512, K % 256, n in 1..=8 through `mmv_l_q4` (q, o, kv, sharing the q4_pf region when
  K = D) plus the head path (`output.weight`, Q5_K, nout in 1..=8, fused softcap acc = 2) so W = 0
  and W >= 1 logits agree through the head too; toggle CHERRY_MMV7_Q56_DOT4 (default ON with
  CHERRY_MMV7_Q8_DOT4, which the passed spec-check --widths 0,1,3,7 + short.tokens KL gates
  promoted to default ON). `cargo build --release -p cherry-inkling2-vulkan` 0 warnings.
- Engine-level spec-check + KL gates for the Q5_K/Q6_K wiring itself: pending (zero-GPU task).

## Why it worked or failed

The K-quant blocks keep 32 values per group as packed nibbles + a bit-plane: Q5_K stores the 5th
bit in a per-row bitmap plane and Q6_K the top 2 bits in a 2-bit plane, so a few shifts + ANDs per
packed u32 rebuild signed-i8 payload bytes (0..31 and -32..31) that `v_dot4_i32_i8` consumes
directly - no LUT, no int->float, same dot density as Q8_0. Q5_K's per-group scale/min fold into
one fma plus one f32 multiply by the x_quant `sum(x)` field; Q6_K's signed i8 sub-scales fold into
the fma scalar (identical numerics to the gemm_mmq XQ = 1 HALF_SCALE path). 91.6-94.8 % of cold-DRAM
peak: the dequant ALU is fully hidden behind the weight stream.

## When to apply

Dense Q5_K / Q6_K (fmt 4 / 5) GEMV with >= ~512 rows (incl. the 201 k-row vocab head) and batch
1..=8, activations available as Q8_1 blocks; K % 256 (block-row alignment).

## When not to apply

Rows < 512; batch > 8 or prefill (gemm_mmq already consumes x_quant blocks); AUX_EMU oracle runs;
Q4_K (needs the same trick with 2 nibbles + per-8 scales, not the 1-bit plane); MoE IQ3_XXS
(grouped codebook path). Engine gates (spec-check widths 0,1,3,7 + KL) decide promotion over the
tuned mmv paths: outputs carry Q8_1 activation quantization, NOT bit-parity with the FP32 kernels.
