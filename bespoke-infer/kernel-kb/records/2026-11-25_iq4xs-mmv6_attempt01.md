---
task: SenseNova-Loop-9B v3 batch-1 decode mat-vec, IQ4_XS ffn_gate / ffn_up of blk.12-27 (32 tensors, 12288×4096, K 4096, 136 B per 256-value super-block)
platform: gfx803
stage: draft
state: memory-bound (streaming: 92.00 GB/s = 40.07 % of the measured 229.6 GB/s ceiling; no ncu on this attempt)
action: decode IQ4_XS in mmv6's existing 8-lane wave layout with one lane per 32-value sub-block; stage the 16 IQ4_NL codebook values from the device table into LDS once per workgroup
compiled: yes
correct: yes
tolerance: max |y_gpu - y_cpu| / max |y_cpu| < 1e-4 (no separate absolute tolerance)
latency_ms: 0.29065 per dispatch (mean of 20 GPU timestamps in one command buffer, all other formats 0.034-3.788)
speedup_vs_baseline: unknown
verifier: selftest-mmv G1 on AUX1 card A — `~/sensenova/bin/aux-sensenova-vulkan selftest-mmv --device 06:00.0 --model ~/sensenova/models/SenseNova-Loop-9B-8GB-v3.gguf`, 20 timestamps per shape, CPU `sdk/weights/gguf_dequant` IQ4_XS branch + f64 dot oracle
verdict: adopted
---

## Evidence
`cargo build --release -p aux-sensenova-vulkan`: clean, no warnings. On AUX1 card A (RX 580, RADV POLARIS10,
06:00.0), all 15 distinct shapes PASS; IQ4_XS 12288×4096 `blk.12.ffn_gate.weight`: err 1.22e-7, 290.65 µs,
92.00 GB/s, 40.07 % of 229.6 GB/s, 64 mat-vecs/token. Decode-weighted average across all resident shapes rose from
49.92 % (W4.1, 371 mat-vecs/token) to 47.48 % (8,083,767,296 bytes / 74,151 µs over 435 mat-vecs/token =
109.02 GB/s). The CPU oracle is the SDK's GGUF dequantizer; its IQ4_XS branch matches the 136-byte super-block layout
used here (f16 d, u16 scales_h, u8 scales_l[4], qs[128]; 8 sub-blocks of 32 values, signed codebook `kvalues_iq4nl`).

Two draft bugs were caught by that oracle before the final run: the fourth nibble index must be masked (`TF(v >> 24
& 15)`), and `xv` takes vec4 indices, so the low / high nibble groups use `xo + i` / `xo + 4 + i`, not `2i / 2i+1`.

## Why it worked or failed
IQ4_XS reuses the K-quant wave layout: 8 lanes per row, lane `ib` owns sub-block `ib` of each 256-weight super-block,
so its scale is read once and the 128 quant bytes per super-block are covered once across the 8 lanes. The signed
16-entry codebook is a device buffer (built from `sdk/weights` tables) staged into LDS at workgroup start; a GLSL
const array indexed at runtime spills to per-thread scratch on gfx803. At 40 % of peak the decode is still
bandwidth-limited by the streaming weight bytes, not by the codebook lookups; no tuning was attempted in this task.

## When to apply
Batch-1 mat-vecs over IQ4_XS weights on gfx803 with K a multiple of 256 and tables staged per workgroup.

## When not to apply
Small rows where a 256-thread workgroup is launch-bound, or kernels that already dequantize whole rows into LDS;
do not move the codebook into a dynamically indexed GLSL const array (see `hardware/gfx803/compiler-scratch.md`).
