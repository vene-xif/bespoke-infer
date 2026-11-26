# Measured ceilings — AUX1 card A (RX 580 8 GB, PCI 06:00.0, gfx803 / RADV POLARIS10)

Measured 2026-11-25 with `target/release/aux-sensenova-vulkan` built on CHERRY, copied to
`~/sensenova/bin/` on AUX1. Each run is a fresh process:
`aux-sensenova-vulkan mem-bw --device 06:00.0` and `aux-sensenova-vulkan fma-peak --device 06:00.0`.
Both probes use the engine's GPU timestamp queries (not host wall time). Card B (05:00.0) was not used.

## Power and clocks (read only, unchanged)

| Item | Value |
| --- | --- |
| `power1_cap` (card1 = 06:00.0 via `/sys/class/drm/card1/device`) | 100000000 µW = **100 W** (`power1_cap_max` 217 W) |
| `pp_dpm_sclk` levels | 300, 600, 900, 1162, 1233, 1275, 1319, **1360 MHz (active, level 7)** |
| `pp_dpm_mclk` levels | 300, 1000, **2000 MHz (active, level 2)** |

Clocks were sampled before the runs and again afterwards: still 1360 / 2000 MHz. No power or clock settings
were modified.

## Memory bandwidth (`mem-bw`)

256 MiB device-local buffer; `membw.comp` with 4 load widths (vec4, dword, u16, u8) × 2 workgroup counts
(576, 4096); 10 dispatches per config averaged by GPU timestamps. The best result across all modes and counts
is reported per process.

| Run | Best GB/s | Winning config | % of 256 GB/s |
| --- | --- | --- | --- |
| 1 | 229.6 | dword, 4096 workgroups | 89.7 % |
| 2 | 229.6 | dword, 4096 workgroups | 89.7 % |
| 3 | 229.8 | dword, 4096 workgroups | 89.8 % |

- Best 229.8 GB/s, median 229.6 GB/s.
- Spread (max − min) / median = 0.2 / 229.6 = **0.09 %** (target ≤ 2 %). No warm-up needed.
- Best / theoretical = 229.8 / 256 = **89.8 %** (median: 89.7 %).

## fp32 multiply-add throughput (`fma-peak`)

Each invocation runs 8 independent chains of 4096 multiply-adds (32768 multiply-adds = 65536 FLOPs);
configs: 64/256 threads per workgroup × 64/256/1024 workgroups, 5 fresh GPU-timestamped submissions per
config, best of five per config. `--variant` selects `fma` (GLSL `fma()`), `mad` (`acc = acc * x + y`,
no `precise`), or `mac` (`acc += x * y`, the GEMM shape); no flag runs all three. The winning config in
every process was **256 threads/wg × 1024 workgroups**. Throughput = 2 × multiply-adds / dispatch time.

| Variant | Run 1 | Run 2 | Run 3 | Best | Median | Spread | % of 6.17 TFLOPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fma` | 3042.2 | 3042.4 | 3043.0 | 3043.0 | 3042.4 | 0.03 % | 49.3 % |
| `mad` | 3040.8 | 3040.9 | 3042.2 | 3042.2 | 3040.9 | 0.05 % | 49.3 % |
| `mac` | 5384.9 | 5386.2 | 5387.3 | 5387.3 | 5386.2 | 0.04 % | 87.3 % |

All numbers are GFLOP/s; spread = (max − min) / median (target ≤ 2 %). No warm-up needed.

### ISA evidence (`RADV_DEBUG=shaders` on AUX1, 2026-11-25)

`fma` and `mad` produce identical inner loops: no `v_fma_f32`, `v_mac_f32`, `v_mad_f32` or `v_fmac_f32`
in the ISA (both workgroup-size shaders dumped: 65538 `v_mul_f32_e32` + 65566 `v_add_f32_e32`, 0 fused ops).
Three consecutive inner-loop instructions:

```asm
v_mul_f32_e32 v1, s16, v1                                   ; 0a020210
v_add_f32_e32 v8, s15, v8                                   ; 0210100f
v_add_f32_e32 v7, s13, v7                                   ; 020e0e0d
```

`mac` emits 65536 `v_mac_f32_e32` (32768 per shader) plus 8222 `v_add_f32_e32` (counter and setup):

```asm
v_mac_f32_e32 v9, s8, v2                                    ; 2c120408
v_mac_f32_e32 v10, s9, v2                                   ; 2c140409
v_mac_f32_e32 v3, s0, v2                                    ; 2c060400
```

### Measured explanation

The original hypothesis is disproved: ACO did not emit `v_fma_f32` for GLSL `fma()`, and
`acc * x + y` did not contract either. `v_mac_f32` computes `dst = dst + src0 * src1`, so the addend
must be the accumulator; the `mad` form (`acc = acc * x + y`, addend `y`) cannot use it. GCN issues one
64-lane VALU operation per cycle: separate `v_mul_f32` + `v_add_f32` need two issue slots for 2 FLOPs,
capping throughput at ~3.04 TFLOPS (49.3 %), while `v_mac_f32` delivers both FLOPs in one slot and
reaches 5.39 TFLOPS (87.3 %). The `mac` probe needs one extra `v_add_f32` per 8 MACs to vary the
multiplicand; scaling by 9/8 gives ~6.06 TFLOPS (98 % of theoretical) for an overhead-free MAC chain.
Clocks stayed at 1360 MHz and board power was 35–59 W (below the 100 W cap) during sustained MAC runs,
so the remaining gap is not power/clock throttling.

**Prefill compute ceiling: 5.39 TFLOPS (best variant `mac`, `v_mac_f32`), 87.3 % of the 6.17 TFLOPS
theoretical fp32 peak.** GEMM kernels must emit `v_mac_f32`/`v_mad_f32` (`acc += a * b`) to reach it;
separate multiply and add instructions cap them at ~3.04 TFLOPS.
