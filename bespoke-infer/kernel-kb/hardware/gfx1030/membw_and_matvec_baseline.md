---
platform: gfx1030 (cherry, RX 6900 XT 16 GiB, 80 CU, wave32 on RADV)
source: measurement (cherry-inkling2-vulkan `mem-bw`, `bench-mmv`, `grid-test`, desktop idle)
verified_on: 2026-11-24, cherry
---

# Streaming bandwidth and mat-vec baseline on the RX 6900 XT

Streaming read of a 256 MiB VRAM buffer (`membw.comp`; DRAM spec 514.6 GB/s):

| load width | 576 workgroups | 4,096 workgroups |
|---|---|---|
| vec4 (16 B) | 274.3 GB/s | 501.0 GB/s |
| dword (4 B, one per thread) | **507.1 GB/s** | 481.9 GB/s |
| u16 | 500.7 GB/s | 503.5 GB/s |
| u8 | 401.6 GB/s | 444.8 GB/s |

So coalesced byte-level loads lose ~12 %; mat-vec kernels that read weight bytes must stage or pack.

Mat-vec on real model tensors (1 row, GB/s of weight bytes, `bench-mmv`, mmv7 is the batched-dense variant):

| tensor | best | other notable |
|---|---|---|
| `output.weight` head, Q5_K, 316 MB | mmv6 w4 **491.8 GB/s** | mmv7 nb4 w4 433.0; mmv4 R8 401.5; mmv 260.1 |
| `blk.0.attn_q.weight` Q6_K, 10 MB | mmv **489.9 GB/s** | mmv6 ko1 483.6; mmv4 R8 372.1; mmv3 R8 288.5 |
| `blk.0.attn_output.weight` Q8_0-class, ~5 MB | mmv **770.7 GB/s** | (above DRAM: stays in RDNA2's Infinity Cache between replays) |
| `blk.0.ffn_gate_inp.weight` F32, 128x2304 | mmv 77.5 GB/s | latency-bound at 15 µs |
| `blk.8.loop_q_ctrl_down.weight` F32, 64x4608 | mmv nb4 88.3 GB/s | tiny-k shapes far from roofline |

**Infinity Cache effect (mechanism, why):** Navi 21's 128 MB L2-side cache absorbs any tensor that stays hot across
replay; sub-10 MB tensors measured in a bench loop run 1.5-1.6x DRAM speed, 256 MB streams do not. Decode's per-step
weight set (~3.1 GB) misses it almost entirely; single hot tensors (head, one layer's projections) benefit.

**When to apply:** size per-kernel expectations for gfx1030: ~490 GB/s for large streaming mat-vecs (95 % of spec),
up to ~770 for cached tensors; mmv6-style (lane per 32-weight group) wins big IQ/Q tensors, plain mmv already hits
roofline on medium dense ones; mmv3 row-staging (the gfx803 winner) loses on RDNA2 (LDS staging is redundant when
the L2/L0 path is that wide).
**When not to apply:** do not extrapolate the cached numbers to per-token weight traffic; do not use vec4 staging at
low workgroup counts on raw DRAM streams.

Grid barrier (`gridtest.comp`, 36 workgroups, 1M elements, dependent phases): 53.25 µs per phase — persistent
kernels that poll a barrier over a 4 MB array are not free on RDNA2; check array size before comparing to gfx803's
~0.5 µs claim.

Kernel self-test (G1) across Q8_0/Q6_K/Q5_K/Q4_K/F32/BF16/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ4_NL/NVFP4 on all mmv
variants: 74/74 ok, max rel err < 3e-8 — the gfx803 kernels are numerically correct on `gfx1030` at wave32.
