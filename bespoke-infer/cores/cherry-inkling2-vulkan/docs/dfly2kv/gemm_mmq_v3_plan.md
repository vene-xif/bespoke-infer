# Plan: `gemm_mmq` v3 — Pre-Quantized `Q8_1` Activations + `RN=8` 128-VGPR Fix + MoE `TN=128` & Default `gemm_down`

## Context & Verified v2 Numbers (RX 6900 XT, 4,096 tok, `chunk=1024`)
- `gemm2` baseline: `4.58s` (`894 tok/s`)
- `gemm_mmq` v2 (+ `AUX_DN=64,16,32`): **`3.01s` (`1,361 tok/s`, +52%!)**, `KL = 9.02e-4`, `top1_match = 1`
  - `o`: `280.9 -> 119.9 ms` (2.34x), `q`: `340.7 -> 159.8 ms` (2.13x), `gate`: `308.4 -> 160.1 ms` (1.93x)
  - `gemm_down` (`NVFP4`): `697.0 -> 438.6 ms` (1.59x)
  - `gemm_gate_up` (`IQ3_XXS`): `1540.9 -> 1039.5 ms` (1.48x)
- `RADV_DEBUG=shaderstats` findings:
  1. Dense `RN=8` (`128x128`) used `256 VGPRs` (`Pre-Sched 194`, `4 Subgroups/SIMD`) because `[[unroll]] for jg` unrolled both `jg=0` and `jg=1` simultaneously.
  2. Every workgroup in `gemm_gate_up` (8 WGs/expert), `gemm_down` (18 WGs/expert), and `q`/`k`/`v`/`gate` (32+ WGs) redundantly reads `fp32` X and quantizes X to `i8` on the fly inside `stage()`.
  3. `MOE_DN` defaulted to `tx=32`, preventing `gemm_down` from using `gemm_mmq` without `AUX_DN=64,16,32`.
  4. MoE used `TN=64` (`RN=4`), splitting the ~128 tokens/expert across 2+ tiles (2x weight loads & dequant vs `TN=128`).

## Files to Create / Modify (in `/home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan`)
1. `engine/shaders/x_quant.comp` (NEW)
2. `engine/shaders/gemm_mmq.comp` (v3 update)
3. `engine/src/engine.rs` (allocate `xq` scratch buffer, add `x_quant()` helper, route `gemm()` and `gemm_moe()` with `Q8_1` X, support `tn=64` and `tn=128` with `tx=16`, default `moe_dn()` to `tx=16` when `CHERRY_MMQ=1`)
4. `engine/src/selftest.rs` (update `gemm_mmq` selftest to test pre-quantized `Q8_1` via `x_quant`, including `RN=8` MoE!)

## Exact Specification

### 1. New Shader: `engine/shaders/x_quant.comp`
Quantizes an `f32` activation matrix `X[n][K]` (stride `ldx`, `K` multiple of 32) into `Q8_1` blocks `XQ[n][K/32]`:
- Block layout (40 bytes = 10 `u32`s per 32 floats, 4-byte aligned):
  - `u32[0..7]`: 8 packed `int`s (32 signed `i8` values in `[-127, 127]`, little-endian)
  - `u32[8]`: `floatBitsToUint(dx)` where `dx = max(|x|) / 127.0`
  - `u32[9]`: `floatBitsToUint(sum)` where `sum = sum(x[0..31])`
- Workgroup: `local_size_x = 256` (64 groups of 4 lanes; each 4-lane group owns one 32-element block = 8 floats/lane via 2 `vec4` loads).
- Dispatch: `gx = (n * (K / 32)).div_ceil(64)` (or `gx = (K / 32).div_ceil(64), gy = n` — even simpler and avoids division!).
  - Wait: using `gx = (K / 32).div_ceil(64), gy = n` (where `n` is `p.n != 0 ? p.n : tick_n(p.tick)` or `p.n` for MoE routed pairs `8 * tick_n`):
  - Wait: for MoE `gemm_down`, `n` is dynamic (`tick_n(p.tick) * 8`)! So pass `uint xmul` in push constants (`1` for dense / `gemm_gate_up`, `8` for `gemm_down` where `n_rows = tick_n(p.tick) * p.xmul`, or if `p.n != 0`, `n_rows = p.n`)!
  - Let's check: `gy` up to `8192` is well within Vulkan `maxComputeWorkGroupCount[1] = 65535`.
  - Each 4-lane group `blk = gx * 64 + (t >> 2)`, `part = t & 3u`, `row = gy`:
    - If `row >= n_rows || blk >= K/32`: return (safe: no barriers in this shader, only `subgroupShuffleXor(val, 1)` and `subgroupShuffleXor(val, 2)` within the 4-lane group, which are always uniform within a 4-lane group since `blk` is identical across the 4 lanes!).
    - Load `vec4 va = V4(p.x + (uint64_t(row) * p.ldx + blk * 32u + part * 8u) * 4u).v[0];` and `vb = ...v[1]`.
    - Compute `mx = max(|v[0..7]|)`, `sum = sum(v[0..7])`.
    - `mx = max(mx, subgroupShuffleXor(mx, 1u)); mx = max(mx, subgroupShuffleXor(mx, 2u));`
    - `sum += subgroupShuffleXor(sum, 1u); sum += subgroupShuffleXor(sum, 2u);`
    - `float dx = mx / 127.0, inv = dx > 0.0 ? 1.0 / dx : 0.0;`
    - Quantize 8 floats to `int q[8] = clamp(int(round(v[j] * inv)), -127, 127)`.
    - Pack `int p0 = pack4(q[0..3])`, `int p1 = pack4(q[4..7])`.
    - Store to `dst = p.xq + (uint64_t(row) * (p.K / 32u) + blk) * 40ul`:
      - `U32(dst + uint64_t(2u * part) * 4ul).v[0] = uint(p0);`
      - `U32(dst + uint64_t(2u * part + 1u) * 4ul).v[0] = uint(p1);`
      - `if (part == 0u) { F32(dst + 32ul).v[0] = dx; F32(dst + 36ul).v[0] = sum; }`
- Register `x_quant.comp` in `engine/build.rs` (check how shaders are compiled/included in `build.rs` and `gpu.rs`!).

### 2. `engine/shaders/gemm_mmq.comp` (v3)
- Add specialization constant `constant_id = 9`: `XQ = 1u` (`1` = `p.x` points to pre-quantized `Q8_1` buffer with 40-byte blocks, `0` = legacy `f32` on-the-fly quantization fallback).
- When `XQ != 0u`:
  - `stage_x(k0, b)`:
    - `kb = k0 >> 5;` (block index `0 .. K/32 - 1`).
    - Each token needs 10 `u32`s (`8` packed `i8` + `dx` + `sum`).
    - For `TN = 64` (256 threads = 4 lanes/token, `pass = 0`):
      - `tok = t >> 2u`, `part = t & 3u`.
      - `uint64_t xb = p.x + (uint64_t(xr) * (p.K >> 5u) + kb) * 40ul;`
      - `Xi[b][2u * part][tok] = int(U32(xb + uint64_t(2u * part) * 4ul).v[0]);`
      - `Xi[b][2u * part + 1u][tok] = int(U32(xb + uint64_t(2u * part + 1u) * 4ul).v[0]);`
      - `if (part == 0u) { Xs[b][tok] = ok ? F32(xb + 32ul).v[0] : 0.0; Xsum[b][tok] = ok ? F32(xb + 36ul).v[0] : 0.0; }`
    - For `TN = 128` (`pass = 0..1`): same loop over `pass = 0..TN/64-1`!
    - Note: precompute `xr` (`uint g_xr[2]`) and `ok` (`bool g_xok[2]`) once before the K loop as in v2!
- **Fix `RN = 8` VGPR pressure (`256 -> <= 128 VGPRs`, `4 -> 8 Subgroups/SIMD`)**:
  - Change `[[unroll]] for (uint jg = 0u; jg < RN / 4u; ++jg)` to `[[dont_unroll]]` when `RN > 4u` (e.g. `if (RN == 4u) { dot_half(b, 0u, ...); } else { [[dont_unroll]] for (uint jg = 0u; jg < RN / 4u; ++jg) { ... } }`).
  - Keep `int iacc[8][4]` strictly inside the `jg` loop body so ACO reuses the same 32 VGPRs for `jg=0` and `jg=1` instead of allocating 64!
  - Verify with `RADV_DEBUG=shaderstats` (or clean compilation) that `RN=8` compiles cleanly.

### 3. `engine/src/engine.rs`
- Allocate a scratch buffer `xq` in `Bufs` sized `NMAX * 8 * (2304 / 32) * 40` bytes (~23.6 MiB, or `NMAX * 8 * (1024 / 32) * 40` = 10.5 MiB — check max `K` of MoE `gemm_down` vs dense: dense `NMAX * 72 * 40 = 2.95 MiB`, MoE `gemm_down` `NMAX * 8 * (1152/32) * 40 = 11.8 MiB`, so `12 MiB` is plenty! Compute exact max `(NMAX * D.div_ceil(32)).max(NMAX * 8 * H_MOE.div_ceil(32)) * 40` or `NMAX * 8 * 72 * 40` = `23.6 MiB` safe upper bound).
- Add helper `pub fn x_quant(&self, rec: &mut Rec, x: u64, xq: u64, k: usize, ldx: usize, n_fixed: u32, xmul: u32, label: &'static str) -> Result<()>`:
  - Dispatches `x_quant` with `((k / 32).div_ceil(64) as u32, if n_fixed > 0 { n_fixed } else { (self.n * xmul as usize) as u32 }, 1)` and inserts a compute barrier (`rec.barrier()` — check how `engine.rs` inserts barriers between dispatches!).
- When `CHERRY_MMQ=1` (i.e. `mmq_on(t.fmt)`):
  - In `gemm()` (dense):
    - Wait: `q`, `k`, `v`, `gate` all read the SAME `x`! We can either call `x_quant` right inside `gemm()` (costs ~0.03 ms) OR cache the last `(x_addr, k)` quantized in `Rec` / call `x_quant` once per unique `x`! Even simpler: add a `gemm_xq` or just check if `x_quant` inside `gemm()` is fast — better yet, track `last_xq: Option<(u64, usize)>` on `Rec` (cleared on any barrier or just call `x_quant` explicitly at the call sites in `forward_layer` — wait: tracking in `Rec` could be stale if `x` buffer was overwritten in place! So call `x_quant` explicitly OR just call it in `gemm()` / `gemm_moe()` first, and measure its time with `AUX_PROF=1` tag `"x_quant"`!). Calling `x_quant` right before `gemm` / `gemm_moe` (tagged `"x_quant"`) is 100% bug-free (zero aliasing risk!) and lets `AUX_PROF=1` show its exact cost!
  - In `moe_dn()`:
    - When `CHERRY_MMQ=1` and `AUX_DN` is NOT set, default `tx` to `16` instead of `32` so `gemm_down` (`NVFP4`) automatically runs on `gemm_mmq`!
  - In `gemm_moe()`:
    - Allow `let mmq = mmq_on(t.fmt) && (tn == 64 || tn == 128) && tx == 16;`!
    - Pass `rn = tn / 16` (`4` for `tn=64`, `8` for `tn=128`) to `gemm_mmq`!
    - Note: for `gemm_gate_up` (`xdiv == 8`), `x` has `self.n` rows (`xmul = 1`); for `gemm_down` (`xdiv == 1`), `x` has `self.n * 8` rows (`xmul = 8`)!
    - Also allow `CHERRY_MMQ_NO_XQ=1` env var to toggle `XQ=0` for clean A/B comparison of `Q8_1` pre-quantization!

### 4. `engine/src/selftest.rs`
- Update `gemm_mmq` selftest to test the `XQ=1` path (running `x_quant` first, then `gemm_mmq` with `XQ=1`) on all 6 cases + add a 7th case: `IQ3_XXS` MoE `RAW=1` with `RN=8` (`TN=128`)!

## Verification Steps (in worker before finishing)
1. `glslc --target-env=vulkan1.3` + `spirv-val` on `x_quant.comp` and `gemm_mmq.comp`.
2. `cargo build --release` in workspace.
3. Run `selftest --device llvmpipe --filter gemm_mmq` and verify ALL 7 cases pass with `0` nonfinite and rel L2 `< 1.5e-2`.
4. Do NOT touch `inkling2-bespoke.service` or run full-model GPU benchmarks (Architect will run RX 6900 XT selftest + `AUX_PROF=1` A/B + `RADV_DEBUG=shaderstats`).
