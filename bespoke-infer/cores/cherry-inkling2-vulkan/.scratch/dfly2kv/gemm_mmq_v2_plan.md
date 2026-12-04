# Plan: `gemm_mmq` v2 — High-Throughput `v_dot4_i32_i8` Prefill GEMM (`gfx1030`)

## Context & Diagnosis from Attempt 1
Attempt 1 of `engine/shaders/gemm_mmq.comp` passed GPU selftest on all 4 formats (`Q8_0`, `Q6_K`, `Q4_K`, `IQ3_XXS`, rel L2 `3.7e-3..9.5e-3`, 0 NaNs, full-model logit KL `6.49e-3`, `top1_match=1`), and already beat `gemm2` on `q` (`333 ms` vs `341 ms`) and `gate` (`302 ms` vs `309 ms`).
However, `gemm_gate_up` was `1984 ms` vs `gemm2`'s `1692 ms`, and `o`/`k`/`v` regressed slightly, because Attempt 1 had 5 clear bottlenecks:
1. Dense `gemm()` dispatched `RN=4` (`TM=128 x TN=64`) instead of `gemm2`'s `RN=8` (`TM=128 x TN=128`) -> 2x more weight loads & dequant.
2. `stage()` used uncoalesced byte-by-byte global loads (`b8`/`I8`) and `pack4()` instead of 32-bit loads, and `IQ3_XXS` lacked `RAW` superblock staging + shared `WT` LUT (8x redundant global reads per 256-value superblock).
3. `Wi`/`Xi` were `[2][TM][9]` (row-major), forcing 12 scalar `ds_read_b32` per `k4` step instead of transposed `Wi[BUF][8][TM]` / `Xi[BUF][8][TN]` enabling `ds_read_b128` (4x fewer LDS reads, 0 bank conflicts).
4. The inner loop split `h = 0..1` for ALL formats instead of only 16-element-scale formats (`Q6_K`, `NVFP4`), doubling `float(iacc) * Ws * Xs` flushes, and did not preload `Ws`/`Xs` into registers.
5. `NVFP4` (`fmt=11`, `gemm_down`, 816 ms = 20% of prefill) was not yet supported — even though `2 * E2M1` is exact signed `i8` (`[-12, 12]`).

## Files to Modify (in `/home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan`)
1. `engine/shaders/gemm_mmq.comp`
2. `engine/src/engine.rs`
3. `engine/src/selftest.rs`

## Exact Implementation Specification

### 1. `engine/shaders/gemm_mmq.comp`
Specialization constants (keep existing IDs compatible and add `RAW` and `KO`):
- `constant_id = 0`: `FMT` (`2`=Q8_0, `3`=Q4_K, `5`=Q6_K, `9`=IQ3_XXS, `11`=NVFP4)
- `constant_id = 1`: `MOE` (0=dense, 1=grouped)
- `constant_id = 2`: `TX` (`16`)
- `constant_id = 3`: `RN` (`8` for dense `TN=128`, `4` for MoE `TN=64`)
- `constant_id = 4`: `TK` (`32`)
- `constant_id = 5`: `KS` (split-K, default `1`)
- `constant_id = 6`: `WSKIP` (`1`)
- `constant_id = 7`: `RAW` (`1` for `IQ3_XXS` superblock staging in LDS, `0` otherwise)
- `constant_id = 8`: `KO` (`0`=normal, `1`=skip weight/x decode math, `2`=skip dot loop)

Derived constants:
- `RM = 8u`, `TY = 256u / TX` (`16`), `TM = RM * TX` (`128`), `TN = RN * TY` (`128` or `64`).
- `HALF_SCALE = (FMT == FMT_Q6_K) || (FMT == FMT_NVFP4)` (formats with 2 scales per 32 elements; `Q8_0`, `Q4_K`, `IQ3_XXS` have 1 scale per 32 elements!).
- `BUF = (RAW != 0u) ? 1u : 2u` (single-buffered `Wi`/`Xi` when `RAW=1` so total LDS stays ~22.5 KiB for 2 WGs/CU; double-buffered when `RAW=0`, LDS = ~21.5 KiB for `128x128` or ~15.5 KiB for `128x64` -> 2+ WGs/CU).

Shared memory layout (transposed for `ds_read_b128`, zero bank conflicts):
- `shared int   Wi[BUF][8][TM];`   // `k4` in `0..7`, `r` in `0..TM-1`
- `shared float Ws[BUF][2][TM];`   // `h` in `0..1` (only `h=0` used when `!HALF_SCALE`), `r` in `0..TM-1`
- `shared float Wm[BUF][TM];`      // Q4_K min term `-dmin*m`
- `shared int   Xi[BUF][8][TN];`   // `k4` in `0..7`, `tok` in `0..TN-1`
- `shared float Xs[BUF][TN];`
- `shared float Xsum[BUF][TN];`
- For `FMT == FMT_IQ3_XXS` (`RAW != 0u`):
  - `shared uint WT[256u + 128u];` (loaded once at WG start: `0..255` = `T_IQ3XXS`, `256..383` = `T_KSIGNS`, just like `gemm2.comp`)
  - `const uint SBB = 98u;`
  - `const uint RWW = ((SBB + 2u + 3u) / 4u) | 1u;` (`27u`)
  - `shared uint RW[RAW != 0u ? TM * RWW : 1u];`
  - `shared uint RMIS[RAW != 0u ? TM : 1u];`
  - Copy the exact proven `rb8`, `rb16`, `rb32`, and `raw_load(sb)` helpers from `gemm2.comp` (remember `dq_u16` is in `dq16.glsl` or inline `uint(U16(a).v[0])` — do not rely on `dq16.glsl` if not needed; `b16(a)` is already in `dq.glsl`!).

Fast weight staging per format (in `stage(k0, b)`):
- Remember `t = gl_LocalInvocationID.x`, `r = t & (TM - 1u)`, `h = t / TM` (`0` = values `0..15`, `1` = values `16..31`), `kb = k0 >> 5`.
- Each thread produces `int wp[4]` (4 packed `int`s = 16 `i8` weights) and writes `Wi[b][4u * h + k4][r] = wp[k4]`, `Ws[b][h][r] = wsc`, and if `h == 0u` `Wm[b][r] = wmn`.
- **`FMT_Q8_0` (`fmt=2`)**:
  - `uint64_t blk = row + uint64_t(kb) * 34u;`
  - `wsc = f16_at(blk);`
  - `uint64_t q = blk + 2u + 16u * h;` (note: 2-byte aligned, NOT always 4-byte aligned because 34 is 2 mod 4!).
  - Use `b32h(q + 4u * k4)` for `k4 = 0..3` -> `wp[k4] = int(b32h(q + 4u * k4));` (ZERO byte loads, ZERO `pack4`!).
- **`FMT_Q4_K` (`fmt=3`)**:
  - `uint g4 = (kb >> 1) & 3u, hi = kb & 1u;`
  - `uint64_t blk = row + uint64_t(kb >> 3) * 144u;` (144 is divisible by 4, so `blk + 16 + 32*g4 + 16*h` is 4-byte aligned!).
  - `float d = f16_at(blk), dmin = f16_at(blk + 2u);`
  - `float sc, mn; scale_min_k4(2u * g4 + hi, blk + 4u, sc, mn);`
  - `wsc = d * sc; wmn = -dmin * mn;`
  - `uint64_t q = blk + 16u + 32u * g4 + 16u * h;`
  - `uint sh = 4u * hi;`
  - For `k4 = 0..3`: `uint w32 = U32(q + 4u * k4).v[0]; wp[k4] = int((w32 >> sh) & 0x0F0F0F0Fu);` (4x fewer loads, ZERO `pack4`!).
- **`FMT_Q6_K` (`fmt=5`)**:
  - `uint g6 = kb & 7u; uint n = g6 >> 2u, quarter = g6 & 3u;`
  - `uint64_t blk = row + uint64_t(kb >> 3) * 210u;` (2-byte aligned).
  - `float d = f16_at(blk + 208u);`
  - `wsc = d * float(I8(blk + 192u + 8u * n + 2u * quarter + h).v[0]);`
  - `uint64_t ql = blk + 64u * n + ((quarter & 1u) != 0u ? 32u : 0u) + 16u * h;`
  - `uint64_t qh = blk + 128u + 32u * n + 16u * h;`
  - `uint shl = quarter >= 2u ? 4u : 0u, hish = 2u * quarter;`
  - For `k4 = 0..3`: load `uint lo32 = b32h(ql + 4u * k4); uint hi32 = b32h(qh + 4u * k4);`
    Extract 4 bytes from `lo32`/`hi32`, combine `(((lo >> shl) & 15u) | (((hi >> hish) & 3u) << 4)) - 32`, and pack into `wp[k4]`.
    (Can even do byte-parallel: `uint q0 = (lo32 >> shl) & 0x0F0F0F0Fu; uint q1 = ((hi32 >> hish) & 0x03030303u) << 4u; uint q = (q0 | q1);` and subtract 32 per byte without borrow! Wait: subtracting `0x20202020u` from bytes in `0..63` CAN borrow when a byte is `< 32`! Instead, `(q ^ 0x20202020u)`? No, `q - 32` in two's complement mod 256 is: for `0..31` it's `224..255` (`0xE0..0xFF`), for `32..63` it's `0..31` (`0x00..0x1F`)! Notice: `((q + 0xE0E0E0E0u) ...)` would carry on `>= 32`, whereas `uint mask = (q & 0x20202020u);` -> if bit 5 is 1 (`32..63`), result is `q & 0x1F`; if bit 5 is 0 (`0..31`), result is `q | 0xE0`! Check: for `q=0`: `0xE0 = -32`; `q=31`: `0xFF = -1`; `q=32`: `0x00 = 0`; `q=63`: `0x1F = +31`!
    Let's verify that formula:
    `uint is_neg = ((q & 0x20202020u) ^ 0x20202020u);` // 0x20 where q < 32, 0x00 where q >= 32
    `uint sign_ext = (is_neg << 2u) | (is_neg << 1u) | is_neg;` // 0xE0 where q < 32, 0x00 where q >= 32
    `wp[k4] = int((q & 0x1F1F1F1Fu) | sign_ext);`
    CHECK ALL BOUNDARY VALUES:
    - `q = 0 (0x00)`: `is_neg = 0x20`, `sign_ext = 0x80|0x40|0x20 = 0xE0`, result = `0xE0` = `-32`!
    - `q = 31 (0x1F)`: `is_neg = 0x20`, `sign_ext = 0xE0`, result = `0x1F | 0xE0 = 0xFF` = `-1`!
    - `q = 32 (0x20)`: `is_neg = 0x00`, `sign_ext = 0x00`, result = `0x00` = `0`!
    - `q = 63 (0x3F)`: `is_neg = 0x00`, `sign_ext = 0x00`, result = `0x1F` = `+31`!
    EXACT! Zero branches, zero borrows, zero `pack4`!)
- **`FMT_IQ3_XXS` (`fmt=9`)**:
  - When `RAW != 0u`: read from `RW`/`RMIS` and `WT`!
    - `uint o = RMIS[r]; uint ib = kb & 7u;`
    - `float d = unpackHalf2x16(rb16(r, o)).x;`
    - `uint aux = rb32(r, o + 66u + 4u * ib);`
    - `wsc = d * (0.5 + float(aux >> 28)) * 0.5;`
    - For `l2 = 0..1`:
      - `uint l = 2u * h + l2;`
      - `uint qq = rb16(r, o + 2u + 8u * ib + 2u * l);`
      - `uint signs = WT[256u + ((aux >> (7u * l)) & 127u)];`
      - `uint w1 = WT[qq & 255u]; uint w2 = WT[qq >> 8u];`
      - Apply 4-bit sign negation to `w1` (using `signs & 15u`) and `w2` (using `(signs >> 4u) & 15u`):
        Helper `int apply_signs4(uint w, uint s4)`:
        ```glsl
        uint m = ((s4 & 1u) != 0u ? 0x000000FFu : 0u)
               | ((s4 & 2u) != 0u ? 0x0000FF00u : 0u)
               | ((s4 & 4u) != 0u ? 0x00FF0000u : 0u)
               | ((s4 & 8u) != 0u ? 0xFF000000u : 0u);
        // Exact for IQ3_XXS because every grid byte is strictly in [1, 63], so (~g)+1 never carries!
        return int((w ^ m) + (m & 0x01010101u));
        ```
      - `wp[2u * l2] = apply_signs4(w1, signs & 15u);`
      - `wp[2u * l2 + 1u] = apply_signs4(w2, (signs >> 4u) & 15u);`
  - When `RAW == 0u`: same `apply_signs4`, reading `blk` from global memory and `WT` from shared memory.
- **`FMT_NVFP4` (`fmt=11`)**:
  - `uint64_t blk = row + uint64_t(kb >> 1) * 36u;` (36 is divisible by 4 -> 4-byte aligned!).
  - `uint s = (kb & 1u) * 2u + h;` (sub-block `0..3` of the 64-element block).
  - `wsc = ue4m3(b8(blk + s)) * 0.5;`
  - `uint64_t q = blk + 4u + uint64_t(s) * 8u;` (4-byte aligned!).
  - `uint q0 = U32(q).v[0], q1 = U32(q + 4u).v[0];`
  - Values `0..7` are low nibbles of `q0` (bytes 0..3) and `q1` (bytes 4..7); values `8..15` are high nibbles of `q0` and `q1` (check `dq.glsl:93-95`: `sh = (u & 1u) * 4u` where `u` is 8-element unit, so `0..7` = low nibbles, `8..15` = high nibbles!).
  - Helper `int fp4_2x(uint nib)`: maps 4-bit E2M1 nibble to exact `2 * E2M1` signed int:
    `const int FP4_2X[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };`
    (Or branchless bit-ops to avoid scratch array: `int mag = int(nib & 7u); int v = mag <= 4 ? mag : (mag == 5 ? 6 : (mag == 6 ? 8 : 12)); return (nib & 8u) != 0u ? -v : v;` — 100% pure VALU, zero scratch/LDS!)
  - Pack `wp[0]` from low nibbles of `q0`, `wp[1]` from low nibbles of `q1`, `wp[2]` from high nibbles of `q0`, `wp[3]` from high nibbles of `q1`.

Activation staging `stage_x(k0, b)`:
- Supports both `TN = 64` (`RN = 4`, 1 pass of 64 tokens using 256 threads = 4 lanes/token) and `TN = 128` (`RN = 8`, 2 passes of 64 tokens: `for (uint pass = 0u; pass < TN / 64u; ++pass)`).
- Precompute `xr` / `ok` for `pass = 0..TN/64-1` ONCE before the K loop (just like `gemm2.comp:153-160`!) so we don't re-read `p.list` every 32 K values!
- Remove `isnan(v[j]) || isinf(v[j])` check (activations are finite; keeps inner loop clean).
- Write transposed: `Xi[b][2u * part][tok] = ...; Xi[b][2u * part + 1u][tok] = ...; Xs[b][tok] = dx; Xsum[b][tok] = ok ? sum : 0.0;`.

Main K loop & Dot Product:
- When `RAW != 0u` (`BUF == 1`):
  - Before K loop: load `WT` into shared memory, call `raw_load(kb >> 8u)`, store `rpre` -> `RW` and `rmis` -> `RMIS`, `barrier()`.
  - Inside `for (uint k0 = kb; k0 < kb + kspan; k0 += TK)`:
    - `stage(k0, 0u);`
    - `barrier();`
    - If `(k0 & 255u) == 0u && (k0 + 256u < kb + kspan)`: call `raw_load((k0 + 256u) >> 8u);` (prefetches next superblock into `rpre[]` registers while we run the 8 `TK=32` dot steps!).
    - Run dot loop reading `Wi[0]`/`Xi[0]` (guarded by `WSKIP == 0u || wave_tok0 < g_n_tok`, skipped if `KO == 2u`).
    - `barrier();`
    - If `(k0 & 255u) == 224u && (k0 + 32u < kb + kspan)`: store `rpre` -> `RW` and `rmis` -> `RMIS`, `barrier();`!
- When `RAW == 0u` (`BUF == 2`):
  - Double-buffered ping-pong `b = ((k0 - kb) / TK) & 1u`, `nb = b ^ 1u`:
    - `stage(kb, 0u); barrier();`
    - Inside K loop:
      - Run dot loop on buffer `b` AND/OR stage `nb`? Wait: on RDNA2, staging `nb` BEFORE dots of `b` lets global loads issue before ALU, OR staging `nb` AFTER dots avoids inflating VGPRs during dots. Keep `stage(k0 + TK, nb)` AFTER dots? Wait: if `stage(k0 + TK, nb)` is before dots, `b` and `nb` are independent so compiler can overlap loads with dots, EXCEPT `stage()` has local arrays that stay dead after `stage()`. Either way `barrier()` at end of loop retires `b` and publishes `nb` with only **1 barrier per 32 K values**!
- Inner dot loop (with `RN = 4` or `RN = 8`, keeping VGPRs low!):
  - Row indices for this thread: `uint rbase0 = tx * 4u, rbase1 = 4u * TX + tx * 4u;` (rows `rbase0 + 0..3` and `rbase1 + 0..3` are 4-contiguous for `ds_read_b128`!).
  - Token loop in chunks of 4: `[[unroll]] for (uint jg = 0u; jg < RN / 4u; ++jg)`:
    - `uint tbase = jg * 4u * TY + ty * 4u;` (tokens `tbase + 0..3` are 4-contiguous for `ds_read_b128`!).
    - Preload `float xs[4]`: `for (uint j = 0u; j < 4u; ++j) xs[j] = Xs[b][tbase + j];`
    - If `!HALF_SCALE` (`Q8_0`, `Q4_K`, `IQ3_XXS`):
      - `int iacc[8][4];` initialized to 0.
      - `[[unroll]] for (uint k4 = 0u; k4 < 8u; ++k4)`:
        - Load `wv[0..3]` from `Wi[b][k4][rbase0 + 0..3]` and `wv[4..7]` from `Wi[b][k4][rbase1 + 0..3]`.
        - Load `xv[0..3]` from `Xi[b][k4][tbase + 0..3]`.
        - `for (i=0..7) for (j=0..3) iacc[i][j] += dotPacked4x8EXT(wv[i], xv[j]);`
      - Preload `float ws[8]` from `Ws[b][0][rbase0+0..3]` and `Ws[b][0][rbase1+0..3]`.
      - `for (i=0..7) for (j=0..3) acc[i][4u*jg + j] += float(iacc[i][j]) * (ws[i] * xs[j]);`
      - If `FMT == FMT_Q4_K`: preload `wm[8]` and `xsum[4]` and add `wm[i] * xsum[j]`.
    - Else (`HALF_SCALE`: `Q6_K`, `NVFP4`):
      - `[[unroll]] for (uint h = 0u; h < 2u; ++h)`:
        - `int iacc[8][4];` initialized to 0.
        - `[[unroll]] for (uint k4 = 0u; k4 < 4u; ++k4)`: load `wv[8]`, `xv[4]`, accumulate `dotPacked4x8EXT`.
        - Preload `float ws[8]` from `Ws[b][h][rbase0..]` / `Ws[b][h][rbase1..]`.
        - `for (i=0..7) for (j=0..3) acc[i][4u*jg + j] += float(iacc[i][j]) * (ws[i] * xs[j]);`
- Output writeback:
  - Matches the `tbase = jg * 4u * TY + ty * 4u` and `rbase0`/`rbase1` indexing!
  - Note: double-check `wave_tok0` for `RN=8`: `ty = t / TX`, `tbase` for `jg=0` is `ty * 4u`, which is always `<` `jg=1` (`4*TY + ty*4u`), so `wave_tok0 = subgroupBroadcastFirst(((t & ~63u) / TX) * 4u)` is STILL the minimum token of the wave!

### 2. `engine/src/engine.rs`
- Update `mmq_fmt(fmt: u32) -> bool`: `matches!(fmt, 2 | 3 | 5 | 9 | 11)` (adds `NVFP4`).
- In `gemm()` (dense):
  - Dispatch `gemm_mmq` with `RN = 8` (`&[t.fmt, 0, 16, 8, 32, ks as u32, wskip(), 0, ko]`) and grid `(t.rows().div_ceil(128), self.n.div_ceil(128))` — matching `gemm2`'s `128x128` tile!
  - Read `AUX_GEMM_KO` for `ko` (default 0).
- In `gemm_moe()`:
  - Check `let mmq = mmq_on(t.fmt) && tn == 64 && tx == 16;` (both `gemm_gate_up` `IQ3_XXS` and `gemm_down` `NVFP4` use `tn == 64 && tx == 16`!).
  - Set `let mmq_raw = (t.fmt == 9 && std::env::var("AUX_NO_RAW").is_err()) as u32;`
  - Dispatch `gemm_mmq` with `&[t.fmt, 1, 16, 4, 32, 1, wskip(), mmq_raw, ko]`.

### 3. `engine/src/selftest.rs`
- Update `gemm_mmq` selftest pipeline constants to pass the 9 specialization constants (including `RAW` and `KO=0`), and test:
  - `FMT_Q8_0` (`fmt=2`, dense, `RN=8`)
  - `FMT_Q6_K` (`fmt=5`, dense, `RN=8`)
  - `FMT_Q4_K` (`fmt=3`, dense, `RN=8`)
  - `FMT_IQ3_XXS` (`fmt=9`, MoE, `RN=4`, `RAW=1`)
  - `FMT_NVFP4` (`fmt=11`, MoE, `RN=4`, `RAW=0`) — tensor `blk.10.ffn_down_exps.weight` (check exact tensor name in model if needed; `blk.10.ffn_down_exps.weight` or `blk.1.ffn_down_exps.weight`).

## Verification Steps (to run inside worker before finishing)
1. Compile `gemm_mmq.comp` with `glslc --target-env=vulkan1.3` and validate with `spirv-val`.
2. Build release binary: `cargo build --release` in `bespoke-infer/cores/cherry-inkling2-vulkan/engine`.
3. Do NOT stop `inkling2-bespoke.service` or run full-model GPU benchmarks inside the worker — the Architect will run the GPU selftest + full-model `AUX_PROF=1` A/B benchmark after reviewing the diff!
