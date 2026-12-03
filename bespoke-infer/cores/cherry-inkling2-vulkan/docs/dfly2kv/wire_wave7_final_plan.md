# Plan: Wave 7 Final Wiring — `attn_pf`/`attn_merge` `wave32` + `A256` `IQ3_XXS` (`+14.8%`) + `ctrl_down_ks8`/`ctrl_post_w4` (`1.38×/1.54×`)

## Context (All 4 Shaders Already Verified on RX 6900 XT!)
1. `attn_pf.comp` (`FP16=1`) on `pipe_w32`: **0 / 3,211,264 bit-diffs**, **`1.208×` @ 4k (`-61 ms`)** and **`1.188×` @ 16k (`-400 ms`)**!
2. `attn_merge.comp` on `pipe_w32`: 100% wave32-safe, drops VGPRs `72 -> 64`.
3. `gemm_mmq_v5.comp` `A256` (`FMT=9, RM=4, RN=4, RAW=0, TK=64`): **`80 VGPRs`, `12` subgroups/SIMD, `0` spills, `80/80` bit-exact**, **`+14.8%`** on ragged `IQ3_XXS` (`gemm_gate_up`!).
4. `ctrl_down_ks8.comp` + `ctrl_post_w4.comp`: **`32 VGPRs`, `0` spills, `relL2 = 3.4e-7`, bit-identical `n=1` vs `n=4`**, **`1.38×` on `n=1` (`-0.23 ms`)** and **`1.54×` on `n=4` (`-0.69 ms`)**!

## Files to Modify (ONLY `.rs` files — do NOT touch any shader files or the service!)
1. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs`
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/selftest.rs`

## Exact Specification

### 1. `attn_pf` (`FP16=1`) & `attn_merge` on `pipe_w32` (`engine.rs`)
- Where `attn_pf` is dispatched: if `attn_pf_f16() != 0 && self.g().supports_w32() && std::env::var("CHERRY_ATTN_PF_W64").is_err()`, use `self.g().pipe_w32("attn_pf", ...)`! Keep `FP16=0` on `self.g().pipe("attn_pf", ...)` (`wave64` is faster for `FP16=0`).
- Where `attn_merge` is dispatched: if `self.g().supports_w32() && std::env::var("CHERRY_ATTN_MERGE_W64").is_err()`, use `self.g().pipe_w32("attn_merge", ...)`.

### 2. `gemm_gate_up` (`IQ3_XXS`, `FMT=9`) `A256` (`RM=4, RN=4, RAW=0, TK=64`) (`engine.rs` & `selftest.rs`)
- Add toggle `fn mmq_a256() -> bool { std::env::var("CHERRY_NO_A256").is_err() }` (ON by default when `mmq_active() && mmq_v5()`).
- **CRITICAL GRID ALIGNMENT**: `A256` has `RM = 4, TX = 16 -> TM = 64` rows per WG (whereas `RM = 8, TX = 16 -> TM = 128`).
  - Check `moe_route` in `engine.rs` (where `row_tiles` is passed to `moe_route.comp` to populate `pitems[1] = gx_gu` for `dispatch_indirect`!):
  - When `mmq_active() && mmq_v5() && mmq_a256()` AND `gate_up` tensor has `fmt == 9` (`IQ3_XXS`) and `t.k() % 64 == 0`:
    - Pass `row_tiles = (2 * ff).div_ceil(64)` to `moe_route` (instead of `div_ceil(128)`!)!
    - In `gemm_moe()`: when `t.fmt == 9 && mmq && mmq_v5() && mmq_a256() && tn == 64 && tx == 16 && t.k() % 64 == 0`:
      dispatch `self.mmq_pipe("gemm_mmq_v5", &[9, 1, 16, 4, 64, 1, wskip(), 0, ko, xq as u32, 4])` (`RM=4, RN=4, TK=64, RAW=0`)!
    - Keep `CHERRY_NO_A256=1` falling back cleanly to `gemm_mmq` (`v4+LUT`, `RM=8`, `row_tiles = div_ceil(128)`) for exact A/B!
- Add an `A256` `IQ3_XXS` case (`RM=4, RN=4, RAW=0, TK=64`, grid `rows/64`) to `selftest.rs --filter gemm_mmq`!

### 3. `ctrl_down_ks8.comp` + `ctrl_post_w4.comp` (`engine.rs` & `selftest.rs`)
- Read the exact header & push-constant layout of `engine/shaders/ctrl_down_ks8.comp` (128 B, spec `[NB]`, grid `(rows, 8, 3)`) and `engine/shaders/ctrl_post_w4.comp` (164 B, grid `(D/16, n, 3)`).
- Add toggle `fn ctrl_ks8_on() -> bool { std::env::var("CHERRY_NO_CTRL_KS8").is_err() }` (ON by default for `1 <= k.n <= 16` when the 3-control packed conditions hold: 3 controls, F32 weights, identical geometry, `k.n <= 16`!).
- Grow `Ctl::cgate` allocation in `Bufs` (check `Ctl::new` in `engine.rs`) from `NMAX * 64` to `NMAX.max(16) * 64 * 8`? Note: `cgate` only needs `16 * 64 * 8 * 4 = 32 KiB` per control (`96 KiB` total for 3 controls — tiny! Or `NMAX * 64 * 4 = 256 KiB` ALREADY fits `16 * 64 * 8 * 4 = 32 KiB` because `16 * 8 = 128 <= NMAX = 1024`!! Check `Ctl::new` — `cgate` is ALREADY `NMAX * 64 * 4 = 256 KiB`, which is **8× larger** than `16 * 64 * 8 * 4 = 32 KiB`, so ZERO extra VRAM needed if `n <= 16`!! Still `ensure!` the byte size!).
- At the 3-control `controls()` call site: when `ctrl_ks8_on() && 1 <= k.n <= 16` and the 3 controls are eligible (3 items, F32, same `rows`/`k`), dispatch `ctrl_down_ks8` (spec `[NB]`, grid `(rows, 8, 3)`) then `ctrl_post_w4` (grid `(D/16, k.n, 3)`), keeping `CHERRY_NO_CTRL_KS8=1` falling back to the original path for clean A/B!
- Add `--filter ctrl_ks8` selftest in `selftest.rs` verifying `ctrl_down_ks8 + ctrl_post_w4` vs baseline `mmv + ctrl_post` on `n=1` and `n=4` (`rel L2 < 1e-5`, `0` NaNs, AND **bit-identical `n=1` vs `n=4`**!).

## Verification (in worker)
1. `cargo build --release --bin cherry-inkling2-vulkan`.
2. Run `selftest --device 03:00.0 --filter gemm_mmq` AND `selftest --device 03:00.0 --filter ctrl_ks8` AND `selftest --device 03:00.0 --filter kv` (all pass, 0 nonfinite / 0 mismatches!).
3. Do NOT stop `inkling2-bespoke.service` or run full-model `forward`/`bench-depth` (Architect will run full A/B + KL + `spec-check`!).
