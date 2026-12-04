# Plan: Prefill Wave 4 — `gemm_mmq` v4 (`RAW=1` Double-Buffered + Hoisted `x_quant` + `NVFP4` LUT) & `attn_pf` v2 (FP16 LDS Trim)

## Context & Verified Numbers (RX 6900 XT, 4,096 tok, `chunk=1024`)
- Baseline `gemm2`: `4.58s` (`894 tok/s`)
- Current `gemm_mmq` v3.1 + `attn_pf` FA2: **`2.88s` (`1,422 tok/s`, +59%!)**, `KL = 3.21e-4`
- With `CHERRY_ATTN_PF_F16=1`: `attn_pf` dropped `480 -> 427 -> 353 ms` (`KL = 2.91e-4`, `top1_match=1`), even while `Ks`/`Vs` (FP32) were still allocated alongside `Ks16`/`Vs16` (`35 KiB` LDS = 1 WG/CU!).
- Bug found in `engine.rs:105`: `mmq_xq()` was inverted (missing `!`), so default ran `XQ=0`, while `CHERRY_MMQ_NO_XQ=1` actually enabled `XQ=1` and sped up every GEMM (`gemm_gate_up` `995 -> 971 ms`, `gemm_down` `437 -> 430 ms`, `q` `160 -> 154 ms`, `o` `119 -> 111 ms`, `k`/`v` `57/52 -> 53/48 ms`), at the cost of `1,392` serialized `x_quant` dispatches inside `L1071`.

## Files to Modify (in `/home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan`)
1. `engine/src/engine.rs`
2. `engine/shaders/gemm_mmq.comp`
3. `engine/shaders/attn_pf.comp`

## Exact Specification

### 1. `engine/src/engine.rs` — Fix `mmq_xq()` & Hoist `x_quant` out of `L1071`
- Fix line 105:
  ```rust
  fn mmq_xq() -> bool {
      !std::env::var("CHERRY_MMQ_NO_XQ").is_ok_and(|v| v != "0")
  }
  ```
- Inspect the `L1071` group in `engine.rs` (around lines 2065-2090 where `q`, `rel`, `gate`, `sink`, `k`, `v`, `kdyn`, `vdyn` are dispatched inside `rec.group_begin()`..`rec.group_end()`).
- Add a clean helper `gemm_prexq(&self, rec: &mut Rec, t: &Tensor, x: u64, xq: u64, y: u64, label: &'static str)` (or a `prequantized: bool` parameter on an internal `gemm_inner`) so:
  - Before `rec.group_begin()` for `L1071`, if `mmq_active() && mmq_xq()`, call `self.x_quant(rec, norm_x, self.c.bufs.xq.addr, D, D, 0, 1, "x_quant")?;` ONCE!
  - Inside the `L1071` group, `q`, `k`, `v`, `gate` (any dense `gemm` reading `norm_x`) use `gemm_prexq` which skips `x_quant` and emits ZERO extra barriers inside the group — restoring full parallel execution of `q`, `k`, `v`, `gate`, `rel`, `sink`, `kdyn`, `vdyn`!
  - All other dense `gemm` calls (like `o`) and `gemm_moe` calls continue calling `x_quant` right before their dispatch as before.
  - Double-check: inside `L1071`, `rel`, `sink`, `kdyn`, `vdyn` may use `gemm2` (non-MMQ formats or small rows) — they read `norm_x` (f32), while `q`/`k`/`v`/`gate` read `bufs.xq` (Q8_1), both read-only and disjoint! Zero hazard!

### 2. `engine/shaders/gemm_mmq.comp` (v4) — Double-Buffered `RAW=1` + Trimmed LDS + `NVFP4` Shared LUT
- Trim unused shared memory arrays by format so LDS stays <= 28 KiB even with `BUF = 2u` and `RAW = 1u`:
  - `const uint BUF = (RAW != 0u && RN > 4u) ? 1u : 2u;`  // Double-buffered for ALL RN=4 (including IQ3_XXS RAW=1!) and all RAW=0!
  - `shared float Ws[BUF][HALF_SCALE ? 2u : 1u][TM];`
  - `shared float Wm[FMT == FMT_Q4_K ? BUF : 1u][FMT == FMT_Q4_K ? TM : 1u];`
  - `shared float Xsum[FMT == FMT_Q4_K ? BUF : 1u][FMT == FMT_Q4_K ? TN : 1u];`
  - Guard writes/reads of `Wm` and `Xsum` with `if (FMT == FMT_Q4_K)` and index `Ws[b][HALF_SCALE ? h : 0u][r]` (for `!HALF_SCALE`, only `h == 0u` needs to write `Ws[b][0u][r] = wsc;`!).
  - Check `IQ3_XXS` `RAW=1` `RN=4` `BUF=2` LDS:
    - `Wi`: `2 * 8 * 128 * 4 = 8192 B`
    - `Xi`: `2 * 8 * 64 * 4 = 4096 B`
    - `Ws`: `2 * 1 * 128 * 4 = 1024 B`
    - `Xs`: `2 * 64 * 4 = 512 B`
    - `WT`: `384 * 4 = 1536 B`
    - `RW`: `128 * 25 * 4 = 12800 B`
    - `RMIS`: `128 * 4 = 512 B`
    - Total = **`28,672 B` (28.0 KiB <= 32 KiB -> 2 WGs/CU = 8 waves/CU!)**
- Update the `RAW != 0u` main K-loop when `BUF == 2u`:
  - Before K-loop: load `WT`, `raw_load(kb >> 8u)`, write `rpre -> RW`, `rmis -> RMIS`, `barrier()`, then `stage(kb, 0u); barrier();`!
  - Inside `for (uint k0 = kb; k0 < kb + kspan; k0 += TK)`:
    - `uint step = (k0 - kb) / TK; uint b = step & 1u, nb = b ^ 1u;`
    - If `(k0 & 255u) == 0u && (k0 + 256u < kb + kspan)`: `raw_load((k0 + 256u) >> 8u);` (prefetches next superblock into `rpre`!).
    - If `k0 + TK < kb + kspan`:
      - If `(k0 & 255u) != 224u`: `stage(k0 + TK, nb);` (stages next 32-K block from current `RW` into `nb`, overlapping with `dots(b)`!).
    - Run `dots(b)`!
    - `barrier();` (retires `b` and publishes `nb` — ONLY **1 barrier per 32 K values** for 7 out of 8 steps!).
    - If `(k0 & 255u) == 224u && (k0 + TK < kb + kspan)`:
      - Commit `rpre -> RW`, `rmis -> RMIS`, `barrier();`
      - `stage(k0 + TK, nb); barrier();` (once per 256 K values!).
  - Notice: at the 256-K boundary (`(k0 & 255u) == 224u`), `RW` is safely overwritten AFTER all 8 `stage()` calls of the current superblock have finished, and `stage(k0 + TK, nb)` reads the new `RW` before the next iteration's `dots(nb)`!
  - Keep the `BUF == 1u` path for `RAW != 0u && RN > 4u` (for the `RN=8` selftest case).
- **`NVFP4` shared LUT**:
  - Add `shared int FP4_LUT[FMT == FMT_NVFP4 ? 16u : 1u];`
  - At WG start when `FMT == FMT_NVFP4`: if `t < 16u`, initialize `FP4_LUT[t]` to `{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 }[t]`, then `barrier()`.
  - Use `FP4_LUT[nib]` in `stage()` for `FMT_NVFP4` (zero branches!).

### 3. `engine/shaders/attn_pf.comp` (v2) — Trim Unused FP32 `Ks`/`Vs` When `FP16 != 0u`
- Change lines 28-29:
  ```glsl
  shared vec4 Ks[FP16 == 0u ? KB : 1u][FP16 == 0u ? 36u : 1u];
  shared vec4 Vs[FP16 == 0u ? KB : 1u][FP16 == 0u ? 36u : 1u];
  ```
- Change lines 184-192 so we only write to `Ks`/`Vs` when `FP16 == 0u` and only to `Ks16`/`Vs16` when `FP16 != 0u`!
- Also guard `f16vec4 q16[8]` initialization with `if (FP16 != 0u)` (clean dead-code elimination).
- This cuts `FP16=1` `attn_pf` LDS from ~35 KiB (1 WG/CU) to ~16.5 KiB (3 WGs/CU!).

## Verification Steps (in worker before finishing)
1. `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val` on `gemm_mmq.comp` and `attn_pf.comp`.
2. `cargo build --release --bin cherry-inkling2-vulkan`.
3. Run `selftest --device llvmpipe --filter gemm_mmq` (all 7 cases pass, 0 nonfinite, rel L2 <= 1.0e-2).
4. Run `selftest --device 03:00.0 --filter kv` with both default (`CHERRY_ATTN_PF_F16=0`) and `CHERRY_ATTN_PF_F16=1` (all `attn_pf` cases pass, 0 mismatches).
5. Do NOT touch `inkling2-bespoke.service` or run full-model `AUX_PROF` benchmarks (Architect will run those!).
