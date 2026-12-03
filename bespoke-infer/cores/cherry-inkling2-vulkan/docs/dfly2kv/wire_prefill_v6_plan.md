# Plan: Wire Prefill Wave 6 (`pipe_w32` + `IQ3` on `v4+LUT` + Dense `TK=64` + `NVFP4` `packed-FP4`) into `engine.rs` & `selftest.rs`

## Context
Both repo shaders are already updated and passed 64/64 RX 6900 XT GPU differential runs (`0` bit-diffs, `128 VGPRs`, `8` subgroups/SIMD, `0` spills on both wave32 and wave64):
- `engine/shaders/gemm_mmq.comp`: v4 + 256-entry IQ3 sign-mask LUT (`128 VGPRs`).
- `engine/shaders/gemm_mmq_v5.comp`: packed `FP4_LO/HI[256]` + `TK=32`/`TK=64` via `constant_id=4` (`128 VGPRs`).
- `wave32` (`Gpu::pipe_w32`) beat `wave64` on EVERY single format (+0.9% to +6.1%), and keeping `IQ3_XXS` (`FMT=9`) on `gemm_mmq` (`v4+LUT`) beats `gemm_mmq_v5` by +14% (`964 ms` vs `1134 ms`).

## Files to Modify (ONLY `.rs` files — do NOT touch shader files or the service!)
1. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs`
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/selftest.rs`

## Exact Specification
1. **`engine/src/engine.rs`**:
   - Add toggle `fn mmq_w32() -> bool { std::env::var("CHERRY_MMQ_W64").is_err() }` (default ON when `self.g().supports_w32()`, opt-out `CHERRY_MMQ_W64=1` for clean wave32 vs wave64 A/B!).
   - Helper `fn mmq_pipe(&self, name: &str, spec: &[u32]) -> Result<vk::Pipeline>`: uses `self.g().pipe_w32(name, spec)` when `mmq_w32() && self.g().supports_w32()`, else `self.g().pipe(name, spec)`.
   - In `gemm_inner()` (dense `q`, `k`, `v`, `o`, `gate`):
     - When `mmq && mmq_v5()`: dispatch `self.mmq_pipe("gemm_mmq_v5", &[t.fmt, 0, 16, 8, tk, ks as u32, wskip(), 0, ko, xq as u32, 4])` where `tk = if t.k() % 64 == 0 && (t.k() / ks) % 64 == 0 { 64 } else { 32 }`! (All dense `K = 2304, 3072` are divisible by 64!)
     - When `mmq && !mmq_v5()`: dispatch `self.mmq_pipe("gemm_mmq", ...)`.
   - In `gemm_moe()` (`gemm_gate_up` `FMT=9` and `gemm_down` `FMT=11`):
     - **Route `FMT=9` (`IQ3_XXS`) to `"gemm_mmq"` (`v4+LUT`, `128 VGPRs`!)** instead of `gemm_mmq_v5` (`160 VGPRs`): `let v5 = mmq && mmq_v5() && t.fmt != 9;`!
     - Route `FMT=11` (`NVFP4`, `gemm_down`) to `"gemm_mmq_v5"` with `TK = 32` (`packed-FP4`, `RM=8, RN=tn/16`) via `self.mmq_pipe(...)`!
     - Route `FMT=9` (`IQ3_XXS`, `gemm_gate_up`) to `"gemm_mmq"` (`v4+LUT`, `TK=32`, `RAW=1`) via `self.mmq_pipe(...)`!
2. **`engine/src/selftest.rs`**:
   - Update `gemm_mmq_check` (`--filter gemm_mmq`) to also exercise `pipe_w32` + `TK=64` dense (`Q8_0`, `Q6_K`, `Q4_K`) + `v4+LUT` `IQ3_XXS` + `packed-FP4` `NVFP4` (`rel L2 <= 1.0e-2`, `0` nonfinite).

## Verification (in worker)
1. `cargo build --release --bin cherry-inkling2-vulkan`.
2. Run `selftest --device 03:00.0 --filter gemm_mmq` (all cases pass, `0` nonfinite).
3. Do NOT stop `inkling2-bespoke.service` or run full-model `forward` (Architect will run 4k/16k `AUX_PROF=1` A/B!).
