# Plan: Wire `gemm_mmq_v5.comp` into `engine.rs` & `selftest.rs` (Prefill Wave 5)

## Context
`engine/shaders/gemm_mmq_v5.comp` was just verified **16/16 bit-identical to `gemm_mmq.comp` v4** on the RX 6900 XT with **0 spilled VGPRs / 0 scratch** and massive speedups across every format:
- `Q6_K`: `1.25–1.31×`, `Q4_K`: `1.21–1.26×`, `Q8_0`: `1.20×`, `IQ3_XXS RAW=1 RM8 RN4`: `1.14–1.17×`, `NVFP4 RM8 RN4`: `1.08–1.09×`.

## Files to Modify (ONLY `.rs` files — do NOT touch other workers' shader files!)
1. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs`
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/selftest.rs`

## Exact Specification
1. Inspect the specialization constants at the top of `engine/shaders/gemm_mmq_v5.comp` (`0..9` identical to `gemm_mmq.comp`, plus `10: RM`).
2. In `engine.rs`:
   - Add toggle `fn mmq_v5() -> bool { std::env::var("CHERRY_NO_MMQ_V5").is_err() }` (ON by default when `CHERRY_MMQ=1`; `CHERRY_NO_MMQ_V5=1` falls back to `gemm_mmq` v4 for clean A/B!).
   - In `gemm_inner()` (dense `q`, `k`, `v`, `o`, `gate`):
     - When `mmq && mmq_v5()`: dispatch `"gemm_mmq_v5"` with **`RM = 4, RN = 8`** (`TM = 64, TN = 128`, 128 VGPRs / 8 subgroups/SIMD!) — spec `[t.fmt, 0, 16, 8, 32, ks as u32, wskip(), 0, ko, xq as u32, 4]`, grid `(t.rows().div_ceil(64), self.n.div_ceil(128))`!
     - (Note: check `split_k` / `KS` compatibility — same as v4!)
   - In `gemm_moe()` (`gemm_gate_up` `IQ3_XXS` and `gemm_down` `NVFP4`):
     - When `mmq && mmq_v5()`: dispatch `"gemm_mmq_v5"` with **`RM = 8, RN = tn/16`** (`TM = 128, TN = 64` for `tn=64`!) — spec `[t.fmt, 1, 16, rn, 32, 1, wskip(), mmq_raw, ko, xq as u32, 8]`! (Matches `moe_route`'s `128`-row item tiles identically!)
3. In `selftest.rs`:
   - Add `gemm_mmq_v5` coverage inside `--filter gemm_mmq` (testing dense `RM=4, RN=8` on `Q8_0`, `Q6_K`, `Q4_K` and MoE `RM=8, RN=4` on `IQ3_XXS RAW=1` and `NVFP4`), asserting `rel L2 <= 1.0e-2` and `0` nonfinite!

## Verification (in worker)
1. `cargo build --release --bin cherry-inkling2-vulkan`.
2. Run `selftest --device 03:00.0 --filter gemm_mmq` (do NOT stop `inkling2-bespoke.service` or run full-model `forward` — Architect will run 4k/16k `AUX_PROF=1` A/B!).
