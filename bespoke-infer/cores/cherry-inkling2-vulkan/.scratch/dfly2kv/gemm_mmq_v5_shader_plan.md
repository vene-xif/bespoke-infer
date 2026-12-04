# Plan: `gemm_mmq_v5.comp` — Coalesced Staging + Packed `FP4_LO/HI[256]` + `RM` Spec Const (`RM=4, RN=8`) + k4 Prefetch

## Strict File Ownership (DO NOT EDIT ANY `.rs` FILES OR `gemm_mmq.comp`!)
- Create ONLY: `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/gemm_mmq_v5.comp` (plus throwaway test in `/tmp/`).
- Other workers are concurrently editing `engine.rs`, `selftest.rs`, `mmv6_moe_dedup.comp`, and `mmv6_ksplit.comp`. Do NOT touch any `.rs` files or `gemm_mmq.comp`.

## Objective
Implement P1 + P2 from your own `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gemm-mmq-v5-isa-analysis.md` into a clean new shader `gemm_mmq_v5.comp` (exact same push-constant layout as `gemm_mmq.comp` so it is a drop-in swap once verified!):
1. **P1 (Coalesced Staging + Packed `FP4_LO[256]`/`FP4_HI[256]` Tables)**:
   - Add `shared int FP4_LO[FMT == FMT_NVFP4 ? 256u : 1u]` and `FP4_HI[FMT == FMT_NVFP4 ? 256u : 1u]` (2 KiB total LDS, initialized once by all 256 threads at WG start: `t` in `0..255` -> low/high nibble pairs packed as 2 signed `i8`s, or 1 byte -> 2 packed `i8`s in low 16 bits so 2 bytes combine with 1 shift+OR instead of 16 LUT reads!).
   - Coalesced global-load ownership in `stage()` for `Q8_0`, `Q4_K`, `Q6_K`, `NVFP4` per §9/§12 P1 of your report.
2. **P2 (`RM` Specialization Constant + `RM=4, RN=8` Low-VGPR Wide Tile + k4 Register Prefetch)**:
   - Add `constant_id = 10: RM = 8u` (`4u` or `8u`). Recompute `TM = RM * TX` (`64` when `RM=4`, `128` when `RM=8`), stage `r/h` mapping, LDS sizes, and epilogue row indexing from `RM`!
   - When `RM == 4u && RN == 8u`: `TM = 64, TN = 128`, **32 accumulators/thread** (`acc[4][8]`), double-buffered `BUF = 2u` EVEN for `IQ3_XXS RAW=1` (`RW` is HALF the size: `64 * 25 * 4 = 6,400 B`!! Total LDS `<= 22 KiB` -> 2+ WGs/CU, and target `<= 128 VGPRs` = **8 Subgroups/SIMD** instead of 4!).
   - In `dots_jg()`, software-pipeline the `k4` walk (`wnext`/`xnext` register prefetch loaded before issuing `dotPacked4x8EXT` on `wcur`/`xcur`, using statically named variables — zero dynamic indexing!).

## Verification (shader-only + standalone RX 6900 XT test in `/tmp/`)
1. `glslc -O --target-env=vulkan1.3 -Ibespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders` + `spirv-val --target-env vulkan1.3` across:
   - `Q8_0 (FMT=2)`, `Q4_K (FMT=3)`, `Q6_K (FMT=5)` dense (`RM=4, RN=8` and `RM=8, RN=8`)
   - `IQ3_XXS (FMT=9)` MoE (`RM=8, RN=4, RAW=1` and `RM=4, RN=8, RAW=1` and `RAW=0`)
   - `NVFP4 (FMT=11)` MoE (`RM=8, RN=4` and `RM=4, RN=8`)
2. Run a quick standalone RX 6900 XT differential & `RADV_DEBUG=shaderstats` check (`/tmp/mmqv5test.c`, safe while `:8088` is up) comparing `gemm_mmq_v5.comp` vs `gemm_mmq.comp` (v4):
   - Verify **0 bit-different** (or `< 1e-6` rel L2) on identical `Q8_1` inputs!
   - Report exact `VGPRs`, `Spilled VGPRs`, `Scratch size`, `LDS size`, `Subgroups per SIMD`, AND micro-benchmark time vs `gemm_mmq.comp` v4!
