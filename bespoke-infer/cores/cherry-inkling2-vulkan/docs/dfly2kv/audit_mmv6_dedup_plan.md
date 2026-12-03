# Plan: Adversarial Audit & RX 6900 XT Bit-Exact Differential Test of `mmv6_moe_dedup.comp`

## Strict File Ownership (DO NOT EDIT ANY `.rs` FILES!)
- You may ONLY edit `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mmv6_moe_dedup.comp` (if bugs or VGPR spills are found) and create throwaway test files in `/tmp/`.
- Do NOT touch any `.rs` files, do NOT run `cargo build`, and do NOT stop/restart `inkling2-bespoke.service`.

## Objective
Verify `engine/shaders/mmv6_moe_dedup.comp` on the real RX 6900 XT (`03:00.0`) BEFORE Rust integration, so there is near-zero chance of bit-mismatches, VGPR spills, or edge-case bugs when wired into `engine.rs`:
1. **RX 6900 XT Bit-Exact Differential Test (`/tmp/deduptest.c`)**:
   - Compile `mmv6.comp` and `mmv6_moe_dedup.comp` with `glslc -O --target-env=vulkan1.3 -Ibespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders`.
   - Run both on RX 6900 XT (small buffers, ~4 MB VRAM, safe while `:8088` is up) over random quantized weight buffers, activation matrices, and routed expert pair tables with duplicates (`n = 4` -> 32 pairs, `n = 8` -> 64 pairs, including `pair_count = 1`, `pair_count = 2`, `pair_count = 3`, `pair_count = 4`, and split experts with `6` pairs across two `MAXR=4` items!).
   - Test at least:
     - `FMT=9` (`IQ3_XXS`), `SITU=1`, `RPW=8`, `K=2304`, `M=1152` (output `1152`, weights `2304` rows), `xdiv=8`, `MAXR=4` and `MAXR=8`
     - `FMT=11` (`NVFP4`), `SITU=0`, `RPW=16`, `K=1152`, `M=2304`, `xdiv=1`, `MAXR=4` and `MAXR=8`
     - `FMT=2` (`Q8_0`), `FMT=3` (`Q4_K`), `FMT=5` (`Q6_K`), `FMT=10` (`IQ4_NL`) with `SITU=0`, `MAXR=4`
   - Assert **0 bit-different floats** (`memcmp == 0`) between `mmv6.comp` and `mmv6_moe_dedup.comp` on every single pair and every output element!
2. **RDNA2 ACO ISA & VGPR/Spill Audit**:
   - Run with `MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats` on the test harness for `FMT=9 (SITU=1, MAXR=2/4/8, WAVES=4/8)` and `FMT=11 (SITU=0, MAXR=2/4/8, WAVES=4/8)`.
   - Report exact `VGPRs`, `Spilled VGPRs`, `Scratch size`, `LDS size`, `Subgroups per SIMD`!
   - If ANY config has `Spilled VGPRs > 0` or `Scratch size > 0` (especially `MAXR=4` or `MAXR=8`!), optimize `mmv6_moe_dedup.comp` to eliminate spills (e.g., trim live temporaries, keep `xrow` in LDS instead of per-lane VGPRs, or recommend optimal `MAXR=4` vs `MAXR=2`) and re-verify 0 bit-differences!
3. **Micro-benchmark in the harness**:
   - Measure GPU execution time of `mmv6.comp` (32 pairs / 64 pairs with 40% duplicate experts) vs `mmv6_moe_dedup.comp` on RX 6900 XT to confirm real bandwidth speedup!
