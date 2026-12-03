# Research & Design Brief: `IQ3_XXS` / `IQ2_S` Load-Time SoA Repacking + L0 LUT / Occupancy (`ffn_gate_up_exps`)

## Goal
Design a concrete, byte-exact **load-time SoA repacking + L0 LUT / occupancy / dedup** optimization + standalone microbenchmark plan to break `ffn_gate_up_exps` (`IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`) past its current `~218–225 GB/s` cold-DRAM (`322–343 GB/s` in-engine) wall toward **`400–450+ GB/s`** on RX 6900 XT (RDNA2 `gfx1030`, 507 GB/s GDDR6, 128 MB IC, 80 CUs).

## Constraints
- **READ-ONLY on repository files** (another worker is actively editing `engine.rs` / `kv.rs` for hybrid prompt caching). Do NOT modify any files in `/home/vene/Projects/Bespoke/` and do NOT run GPU commands.
- Write your complete design & microbench spec to:
  `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/iq3xxs_repack_spec.md`

## What to Inspect
1. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/model.rs` (and `engine.rs` where `ffn_gate_up_exps` is loaded and dispatched):
   - Exact GGUF upload path, `Tensor` struct, and where a load-time repacking pass can transform `IQ3_XXS` (98 B/256), `IQ2_S` (82 B/256), `IQ2_XS` (74 B/256), `IQ2_XXS` (66 B/256) blocks into 16-byte-aligned SoA arrays with **zero extra VRAM** (or negligible alignment padding) and **bit-identical weights**.
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mmv6.comp` (and any included `.glsl` files for `IQ3_XXS` / `IQ2_S` / `IQ2_XS` / `IQ2_XXS` and `moe_gate_up_situ`):
   - Exact byte/bit layout of each quant block and how threads currently load them (unaligned byte loads? cache-line straddling?).
   - How `iq3xxs_grid`, `iq2s_grid`, `ksigns_iq2xs` LUTs are currently stored (LDS vs uniform/const vs SSBO) and whether LDS bank conflicts or L0 vector cache is better on RDNA2.
   - Current workgroup size, waves/WG, register pressure, and grid dimensions for `moe_gate_up_situ` (`2304 x 2304`, fused gate+up+SiLU/mul).
   - Compare against `mmv6_moe_dedup.comp` (`NVFP4` `down_dedup`, which reaches `401 GB/s` at `DEDUP_WAVES_DN=2`).
3. Existing standalone kernel microbench infrastructure (e.g., `selftest` / `bench` / `/tmp/` scripts if referenced) so we can A/B cold-DRAM GB/s of:
   - Baseline `mmv6` `IQ3_XXS`
   - Repacked SoA `IQ3_XXS` (coalesced `uvec4` loads for `qs` + `signs_scales` + contiguous `d`)
   - L0-cached SSBO/readonly LUT vs LDS LUT
   - Wave32 vs Wave64 + wider grid (`WAVES=2` / `WAVES=4`)
   - Deduplicated `gate_up` (`n=4/8`) with repacked SoA + `WAVES=2`.

## Deliverable
Write a crisp, concrete engineering spec with exact file paths, line numbers, byte-exact SoA memory layouts for `IQ3_XXS` (and `IQ2_S`), shader load/unpack pseudocode, expected GB/s gain, and a fast A/B microbenchmark plan ready to hand straight to an implementation worker.
