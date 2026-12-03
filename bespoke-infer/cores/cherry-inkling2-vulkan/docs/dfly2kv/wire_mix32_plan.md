# Plan: Wire `mix_a_32.comp` & `mix_b_32.comp` into `gpu.rs`, `engine.rs`, and `selftest.rs` (Decode P2.3)

## Context
`engine/shaders/mix_a_32.comp` and `engine/shaders/mix_b_32.comp` are already created and validated with `glslc` + `spirv-val` (`local_size_x = 32`, `grid = (D/32 = 72, rows, 1)`, identical push constants to `mix_a.comp` / `mix_b.comp`, partial stride = `72` slices instead of `9`).
Other concurrent workers are touching `gemm_mmq_v5.comp`, `mmv6_moe_dedup.comp`, and `/tmp/*` ONLY — NO other worker is touching any `.rs` files.

## Files to Modify
1. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/gpu.rs`
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs`
3. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/selftest.rs`

## Exact Specification
1. **`engine/src/gpu.rs`**:
   - Inspect how `Gpu::pipe` currently sets `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` (forced to 64).
   - Add `pub fn pipe_w32(&self, name: &str, spec: &[u32]) -> Result<vk::Pipeline>` (with its own cache key so it never collides with wave64 pipelines!) that sets `required_subgroup_size = 32` (falling back gracefully or only used when the device supports `subgroup_size == 32`, which RX 6900 XT does — check `min_subgroup_size <= 32` on `Gpu`!).
   - Keep `Gpu::pipe` 100% unchanged (wave64 for all other shaders!).
2. **`engine/src/engine.rs`**:
   - Add toggle `fn mix32_on() -> bool { std::env::var("CHERRY_NO_MIX32").is_err() }` (ON by default for decode `n <= 16` when `D % 32 == 0` and wave32 supported; opt-out `CHERRY_NO_MIX32=1` for clean A/B!).
   - Check the partial buffer `mpart` size in `Bufs`: `mix_a_32` writes `72` slices × `60` floats × `4` bytes = `17,280` bytes per row (vs `9 × 60 × 4 = 2,160` bytes for `mix_a`). Ensure `mpart` fits `16 * 72 * 60 * 4 = 276,480` bytes (~270 KB, tiny!) per mix slot (there are up to 2 concurrent mixes in `L842`/`L847`, so check exact `mpart` allocation and stride!).
   - In `mixes(...)` (around `L842`/`L847` in `engine.rs`): when `mix32_on() && self.n <= 16 && self.g().supports_w32()`, dispatch `pipe_w32("mix_a_32", &[])` and `pipe_w32("mix_b_32", &[])` with `grid = ((D / 32) as u32, self.n as u32, 1)` and `part` stride `self.n * (D / 32) * 60 * 4`!
   - Keep prefill (`n > 16`) on `mix_a`/`mix_b` (`9` slices, so `mpart` doesn't need `NMAX * 72 * 60 * 4`).
3. **`engine/src/selftest.rs`**:
   - Add `--filter mix32` test comparing `mix_a_32 + mix_b_32` against `mix_a + mix_b` on `D = 2304`, `n = 1` and `n = 4`, asserting `rel L2 < 1e-5`, `0` NaNs, AND **bit-identical** per-row results between `n = 1` and `n = 4` (verifying `spec=2` row-count invariance!).

## Verification (in worker)
1. `cargo build --release --bin cherry-inkling2-vulkan`.
2. Run `selftest --device 03:00.0 --filter mix32` (do NOT stop `inkling2-bespoke.service` or run `bench-depth`).
