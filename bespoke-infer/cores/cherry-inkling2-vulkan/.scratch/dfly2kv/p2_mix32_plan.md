# Plan: `mix_a_32.comp` & `mix_b_32.comp` — 72-Slice Wave32 Depth Mix (Decode P2.3)

## Strict File Ownership (DO NOT EDIT ANY `.rs` FILES!)
- Create ONLY:
  - `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mix_a_32.comp`
  - `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mix_b_32.comp`
- Other workers are concurrently editing `mmv6_ksplit.comp`, `gemm_mmq_v5.comp`, and `mmv6_moe_dedup.comp`. Do NOT touch any `.rs` files or run `cargo build`.

## Objective
Implement **P2.3 (§2.3)** of `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-decode-playbook.md`: replace the 9-WG 256-thread depth mix (`mix_a.comp` / `mix_b.comp`) on decode with **72 × 32-thread WGs per row** (`D = 2304`, `2304 / 32 = 72` WGs/row, each WG = 1 wave32 owning 32 adjacent channels!), raising independent WGs from `9` to `72` per mix on our 80-CU RX 6900 XT!

## Reference Files to Read First
1. `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-decode-playbook.md` (§2.3, lines 265-286)
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mix_a.comp`
3. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mix_b.comp`

## Exact Specification
- `local_size_x = 32` (explicitly built for `requiredSubgroupSize = 32` wave32 pipelines!).
- `mix_a_32.comp`:
  - `gl_WorkGroupID.x` = slice `0..71` (32 channels per WG: `c = gl_WorkGroupID.x * 32 + gl_LocalInvocationID.x`).
  - Computes the exact same 60 Gram/dot products as `mix_a.comp` using `subgroupAdd` over the 32-lane wave32, writing `part[row][slice][60]` (72 slices instead of 9).
- `mix_b_32.comp`:
  - `gl_WorkGroupID.x` = slice `0..71` (owns the same 32 output channels `c = gl_WorkGroupID.x * 32 + gl_LocalInvocationID.x`).
  - Sums the 72 slice partials in fixed ascending slice order (`0..71`), computes the exact same softmax/Gram coefficients as `mix_b.comp`, and writes its 32-channel output slice!
  - Row-count invariant (100% `spec=2` consistent between `n=1` decode and `n=2..8` verify!).
- Keep the exact same push-constant layout as `mix_a.comp` / `mix_b.comp` (or document any `nslices` change cleanly in the header).
- **Verification (shader-only)**:
  - Compile both with `glslc -O --target-env=vulkan1.3 -Ibespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders` and validate with `spirv-val --target-env vulkan1.3`.
  - Do NOT edit any `.rs` files or run `cargo build`.
