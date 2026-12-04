# Plan: `router_ksplit.comp` & `router_finish.comp` — K-Split Router GEMV + Fused Top-K (Decode P2.2)

## Strict File Ownership (DO NOT EDIT ANY `.rs` FILES!)
- Create ONLY:
  - `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/router_ksplit.comp`
  - `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/router_finish.comp`
- Other concurrent workers are running on `gemm_mmq_v5.comp`, `mmv6_moe_dedup.comp`, and `/tmp/*`. Do NOT touch any `.rs` files or run `cargo build`.

## Objective
Implement **P2.2 (§2.2)** of `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-decode-playbook.md` (expected saving `0.29–0.39 ms/step`):
- Currently the MoE router GEMV (`M = 128` experts, `K = 2304`, `F32`) runs only `128` waves on an 80-CU GPU (~1.6 waves/CU), costing `~0.59 ms/step` across 48 layers.
- Split K across `KS ∈ {2, 4}` slices (`router_ksplit.comp`, raising waves from `128 → 256 / 512`), writing `partial[row][ks][expert]` (`f32`), then `router_finish.comp` sums the `KS` slices in fixed ascending slice order `0..KS-1` (row-count invariant!) and runs `router.comp`'s exact `f32` sigmoid + bias + top-k + `ids`/`rw` write!

## Reference Files to Read First
1. `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-decode-playbook.md` (§2.2, lines 235-264)
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/router.comp` (exact sigmoid/bias/top-k/tie-breaking math)
3. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/router_fused.comp` (how F32 router GEMV is currently structured)

## Exact Specification
1. **`router_ksplit.comp`**:
   - Specialization constants: `0: KS` (`2` or `4`), `1: K` (`2304`, or read from push constants).
   - `local_size_x = 64` (1 wave64 per expert per K-slice; `grid = (ne = 128, n_rows, KS)` → `512` WGs/row at `KS=4`!).
   - Each WG `(e, r, s)` computes the F32 dot product of `w[e][k_lo..k_hi]` and `x[r][k_lo..k_hi]` using `vec4` loads + `subgroupAdd` and writes `partial[(r * KS + s) * ne + e]`.
2. **`router_finish.comp`**:
   - Specialization constant: `0: KS` (`2` or `4`).
   - `local_size_x = 128`, `grid = (n_rows, 1, 1)` (same as `router.comp`!).
   - Lane `e` (`0..127`) sums `float logit = 0.0; for (uint s = 0u; s < KS; ++s) logit += F32(p.part).v[(r * KS + s) * ne + e];` in fixed ascending slice order, then runs `router.comp`'s **exact** `p = sigmoid(logit)`, `(p + bias, index)` top-k, and `ids`/`rw` store!
- **Verification (shader-only)**:
  - `glslc -O --target-env=vulkan1.3 -Ibespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders` + `spirv-val --target-env vulkan1.3` on both shaders!
  - Do NOT touch any `.rs` files or run `cargo build`.
