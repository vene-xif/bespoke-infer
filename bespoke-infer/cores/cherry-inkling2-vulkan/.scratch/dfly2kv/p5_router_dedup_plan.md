# Plan: `router_dedup.comp` — Bit-Exact Router + Count-Then-Exit Unique-Expert Table Builder (P5 §5.2)

## Strict File Ownership (DO NOT EDIT ANY `.rs` FILES!)
- Create ONLY: `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/router_dedup.comp`
- Other workers are concurrently editing `gpu.rs`, `tune.rs`, `engine.rs`, `mmv6_moe_dedup.comp`, and `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gemm-mmq-v5-isa-analysis.md`. Do NOT touch any `.rs` files or existing shaders.

## Objective
Implement **§5.2** of `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-decode-playbook.md`: a standalone shader `router_dedup.comp` that performs the **exact bit-identical** routing math of `router.comp` (writing `ids[row*8 + 0..7]` and `rw[row*8 + 0..7]`) AND uses the proven device-scope count-then-exit `atomicAdd` relay (like `router_fused.comp:74-121`) so the last finishing row WG builds the deduplicated unique-expert worklist for `mmv6_moe_dedup.comp` (supporting `n = 1..8`, up to 64 routed pairs) and resets `rdone` to `0` before exiting!

## Reference Files to Read First
1. `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-decode-playbook.md` (§5.2, lines 488-508)
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/router.comp` (exact routing math & push constants)
3. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/router_fused.comp` (lines 74-121, exact `VK_KHR_vulkan_memory_model` coherent atomicAdd relay pattern)

## Exact Output Table Contract (Must Match `mmv6_moe_dedup.comp`!)
- Specialization constants (same as `router.comp` plus `MAXR` or pass `maxr` in push constants; prefer `uint maxr` in push constants so one pipeline handles `MAXR ∈ {2, 4, 8}`!):
- Buffer `items` (u32 array):
  - `items[0]` = `n_items` (total unique-expert tiles)
  - `items[1]` = `gx_gu` (indirect `x` groups for `gate_up`, passed in push constants)
  - `items[2]` = `n_items` (indirect `y` groups for `gate_up`)
  - `items[3]` = `1u` (indirect `z` groups)
  - `items[4 + 3*it + 0]` = `expert_id` (`0 .. n_exp - 1`)
  - `items[4 + 3*it + 1]` = `pair_list_off` (`0 .. 63`)
  - `items[4 + 3*it + 2]` = `pair_count` (`1 .. maxr`)
- Also emit a second indirect command header for `down` (at `items2` or at `items_dn[0..3]` = `(gx_dn, n_items, 1)` — or store `items[0..3]` for `gate_up` and `items_dn[0..3]` at a second pointer `items_dn` so `dispatch_indirect` works for BOTH `gate_up` and `down` using the exact same `items[4 + 3*it]` table!).
  - Cleanest layout: store `items_gu[0..3] = {n_items, gx_gu, n_items, 1}` at `p.items` (with `items[4 + 3*it]` holding the triples), AND write `uvec4(n_items, gx_dn, n_items, 1)` at `p.items_dn` (only 16 bytes!). Both `gate_up` and `down` read `items[4 + 3*it]` and `pair_list[off + k]`!
- Buffer `pair_list` (u32 array, up to 64 entries):
  - Contains original routed pair indices `pair_idx ∈ [0, n*8 - 1]` grouped by expert, in **ascending original pair order** within each expert!
  - Experts emitted in ascending `expert_id` order (`0 .. n_exp - 1`).
  - If an expert has `cnt > maxr` pairs (e.g. `cnt = 6` with `maxr = 4`), split it into `ceil(cnt / maxr)` items of size `<= maxr` (e.g. `[4, 2]`)!
- Memory model safety:
  - `#extension GL_KHR_memory_scope_semantics : require`
  - Coherent buffer writes for `ids`, `items`, `items_dn`, `pair_list` before release `atomicAdd` / exit.
  - Last row WG (`atomicAdd(rdone, 1, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease) + 1 == n_rows`) builds the table using a single wave / thread (for `<= 64` pairs and `128` experts, a single 64-lane wave or 128-lane scan takes `< 1 µs`!), then resets `rdone = 0` with Release semantics.
  - Ensure ALL `subgroup*` calls are under uniform control flow (no divergent subgroup intrinsics, per L18!).

## Verification (shader-only)
1. `glslc -O --target-env=vulkan1.3 -Ibespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders` + `spirv-val --target-env vulkan1.3`.
2. Write a quick throwaway GPU differential test (`/tmp/routerdeduptest.c`) on RX 6900 XT (without stopping `:8088`) comparing `router_dedup.comp` against `router.comp` for `n = 1, 2, 4, 8` (and `maxr = 2, 4, 8`), asserting:
   - `ids` and `rw` are **100% bit-identical** to `router.comp`!
   - `items` / `pair_list` cover every pair `0 .. n*8 - 1` exactly once, every item has `1 <= pair_count <= maxr`, all pairs in an item map to `expert_id`, and `rdone` is reset to `0` after every dispatch!
3. Remove `/tmp/routerdeduptest.c` or leave it in `/tmp` only; do NOT touch any `.rs` files!
