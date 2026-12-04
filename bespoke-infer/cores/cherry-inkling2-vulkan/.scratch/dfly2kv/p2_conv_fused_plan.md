# Plan: `conv_kv_fused.comp` — Bit-Exact Fused K/V Short-Conv + 64-Thread Channel Tiles (P2.1)

## Strict File Ownership (DO NOT EDIT ANY `.rs` FILES!)
- Create ONLY: `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/conv_kv_fused.comp`
- Other workers are concurrently editing `gpu.rs`, `tune.rs`, `engine.rs`, and `mmv6_moe_dedup.comp`. Do NOT touch any Rust files or run `cargo build`.

## Objective
Implement **P2.1** of `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-decode-playbook.md`: a single bit-exact fused K+V short-convolution shader with `local_size_x = 64` (1 wave64 per WG, 32 WGs across K's 1024 + V's 1024 channels instead of two separate 256-thread dispatches of only 4 WGs each!), cutting conv dispatches in half (`-48` dispatches/step) and boosting CU occupancy 4× on RX 6900 XT.

## Reference Files to Read First
1. `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-decode-playbook.md` (§2.1)
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/conv.comp` (exact math, tap order, dynamic taps for full-attention layers, state ring commit, `mode` 0/1/2, `cnorm`, push constants)

## Exact Shader Specification
- `local_size_x = 64` (one wave64 per workgroup; `gl_WorkGroupID.x` in `0..31`: `0..15` process K channels `0..1023`, `16..31` process V channels `0..1023` with state offset `1024`).
- Push constants carry K and V pointers (`xk, yk, wk, dynk, xv, yv, wv, dynv`, plus shared `state, tick, slot_off`, `C=1024`, `cnorm`, `mode`, etc.) so ONE dispatch runs both K and V with identical arithmetic and state-commit order to `conv.comp`!
- Must preserve **100% bit-exact** floating-point accumulation order of `conv.comp` for both static (SWA, `dyn == 0`) and dynamic-tap (full-attention, `dyn != 0`) layers, and all `mode` values (especially decode `mode == 2` fused output + state commit).
- **Verification (shader-only)**:
  - Compile with `glslc -O --target-env=vulkan1.3 -Ibespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders` and validate with `spirv-val`.
  - Do NOT edit any `.rs` files or run `cargo build`.
