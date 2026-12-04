# Plan: `mmv6_moe_dedup.comp` — Bit-Exact MoE Weight Dedup for Speculative Verify (`n=2..8`)

## Strict File Ownership (DO NOT EDIT ANY `.rs` FILES!)
- Create ONLY: `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mmv6_moe_dedup.comp`
- Another worker is concurrently editing `gpu.rs`, `tune.rs`, `engine.rs`. Do NOT touch any Rust files or run `cargo build`.

## Objective
Implement **P5 (§5.3)** of `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-decode-playbook.md`: a bit-exact deduplicated MoE GEMV shader for speculative verify (`n = 2..8`, up to 64 routed pairs) that loads and decodes each unique expert's weights ONCE per group and applies them to all routed pairs sharing that expert, while producing **bit-identical** float results to `mmv6.comp` (so `spec-check` stays 0-flip exact!).

## Reference Files to Read First
1. `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-decode-playbook.md` (lines 468-570, §5)
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mmv6.comp` (exact group dot order, `SITU=1` pairing, `RPW`, `LPR`, `TLDS`, `XLDS`)
3. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/dq.glsl` & `situ.glsl`

## Exact Shader Specification
- Specialization constants:
  - `constant_id = 0`: `FMT` (prioritize exact parity for `FMT_IQ3_XXS` (9), `FMT_NVFP4` (11), `FMT_Q8_0` (2), `FMT_Q4_K` (3), `FMT_Q5_K` (4), `FMT_Q6_K` (5), `FMT_IQ4_NL` (10), `FMT_IQ2_XXS/XS/S` (6,7,8))
  - `constant_id = 1`: `G` (`K / 32`)
  - `constant_id = 2`: `TLDS` (codebook in LDS for IQ formats)
  - `constant_id = 3`: `WAVES` (default `4` or `8`)
  - `constant_id = 4`: `WG` (`64 * WAVES`, used as `layout(local_size_x_id = 4) in;`)
  - `constant_id = 5`: `RPW` (`8` for `gate_up` `SITU=1`, `16` for `down`)
  - `constant_id = 6`: `SITU` (`1` for fused `gate_up` + SiTU, `0` for `down` / unfused)
  - `constant_id = 7`: `MAXR` (`2`, `4`, or `8` — max pairs per unique expert tile; `unique_items` splits any expert with `> MAXR` pairs into chunks of `<= MAXR`!)
- Workgroup mapping:
  - `gl_WorkGroupID.x`: row tile (`m0 = gx * WAVES * RPP`, where `RPP = SITU != 0u ? RPW / 2u : RPW`).
  - `gl_WorkGroupID.y`: unique expert item index `it` (dispatched indirectly from `items[0]`):
    - `items` layout (matching `moe_route` / §5.2): `items[0] = n_items`, `items[1..3] = indirect dispatch (gx, n_items, 1)`, `items[4 + 3*it] = expert_id`, `items[5 + 3*it] = pair_list_off`, `items[6 + 3*it] = pair_count` (`1 <= pair_count <= MAXR`).
    - `pair_list[pair_list_off + p]` holds the original routed pair index `pair_idx` (`0 .. n*8 - 1`).
    - Input activation row: `x_row = (p.xdiv > 1u) ? (pair_idx / p.xdiv) : pair_idx` (`xdiv = 8` for `gate_up`, `1` for `down`).
    - Output row: `y_row = pair_idx`.
- **Strict Bit-Exactness Requirement**:
  - Must reproduce `mmv6.comp`'s **exact** per-lane `g = ib; g < G; g += LPR` loop, **exact** intra-group dot product accumulation order (same `dot(a,b)` / `gdot` / `d * sl` / min-term order!), **exact** `subgroupShuffleXor` reduction (`4`, `2`, `1`), **exact** `expert_scale` multiply, and **exact** `situ_act(gate, up)` expression when `SITU != 0u`!
  - Hold `float acc[MAXR]` per lane (and for `SITU != 0u`, keep the exact wave64 `subgroupShuffleXor(32)` pairing between gate lanes `0..31` and up lanes `32..63` — ZERO extra register pressure!).
  - Notice how clean `SITU=1` wave64 pairing is here: lanes `0..31` compute `gate_acc[0..MAXR-1]` for `r` and lanes `32..63` compute `up_acc[0..MAXR-1]` for `r + M/2` simultaneously, then for each `p = 0..pair_count-1` swap via `subgroupShuffleXor(acc[p], 32u)` and write `situ_act(gate, up)`!
- **Verification (shader-only)**:
  - Compile with `glslc -O --target-env=vulkan1.3 -Ibespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders` and validate with `spirv-val` across `FMT=9 (SITU=1, MAXR=4)` and `FMT=11 (SITU=0, MAXR=4)`.
  - Do NOT edit any `.rs` files or run `cargo build`.
