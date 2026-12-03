# Implementation Spec: QSA Deep-Context Quality Overhaul & Latent Bug Fixes

## Goal
Maximize QSA (`--qsa v3t --ram-kv`) deep-context quality on `cherry-inkling2-vulkan` (RX 6900 XT) by eliminating wasted selection slots, fixing all latent QSA/shader bugs, and enabling Strata's recommended `K=1024` remote budget cleanly.

## Target Files
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/qsa_score.comp`
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/qsa_sel.comp`
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/attn_qsa.comp`
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/attn_qsa_u.comp`
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mmv6.comp`
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mmv6_moe_dedup.comp`
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/qsa.rs`
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs`
- `bespoke-infer/cores/cherry-inkling2-vulkan/src/main.rs` (only if `nrm_row_read` / `CHERRY_QSA_DUMP` needs it)

*(Do NOT touch `/mnt/dura/inkling/lkg-L013/`, do NOT run GPU commands — supervisor runs GPU verification after build succeeds.)*

---

## Step-by-Step Changes

### 1. Exclude Unconditional `QW=1024` Window from QSA Scoring & Selection (`qsa_score.comp`, `qsa_sel.comp`, `qsa.rs`, `engine.rs`)
Currently `attn_qsa.comp:36,77` unconditionally attends `[kme, pos]` where `kme = (pos + 1u > 1024u) ? ((pos + 1u - 1024u) & ~31u) : 0u`, and discards any selected block with `4*b >= kme` (`attn_qsa.comp:109`). Meanwhile `qsa_score.comp` and `qsa_sel.comp` score & select over `nblk_g = pos >> 2`, wasting `64–256` of the `K` slots on window blocks!

**Fix (cleanest possible, exact match with `attn_qsa.comp`):**
- In `qsa_score.comp` and `qsa_sel.comp`:
  - Check how `nblk_g` is computed in both shaders (currently `min(pos >> 2, p.nblk)` or `(pos + 1) >> 2` — inspect exact lines!).
  - When `p.local == 0u` (or via a clean spec constant / `CHERRY_QSA_EXCLUDE_QW`, default ON = `1`, opt-out `CHERRY_QSA_EXCLUDE_QW=0` for clean A/B!):
    - Compute the EXACT same `kme` as `attn_qsa.comp:77`:
      ```glsl
      uint kme = (pos + 1u > 1024u) ? ((pos + 1u - 1024u) & ~31u) : 0u;
      uint nblk_cand = min(kme >> 2u, nblk_g);
      ```
    - Use `nblk_cand` as the upper bound of blocks scored in `qsa_score.comp` AND selected in `qsa_sel.comp`!
    - Double-check edge cases:
      - What if `nblk_cand == 0u` (e.g. `pos < 1055`)? `qsa_sel.comp` must pad all `K` entries with `-1` cleanly (verify `qsa_sel.comp:183` tail-padding loop handles `nblk_cand == 0` and `nblk_cand <= K`!).
      - What if `0 < nblk_cand <= K`? Every block `0..nblk_cand` is selected (0..nblk_cand-1), remainder padded with `-1` → 100% exact dense attention up to `1024 + 4*K` tokens!
      - What about `qsa_union.comp` and `attn_qsa.comp` / `attn_qsa_u.comp`?
        - In `attn_qsa.comp:76`: `n_sel = min(nblk_g, p.kstride)` — if `nblk_cand < p.kstride`, `sel[nblk_cand..]` is `-1`, and `attn_qsa` skips `blk < 0`! Even better, `n_sel = min(nblk_cand, p.kstride)` avoids reading `-1` tail entries when `nblk_cand < K`!
        - In `qsa_union.comp`: check how it handles `-1` entries in `sel[]` (it should skip `b < 0` — verify!).
      - What about `short_dense` gate in `engine.rs` (`plan_batch`)? When `exclude_qw` is ON, `short_dense` can even be `maxkeys.0 <= 4 * kblk + 1024` (or keep `<= 4 * kblk` conservative; keeping `<= 4 * kblk` is completely safe, and `nblk_cand <= K` still gives exact dense attention!).
- In `qsa.rs`:
  - When `CHERRY_QSA_EXCLUDE_QW` is enabled (default ON), default `CHERRY_QSA_LOCAL` to **`0`** (unless user explicitly sets `CHERRY_QSA_LOCAL`), since `QW=1024` already covers 4× more local context unconditionally! (If `CHERRY_QSA_EXCLUDE_QW=0`, keep default `local = 64` for backwards-compatible A/B!)
  - Keep `CHERRY_QSA_K` default at `512` in code (or `1024`? Keep `512` default in code so existing tests/VRAM budgets don't surprise anyone, and we'll set `CHERRY_QSA_K = "1024"` in `/mnt/dura/inkling/shell-cherry-inkling2.toml` — verify that `CHERRY_QSA_K=1024` works cleanly in `qsa.rs`, `qsa_union.comp`, `attn_qsa.comp`, `attn_qsa_u.comp`, `attn_qsa_merge.comp`, and `engine.rs` `qattn`!).
  - **CRITICAL CHECK FOR `K=1024` + `qsa_union` / `attn_qsa_merge`**:
    - Verify `max_entries = 4 * cfg.kblk + 64` (`4160` at `K=1024`), `qattn`, `attn_qsa_merge.comp` chunk cap (`nc = nu + 3`), and `s.alloc` / `warena.alloc` scratch sizes all handle `K=1024` cleanly with **zero buffer overflow or out-of-bounds writes**! (Check `attn_qsa_merge.comp` and `engine.rs` `qattn` / `max_ch` carefully!)

### 2. Fix Latent QSA & Shader Bugs (from Audit)
1. **`attn_qsa.comp:82-84` past-end zero-partial chunk index bug**:
   - Change `p.nch + c` → `p.nch + c + wbase` (matching line 86) so past-end zeroing never clobbers the next `(row, head)` partial.
2. **`attn_qsa.comp:266` missing `p.tail_cap != 0u` guard**:
   - Add the `p.tail_cap != 0u` guard matching `attn_qsa_u.comp:195`.
3. **`qsa_ctx < ctx` silent shrink warning (`engine.rs`)**:
   - Where `qsa_ctx` is clamped below requested `ctx` under VRAM pressure, emit a clear `eprintln!` warning so it never silently drops middle context.
4. **`CHERRY_QSA_DUMP` (`nrm_row_read` in `engine.rs:5254`)**:
   - Ensure `qsa.rs` layout comment is fixed (`wq` is row-major `[512, 2304]`, only `wk` is in-dim-major) and note or fix `nrm_row_read` if simple.
5. **Latent `ksigns` LDS bug at `WAVES=1` (`mmv6.comp:323`, `mmv6_moe_dedup.comp:238`)**:
   - Replace `if (t < 128u) WT[KS_OFF + t] = U32(p.tabs).v[T_KSIGNS + t];` with:
     `for (uint i = t; i < 128u; i += WGS) WT[KS_OFF + i] = U32(p.tabs).v[T_KSIGNS + i];`
   - Recompile all touched `.comp` shaders via the repo's shader build (check `build.rs` — `cargo build --release` compiles shaders automatically, verify with `glslc` + `spirv-val`!).

## Acceptance Criteria
1. All modified `.comp` shaders pass `glslc` + `spirv-val --scalar-block-layout`.
2. `K=1024` buffer sizes, `qattn`, `qsa_union`, and `attn_qsa_merge` verified safe (no overflow / OOB).
3. `cargo build --release -p cherry-inkling2-vulkan` passes with **0 warnings**.
4. `cargo test -p bespoke-cherry-inkling2` passes all tests.
5. Do NOT run GPU commands (supervisor runs the GPU KL + `spec-check` suite right after).
