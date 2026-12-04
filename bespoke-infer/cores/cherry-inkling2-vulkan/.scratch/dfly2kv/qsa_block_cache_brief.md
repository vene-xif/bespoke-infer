# Design Brief: GPU-Resident 4-Token QSA Block VRAM Cache

## Goal
Design a **GPU-resident 4-token QSA Block VRAM Cache** (configurable via `CHERRY_QSA_CACHE_MIB`, default `256` MiB, `0` = disabled) for `bespoke-infer/cores/cherry-inkling2-vulkan/` when `--qsa --ram-kv` is active.

## Constraints
- **Read-only on source/shader files** (another worker is actively editing `attn_qsa.comp` / `attn_qsa_u.comp`). Do NOT modify any code files and do NOT run GPU commands.
- Write the complete, implementation-ready spec to:
  `/home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan/plans/cherry-inkling2-qsa-block-cache-spec.md`

## Files to Inspect
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/{qsa.rs,engine.rs,kv.rs}`
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/{qsa_sel.comp,qsa_union.comp,attn_qsa.comp,attn_qsa_u.comp,kv.glsl}`

## Requirements
1. **Zero CPU round-trip per token**: 100% GPU-managed set-associative cache (e.g., 4-way or 8-way set-associative indexed by `(res, layer, block_id)` -> set index, tag = `(epoch, block_id)`).
2. **Airtight invalidation**: per-resident-slot `u32` epoch counter bumped on any slot reset/attach/unpark/fork/rollback/truncate (and never caches unsealed blocks `4*b + 3 >= sealed`, since sealed KV tiles are immutable once written). Verify whether sealed blocks can EVER mutate without a rollback/truncate/reset.
3. **Storage format tradeoff analysis**: compare exact capacity & bandwidth at `128 MiB` and `256 MiB` VRAM for:
   - (a) Unpacked `f16` K+V (`16 KiB/block/layer` -> `2,048` blocks/layer @ `256 MiB` = `2x K=1024`; zero dequant in `attn_qsa` on hit!)
   - (b) Compact KVarN or `Q8_0` (more blocks/layer, but dequant in `attn_qsa`)
   Pick the best format with exact math for `128 MiB` / `256 MiB` and 1-slot vs 2-slot residency.
4. **Exact shader pipeline**: how `qsa_cache_fill.comp` runs between `qsa_sel` (or `qsa_union` for verify `n=2..4`) and `attn_qsa` / `attn_qsa_u`:
   - On cache hit (~85-95% of blocks across consecutive tokens): skip host-RAM read completely!
   - On cache miss (~5-15%): fetch 4-token block from host-RAM `--ram-kv` KVarN tile, write into chosen victim way, update tag/LRU safely (**MUST handle same-set collisions when two selected blocks in the SAME pass hash to the same set with ZERO race conditions!**).
   - `attn_qsa` / `attn_qsa_u` reads cached blocks from VRAM (or falls back cleanly to host-RAM if a same-set overflow occurred in one pass).
5. **Expected latency & exact parity**: calculate exact decode `ms/step` at 64k/128k/262k with `K=1024` assuming 85% and 90% block reuse across consecutive tokens, and verify 0 bit-diffs (exact parity vs uncached `--ram-kv`).
