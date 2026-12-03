# Read-Only Design Mission (Zero GPU): Deterministic `qsa_sel.comp` + Bit-Exact Union-Gather `attn_qsa.comp`

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git`, or edit ANY files inside `/home/vene/Projects/Bespoke-inkling/` (`omp-cc-worker` is actively using the RX 6900 XT for the prefill-wedge + 32k-decode diagnostic).
- Read `engine/shaders/qsa_sel.comp`, `engine/shaders/attn_qsa.comp`, `engine/shaders/attn_qsa_merge.comp`, and `engine/src/engine.rs` **read-only**.
- Write ONLY one new ready-to-execute blueprint:
  `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-qsa-union-gather-and-det-sel.md`

## Design Deliverable 1: Deterministic Tie-Breaking in `qsa_sel.comp`
- Currently, Pass 4 of `qsa_sel.comp` emits blocks tied at `key16 == thresh` in `atomicAdd(s_out, 1u)` order, which varies per run and causes `0.13–0.69` `|dlogit|` variance at `pos >= 2,052` (and breaks `park-check` bit-identity when QSA is forced on).
- Design a fast, zero-extra-pass (or tiny 1-workgroup scan) deterministic tie-breaker in `qsa_sel.comp` (e.g., per-thread/per-wave subgroup ballot prefix sum over `key16 == thresh` in ascending block-ID order so the lowest block IDs in the threshold bin always win deterministically, with negligible µs overhead!).
- Specify exact GLSL, register/LDS cost, and `selftest` + `spec-check --prompt 2040/2060` (`0.00e0`!) gates.

## Design Deliverable 2: Bit-Exact Union-Gather `attn_qsa.comp` for `spec=2` (`n=4`) Verify at 32k–131k
- In `L-021b`, `AUX_PROF=1` showed `attn_qsa` at 32k `spec=2` (`n=4`) takes `4.49 ms/step` because all 4 verify rows independently gather their 512 blocks from host RAM over PCIe (`4 × 512 = 2,048` scattered block reads, even though consecutive positions `p..p+3` share ~90–95% of their top-512 blocks!).
- Naive row-0 `sel[]` sharing broke greedy exactness (8/12 mismatches).
- Design a **100% bit-exact union-gather** path for `spec=2` (`n <= 4` or `n <= 8` rows of the same sequence):
  1. Small merge/dedup kernel (`qsa_union.comp`): takes `sel[0..n-1][slot][0..K-1]` and builds a deduplicated `union_blk[0..U-1]` (typically `U ≈ 530–580` instead of `2,048`!) + a `uint8`/`uint32` `row_mask[u]` bitmask (`bit r = 1` iff block `union_blk[u]` is in row `r`'s `sel[]`).
  2. Batched `attn_qsa_union.comp` (or `NROW`-batched mode in `attn_qsa.comp`): reads each K/V block in `union_blk` **ONCE** from host RAM / VRAM and dots/accumulates it across all `r` with `(row_mask[u] >> r) & 1 != 0` — **cutting host-RAM PCIe reads by ~3.5× while remaining 100% mathematically identical to per-row `attn_qsa` (`spec-check 0.00e0`)!**
- Include exact memory/buffer sizing, GLSL outline, roofline estimate on RX 6900 XT at 32k & 131k, and `selftest` + `spec-check` + `spec-mt deep131072` gates.

Return a concise summary of both designs and projected 32k/131k speedups.
