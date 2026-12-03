# ROI #15 (PERSIST_MOE_GEMM) — addendum for post-Batch-3B state

Applies on top of `5b8c22b` (ROI #19) + working-tree Batch 3B. No repo file is edited by this note.

## 1. Target shaders and required changes

The blueprint (`plan_impl_roi15_persist.md`) targets **only** the generic `gemm_mmq.comp` path (down-style F32 epilogue). It does **not** cover `gemm_mmq_gu_q8.comp` (gate_up fused SiTU+Q8_1). After Batch 3B, gate_up visits (IQ3_XXS + IQ2_XXS/XS/S) run through `gemm_mmq_gu_q8.comp`, and down visits (NVFP4 + IQ4_NL) run through the MMQ family (`gemm_mmq.comp` v4 for NVFP4 raw path, `gemm_mmq_v5.comp` for IQ4_NL / v5 tiles). To make ROI #15 apply to **both**:

- **Gate_up:** create `gemm_mmq_gu_q8_persist.comp` (fork of `gemm_mmq_gu_q8.comp`). Keep its fused SiTU+Q8_1 epilogue, but restructure `main()` from per-item indirect WGs to expert-stationary WGs `(row_tile, expert)` that loop over that expert's token chunks, reusing decoded `Wi`/`Ws` across chunks. Preserve `FMT = gu.fmt` specialization (Batch 3B, not hardcoded 9) and the SoA plane reads.
- **Down:** the blueprint's `gemm_mmq_persist.comp` (v4+LUT) is insufficient because the shipped down tile is `gemm_mmq_v5.comp` for NVFP4/IQ4_NL. Either fork `gemm_mmq_v5.comp` into `gemm_mmq_v5_persist.comp` (preferred, keeps v5 staging) or force v4 for the persist arm (perf loss, not recommended). The v4 fork in the blueprint can remain as a parity-first fallback.
- Both forks must keep `stage_w(k0, b)` once per K tile and `stage_x_item(k0, b, slot)` per token chunk, with the 2-buffer ping-pong `Xi[b]/Xi[nb]` (2 barriers/tile + 2 per 1-in-8 commit tile).

## 2. Weight-traffic savings at n = 2048

n = 2048, top-8 of 128 experts => ~128 tokens/expert => ~2 TN=64 chunks/expert. Baseline reads each expert's weights once per chunk (2 reads/expert/visit); persist reads once per expert. Saving = 1 read/expert/visit.

Expert bytes (rows x row_bytes):

| Path | Format | rows | K | row_bytes | expert_bytes | saved / expert / visit | saved / visit (128 experts) |
|---|---|---|---|---|---|---|---|
| gate_up | IQ3_XXS | 2304 (2*ff) | 2304 | 98*9 = 882 | 2,032,128 (~1.94 MiB) | 2,032,128 | 260,112,384 (~248 MiB) |
| gate_up | IQ2_XXS | 2304 | 2304 | 66*9 = 594 | 1,368,576 | 1,368,576 | 175,177,728 |
| gate_up | IQ2_XS | 2304 | 2304 | 74*9 = 666 | 1,534,464 | 1,534,464 | 196,411,392 |
| gate_up | IQ2_S | 2304 | 2304 | 82*9 = 738 | 1,700,352 | 1,700,352 | 217,645,056 |
| down | NVFP4 / IQ4_NL | 2304 (D) | 1152 (ff) | 18*36 = 648 | 1,492,992 (~1.42 MiB) | 1,492,992 | 191,102,976 |

Across 96 visits: gate_up IQ3 ~24.97 GB saved; down ~18.35 GB saved (plus IQ2 mixes). These are upper bounds assuming balanced routing (exactly 2 chunks/expert); imbalanced experts with 3 chunks save 2 reads.

## 3. LDS / VGPR fit

Expert-stationary reuse adds **no new LDS arrays**: it reuses the existing `Wi`/`Ws`/`Xi`/`Xs` (BUF=2) and `RW`/`RMIS` buffers, and stages weights once per K tile then X per chunk. `g_acc[RM][RN]` stays `[8][4]` (32 floats, ~128 VGPRs) because chunks are processed sequentially with a zero between chunks; do **not** allocate an accumulator per chunk. The per-chunk token scalars (`g_n_tok_i`, `g_off_i`, `g_xa_i`) are the only new register pressure and are small. Fits within 32 KiB LDS / 128 VGPRs at 2 WG/CU, provided the dot functions keep static accumulator indexing (v3.1 lesson: no dynamic `g_acc[i][j]`).

## 4. Host integration updates needed (beyond the blueprint)

- `gu_fuse_q8_layer()` is now the eligibility predicate (IQ2 gate_up + IQ4_NL down). The persist arm bit must mirror it, not the blueprint's `fmt == 9 && !a256 && tn == 64` (MIN-10 update). Add persist bits for IQ2 (reuse bit 17) and IQ4_NL (bit 18) or new bits; do not collide with bit 11.
- Persist GEMM must be **direct dispatch** `(row_tiles, n_experts, 1)` replacing the indirect `pitems`/`pitems2` dispatch; `moe_route_persist` + `peitem`/`pecnt` as in the blueprint still apply.
- `gemm_moe`/`gemm_mmq_gu_q8` calls gain the `arms` parameter (already added in Batch 3B) so the persist path can read the recorded arm bits.
- Push sizes: gu_q8 base 124 B + 16 B = 140 B (Vulkan floor 256); down base per tile + 16 B. Update the `assert_eq!(push.0.len(), ...)` checks.
- `arms_for()` persist gate must run on the shipped tile actually used (v5 for down), not only v4.

## 5. Verification notes

- Non-vacuous selftest must cover both forks: empty expert, 1-7 items, `count == cap`, multi-row tile, both lists, canonical and SoA, `diffs == 0` vs the non-persist twin.
- Keep `tk32_seen`/`rn4_seen` assertions; persist must not weaken TK=32 dense coverage.
- Report p99/median WG duration + ecnt histogram (MAJ-6), not mean ms.
