# SD5 · Prefill MoE combine (est. ~0.29 s at pf32k)

**Measured.** gg_combine_tok4l 517 ms per pf32k vs Strata moe_combine4_kernel 228 (shared expert fused there).

**Strata (source).** prefill/kernels.cu `moe_combine4_kernel` (~2334, launched ~3328): one launch per layer and
8,192-token chunk over T × 10 slots; `Dm` holds every routed row's f32 down output of the chunk (8,192 × 10 × 2,560 × 4 B
≈ 840 MB), `slot[t*10+k]` its row, weights in k order, `+ shared · sigmoid(sg)` fused, float4 per thread.

**Ours (source).** prefill.rs `moe_rows_gg` (3474-3830): 16k-token passes; experts grouped into chunks of ≤ 8,192
gathered rows (BESPOKE_PF_GROUP_ROWS) and ≤ 128 staged experts; per chunk: gate/up GEMM, SwiGLU, down GEMM into `ye`
(chunk rows × h f32), then `gg_combine_tok4l` (gguf.cu ~1872) adds each touched token's rows into `out` (read-modify-
write of out per chunk; ~40 % of tokens per chunk, ~20 chunks per layer at 16k) — additions per token in ascending expert
order across chunks; the shared expert added afterwards (moe_add_shared, 56 ms).
Traffic estimate: y 1.68 GB + out RMW ~2.7 GB per layer-pass at 16k → ~470 ms at ~900 GB/s: the kernel is near
bandwidth; only the structure can shrink it.

**Steps.**
1. Measure the chunk count and bytes per layer (BESPOKE_PF_TIME line per layer: chunks, rows, touched tokens) at pf8k /
   pf32k to confirm the traffic model.
2. Option A (byte-identical): fewer, larger chunks where VRAM allows — the pass fit (fit reserve, L-190) gives the free
   VRAM; size `max_rows` per layer from it (e.g. 16,384-32,768 rows) instead of the fixed 8,192; staging overlap per
   chunk must stay (L-148 saw larger chunks lose: re-measure with the staged-expert cap separate from the row cap).
3. Option B (Strata's structure): one combine per layer over all chunks: `ye` for the whole pass kept (16k: 1.68 GB —
   too big; 8k-token passes: 0.84 GB), shared expert fused. Means 8,192-token passes when combining (pass size vs expert
   streaming: each pass streams every non-resident expert once, ~1 s per pass at 16k, L-041) — measure pf32k with
   BESPOKE_PF passes of 8,192 + one combine against today.
4. Fuse the shared expert into the last chunk's combine (saves moe_add_shared's pass over out, ~56 ms) — byte-identical
   if the add order matches (shared last).

**Gate.** pfab byte-identical (A, 4) or KL (B if the order changes); fresh-prompt prefill fng ×2.
