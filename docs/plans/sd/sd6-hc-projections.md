# SD6 · Prefill hyper-connection projections and the GDN norm (est. ~0.5 s + 0.1 s at pf32k)

Correction to the first list: the HC *norms* cost the same in both engines (hc_norm16_rows 636 ms vs
gr_write_norm_rs 681); the difference is in the HC projections.

**Measured (pf32k).** Ours: dense_gemm3h 619 ms (HC down 10,240 → 320 and inject 10,240 → 4, split-K, f16 rows) +
hc_upmix2r 644 (up 320 → 10,240 fused with the mix) ≈ 1.26 s. Strata (sm_86: STRATA_HC_UPMIX not in its sm86 table):
ampere_s16816gemm_bf16_256x128 341 ms (HC down / up / inject and GDN alpha / beta as cuBLAS bf16 GEMMs) + gr_mix_r 376 ≈
0.72 s. GDN: ours gdn_norm_rows 108 ms as its own pass; Strata fuses the output norm into the scan.

**Strata (source).** prefill.cpp ~4020-4085: `gr_norm_rs` → `bf16_proj(wd, xn16)` (down; `bf16_hcd_exact` variant) →
`gr_silu` → `bf16_proj(wu, lo16 → gated)` → `bf16_proj(wi, xn16 → inj)` → `gr_mix_r(R, rs, w, gated → mixed, mixed_bf,
mixed_h)` (kernels.cu ~148). GDN: gdn_tc.cuh `gdn_tc_scan_kernel<…, NORM>` (~439-456): with the split plan the scan
computes y = o · rsqrt(mean(o²) + eps) · γ (· sigmoid(z)) and writes f16 `y16`.

**Ours (source).** prefill.rs `hc16_rows` (~760-830): `hc_norm16` → `dense_rows_h(down)` (dense3h split-K, ksplit from
BESPOKE_PF_DENSE_TARGET, then dense_reduce) → silu_div → `hc_upmix2r` (gguf.cu) → `dense_rows_h(inject)`. GDN tail
(~2720): `gdn_norm_rows` (prefill.cu 1411) after `gdnc` / `gdn_seq3`, then `exl3_rows(out_proj)` on f32.

**Steps.**
1. Per-kernel shapes and times (node trace + a shape dump): dense3h for N = 320 / 4 at K = 10,240, M = 16k; hc_upmix2r.
   Roofline each (bytes: the f16 rows 16k × 10,240 × 2 = 335 MB read per projection).
2. Down + inject in one pass over xn (both read the same 335 MB f16 rows: N = 324 as one GEMM — the inject's 4 columns
   appended to the down weight at load) — halves the dominant read. Then tile shape for N = 324 (tensor-core MMA with
   the full K per block row and no split-K reduce when M is large).
3. Up + mix: compare hc_upmix2r's tiles with Strata's two-kernel path (bf16 GEMM 320 → 10,240 + gr_mix_r); keep fused if
   it wins per shape, else split.
4. GDN: fuse the gated norm into `gdnc_scan`'s epilogue (needs a whole head per block: our chunked scan's block layout,
   prefill.cu gdnc_*), writing f16 for the out projection (feeds SD3a).

**Gate.** Byte-identical where the summation order is kept (2 appends columns: identical per column); otherwise KL
(4-case prefill, pfab KL); fng ×2.
