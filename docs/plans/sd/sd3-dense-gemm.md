# SD3 · Prefill dense GEMMs (est. 0.55-0.85 s at pf32k)

**Measured (pf32k node traces).** Ours: gg_hg7_256 1,888 ms + gg_hg7bf_256 451 + gg_f32_to_f16 176 + gg_f32_to_bf16 110
+ w5_to_f16 95 + gg_perm 74 + exl3_gemm2_sw8 55 ≈ 2.85 s. Strata: cuBLAS f16 ("Kernel2") 2,191 + fp16 gemm 64 +
dequant_wide 41 ≈ 2.3 s (its bf16 GEMMs belong to the HC / alpha-beta: SD6).

**Strata (source).** prefill.cpp ~4040-4110: the HC mix (`gr_mix_r` / `gr_upmix`, kernels.cu ~148) writes `mixed`
(f32), `mixed_bf` (bf16) and `mixed_h` (f16) in one pass; the projections take them directly: `native_proj(m.gemm, wqkv,
m.mixed_h, …)`, gate the same, alpha / beta `bf16_proj(…, m.mixed_bf, …)`. Dense weights dequantized to an f16 scratch
(`dequant_wide`, gemm.cu `Gemm`), GEMM by cuBLAS (gemm.cu:663-760).

**Ours (source).** prefill.rs `gg_rows_gemm` path (~436-505) → `hg4_rows_t` (390-433): every call converts its f32 x
to f16 (or bf16) in chunks of ≤ 4,096 rows (`to_f16` / `to_bf16`), then hg7 (128×256×4 tiles, up to 4 weights sharing x);
`in_perm` tensors first build a permuted f32 copy (`gg_perm`, 440-450); packed (wtype 5) weights decoded per call
(`w5_f16`, 95 ms). Producers: `hc16_rows` (prefill.rs ~760-830): hc_norm16 → down (dense_rows_h on f16 rows) → silu →
`hc_upmix2r` writes `mixed` f32 only; GDN out: `gdn_norm_rows` writes f32 `out` → `exl3_rows(out_proj)`.

**Steps.**
- 3a · f16 / bf16 producers. `hc_upmix2r` (gguf.cu) gets optional `mixed_h` / `mixed_bf` outputs (same rounding as
  `to_f16` / `to_bf16`: `__float2half_rn` / bf16 RN), written beside `mixed`; a per-layer `x16` cache keyed by the
  activation buffer passes them to `hg4_rows_t`, which skips its conversion when given one. In-perm tensors: the
  producer writes the permuted f16 copy instead (perm known at load: `g.in_perm`). Byte-identical (same values reach
  the GEMM). Toggle BESPOKE_PF_X16=0.
- 3b · Weight decode once per prompt: `w5_f16` results and the hg7 weight slabs kept in the `pf_wcache` across passes
  of one prompt where the 160 MiB budget allows (now cleared per layer); measure the 95 ms.
- 3c · hgemm per shape: dump (M, N, K, µs) per hg7 launch from the node trace (grid → tiles; a script beside
  graphkern.py), compute TFLOP/s against the unlocked 125 TF; a standalone bench of the same shapes in cuBLAS (bench
  only, the engine stays from scratch) shows the reachable rate. Shapes below ~70 % of cuBLAS: tile / stage / split-K
  variants (hg7 rule already exists: BESPOKE_PF_HG7=rule) chosen per shape by the autotuner rule (kernels are templates +
  tuned parameters).

**Gate.** 3a / 3b byte-identical (pfab); 3c outputs identical per variant (same k order) or KL; fresh-prompt prefill
(fng ×2) and pfab timing.
