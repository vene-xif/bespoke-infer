# HC3 · DeepSeek mHC structure: the HC norm folded into the down GEMM (no xn pass); the inject folded algebraically

**Reference (source).** DeepSeek TileKernels (github deepseek-ai/TileKernels c1cf914, /mnt/barbara/bespoke/ref/
TileKernels): tile_kernels/mhc/norm_fn_kernel.py `mhc_fn_normw_merge_fwd` merges the RMSNorm weight into the projection
weights (fn ⊙ normw); tests/mhc/test_pre_big_fuse.py `make_gemm_partials`: split-K partials of residual @ fn.T plus the
squared sum per split ("x_split.square().sum(-1)"); pre_big_fuse_cuda.py `_mhc_reduce_partials_and_rmsnorm_fwd`: sums
the partials and the squared sums, rsqrt(Σ / (n · hidden) + eps), applies it as a row scale after the GEMM. Their
residual is bf16 and their norm is per token (all streams); ours is f32 and per (token, stream).

**Ours (source).** src/prefill.rs hc16_rows (1032): hc_norm16_rows (inject + norm → hs, rs, xn f16) → hc_g7_rows (917:
xn [T][10240] @ W[324][10240]ᵀ split 6 on gg_hg7s_128_3, hc_reduce_dn) → hc_upmix2r (recomputes hs · rs · (1 + w)).
**Math.** x_s = h_s + g_s · o (inject; g_s = 2σ(inj_s / hc), o = the block output row, 2,560), r_s = rsqrt(|x_s|² / h +
eps), xn_s = x_s · r_s ⊙ (1 + w_s). down = Σ_s r_s · (x_s · W'_sᵀ), W'_s = W_s ⊙ (1 + w_s) (merged once per layer,
kept in pf_w16). With the split-K = 4 aligned to the 4 streams (K chunk 2,560), each split's partial is x_s · W'_sᵀ and
the reduce applies r_s. |x_s|² = Σ h² + 2 g Σ h·o + g² Σ o² — three dot products per (token, stream).

**Port (staged).**
1. Value-range check first: the GEMM would read raw residual values in f16 — log max |hs| per layer on the KL corpus
   and a 32k prompt (a debug reduction behind BESPOKE_PF_HS_RANGE). If any |x| ≥ ~3e4 (f16 limit 65,504 with headroom
   for the products), use bf16 operands (bf16 MMA, same rate on this card) and accept the KL cost, or stop here.
   **Done (L-207 range check, KL corpus, 4 cases):** max |hs| after the inject 22.9 (layer 47), 0.2-0.6 in layers
   0-1: no f16 overflow, but early layers sit near f16's subnormal range (< 6.1e-5 loses bits) — the raw-value A tile
   gets an exact power-of-two prescale per layer (2^k chosen from the layer's range so max |x| · 2^k ≈ 2^12), undone in
   the reduce (r_s · 2^-k). bf16 not needed.
2. Stage A (inject kept): hc_norm16 → a lighter kernel that only applies the inject and writes hs + the per-(t, s) sum
   of squares (no xn); GEMM split 4 reads hs (f32 → f16 / bf16 in the A-tile load: ld.global float4 → cvt → st.shared,
   replacing cp.async for A); hc_reduce_dn applies r_s per split. Saves the xn write (21 MB) and read; adds the f32 read
   (+21 MB): DRAM-neutral, but one pass less latency — measure; continue only if positive.
3. Stage B (inject folded): GEMM reads h (old hs) and o; per-split partials of h_s · W' and o · W'_s (a second small
   GEMM: o [T][2,560] @ W'_s — 4 × [2,560 × 324]); reduce: r_s · (P_h + g_s · P_o); upmix computes x_s = h_s + g_s · o
   on the fly and writes the updated hs (it reads hs anyway). Removes hc_norm16 entirely: −hs read 42 MB, −xn 42 MB.
4. Split 4 vs today's 6: 8 × 3 × 4 = 96 blocks (under one wave) — the HC GEMM at split 4 measured 84 + 7 ms vs 61 + 10
   (L-205 table); stage B must win that back.

**Numerics.** Different rounding (raw-value operands, merged weights, folded inject): KL-gated.
**Toggle.** BESPOKE_PF_HC_FOLD=0 / A / B.
**Gate.** pfab KL; served fresh pf8k / pf32k A/B ×2; kprof HC chain sum. Expected (stage B): HC chain per micro-batch
~427 → ~330 µs (ncu) ≈ −0.3 s per pf32k. High effort; after HC1 / HC2.

**Re-evaluation after HC2 (L-207, 2026-11-18).** hc_norm16_v runs at its DRAM floor (~105 MB in 108 µs). Stage B: the
folded inject needs o · W'_s for 4 streams (o [T][2,560] @ [2,560 × 4 · 324]: as many FLOPs as the down GEMM, ~+60 µs)
and the upmix must read o and write hs (+52 MB, ~+55 µs) — more than the removed norm (108 µs): net ≈ +30 µs per call.
Not built. **Stage A′ (replaces A, bit-identical):** the norm kernel keeps the inject and rs but writes no xn; the
GEMM's A-tile load reads hs (f32) and forms f16(h · rs[t, s] · (1 + w[s · h + k])) — hc_norm16's own expression — in
registers (a 32-wide k tile never straddles a stream: 2,560 % 32 = 0). No prescale, no merged weights, same values.
hg7: A register-staged (loaded one iteration ahead, converted and stored into the stage buffer where cp.async used to
write it), B stays on cp.async. Bytes: −21 MB written by the norm, +21 MB read by the GEMM (DRAM 45 % there).
Expected −10-20 µs per call; gate: pfab byte-identical, kprof norm + GEMM sum.
