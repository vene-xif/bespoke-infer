# HC4 · Decode: losslessly packed HC weights (pf3z) — only if the HC kernels are DRAM-bound at decode

**Prior result.** cuda L-115: dense packing (wtype 5, the hcpk13 / pk4 rung, 83 % size) of the HC weights for decode —
bit-exact, no speed gain: "the HC / router / gate kernels are latency- and L2-bound, not DRAM-bound". VRAM −250 MB.
**Research.** ZipServ (ASPLOS '26; its layout is our pf3z rung): fused decode in the GEMM / GEMV mainloop, gains in
memory-bound decode; quant-study 06: pf3z 70 % size, GPU decode 411-468 GB/s (faster than a copy on the 3090).

**Ours (source).** Decode HC: src/flashnext.rs gated_residual_fused (4353: hc_inject_norm, then hc_v3 / rows kernels
for down / up / inject) — weights bf16 / f16 per HC: down 6.6 MB, up 6.6 MB, inject 0.08 MB; 96 HCs ≈ 1.27 GB read per
decode step if not cached → ~1.4 ms at 936 GB/s of a ~24 ms window.

**Plan.**
1. Measure first (no code change): node trace of a greedy 8k decode window; sum the HC kernels per window and their
   dram__bytes (ncu on one window). Proceed only if HC weight DRAM time ≥ 1 ms per window AND the kernels run ≥ 70 % of
   DRAM bandwidth (otherwise L-115's verdict stands).
2. If so: pf3z decode inside the HC rows kernels' weight loads (decode 32-value groups in registers: 3-bit window codes
   + escapes, tools/bf16pack's GPU decoder), weights packed at load (bit-exact, no new files).
**Toggle.** BESPOKE_HC_PACK=pf3z. **Gate.** dbench 384/384 identical; served dec8k / dec32k A/B ×2.
**Expected.** ≤ −0.4 ms per window (≈ 1.5 %) at best; likely nothing (L-115).
