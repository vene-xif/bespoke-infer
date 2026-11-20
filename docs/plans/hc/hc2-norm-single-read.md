# HC2 · hc_norm16_rows: one read of the row, vectorized, register-resident (FlashInfer's fused add-RMSNorm design)

**Measured** (ncu, code_4097, a call without inject): 153 µs, dram read 42.0 MB, write 18.8 MB (xn f16), DRAM 44 %,
occupancy 64 %. With inject (`out` given) it also writes hs (42 MB). Floor at ~85 % of 936 GB/s: ~76 µs without
inject, ~130 µs with.

**Ours (source).** kernels/prefill.cu `hc_norm16_rows` (370): one 1,024-thread block per (token, stream), 2,560 f32 per
row = 2.5 values per thread, scalar loads; pass 1 reads xs (+ out · 2σ(inj / hc)) and writes hw, sum of squares;
pf_bsum (349: warp xor tree, then a serial sum over 32 warps); pass 2 re-reads `rd` (= hw or xs) from global
(L1 / L2) and writes xn f16. Launch src/prefill.rs 1060: grid (t · hc), HC_NORM_THREADS.
**Reference (source).** FlashInfer include/flashinfer/norm.cuh `FusedAddRMSNormKernel` (fetched to
/mnt/barbara/bespoke/ref/flashinfer/norm.cuh): vec_t 16-byte loads, block = d / vec threads (≤ 1,024), pass 1 adds,
squares, stores the residual and stages x in shared memory, warp xor reduce + one-warp cross-warp reduce, pass 2 reads
x from shared memory (not global).

**Port.**
1. New kernel `hc_norm16_v` (keep the old one): 640 threads per (token, stream), one float4 of the row per thread held
   in registers (2,560 / 4 = 640): load xs (+ out, the token's out row read once per block via float4), add the inject,
   store hw (float4) when `out`, square-sum in registers.
2. Reduce: warp xor tree, 20 warp sums through shared memory, one warp sums them (FlashInfer's order).
3. Write xn as f16 (two half2 per thread, 8-byte stores) from the registers: no second global read.
4. rs[g] written by thread 0 as now.
5. Optional (measure separately): one block per token for all 4 streams (2,560 threads is too many → 4 × 160 threads
   × 4 float4) so `out` is read once per token instead of 4× (L2 hits today; DRAM-neutral).

**Numerics.** The sum order changes (per-thread float4 partials, then FlashInfer's warp order) → not bit-identical:
KL-gated (pfab), as the other re-ordered sums (spread 0.1485-0.1561).
**Toggle.** BESPOKE_PF_HCNORM_V=0 (old kernel).
**Gate.** pfab KL; ncu dram bytes unchanged, time 153 → ≤ 100 µs (no inject) / 155 → ~130 (inject); kprof
hc_norm16_rows sum. Expected ≈ −0.1 s per pf32k.
