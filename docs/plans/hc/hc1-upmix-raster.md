# HC1 · hc_upmix2r: read the up-projection weights once per micro-batch (raster order)

**Measured** (ncu, code_4097, one 1,024-row call, L-205 build): dram read 85.4 MB, write 18.8 MB, 165 µs. Needed:
hs 41.9 MB (4 streams × 2,560 f32 × 1,024) + w_up 6.6 MB + down 1.3 MB + rs / wnorm ≈ 50 MB read; writes mixed f32 +
f16 + bf16 21 MB (matches). Excess ≈ 35 MB read.

**Ours (source).** kernels/gguf.cu `hc_upmix2r` (2397): grid (h / 32 = 80 column blocks, ceil(T / 128) = 8 token tiles),
blockIdx.x = column block (i0 = blockIdx.x · 32), blockIdx.y = token tile (m0). Mainloop: A = down [T][320] f32 →
f16 in registers (fetch_x / store_x), B = w_up rows {s · h + i0 .. +31 | s < 4} (128 rows × 320, 80 KB) by cp.async;
epilogue re-reads hs [t][s][i0..i0+31] (coalesced 128 B per warp and stream). Launch: src/prefill.rs hc16_rows (1098),
grid ((h / 32), t.div_ceil(128)), smem 40,960 (two blocks / SM).
**Cause.** x fastest: the 80 column blocks of token tile 0 run first, then tile 1 … — every token tile streams all
6.6 MB of w_up, 8 × 6.6 = 53 MB through L2 (lts 240 MB); with 42 MB of hs streaming past, L2 (6 MB) cannot keep w_up,
so most of it comes from DRAM again.
**Reference.** CUTLASS threadblock swizzle (include/cutlass/gemm/threadblock/threadblock_swizzle.h: tile index
remapping so that blocks sharing an operand panel run together) — here the shared operand is B (w_up), so the token
tiles of one column block must be adjacent.

**Port.**
1. Swap the grid roles: blockIdx.x = token tile (m0 = blockIdx.x · BM), blockIdx.y = column block (i0 = blockIdx.y · 32);
   launch grid (t.div_ceil(128), h / 32). The 8 token tiles of a column block then run back to back (2 blocks / SM,
   164 resident: ~20 column blocks in flight) and w_up is read ~once (6.6 MB).
2. Nothing else changes (per-element arithmetic, sum order): bit-identical.
3. Optional if (1) leaves excess: also check `down` (A) — 1.3 MB, read by all 80 column blocks (105 MB of L2 traffic):
   L2-resident, DRAM-neutral; leave.

**Toggle.** BESPOKE_PF_UPMIX_RASTER=0 (old order).
**Gate.** pfab byte-identical; ncu dram read ≈ 50 MB (from 85); kprof hc_upmix2r time; expected ~165 → ~115 µs per
call (DRAM 71 % → same bandwidth, 30 % fewer bytes) ≈ −0.15 s per pf32k.
