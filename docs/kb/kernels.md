# Decode GEMV, EXL3 kernels, rotations, prefill GEMMs

EXL3 weights are trellis-coded, with Hadamard rotations on the input and output sides. Decode is GEMV over few rows
(T = 1 plain, T ≤ 5 verify); prefill is GEMM.

## Decode GEMV
- **Bit width as a template parameter (v9):** ADOPTED (L-019). Finding: a load-only twin reached ~720 GB/s while the
  real kernel ran 430–460 GB/s (L-011): decode work, not loads, was the limit.
- **Tensor-core GEMV (v11):** ADOPTED (L-025: 17.6 → 16.2 ms per token at T = 1; verify T = 4 50.8 → 35.2 ms per call).
- **Per-shape kernel choice** (gemv15 for expert gate + up, gemv16 for the rest; bit-identical): ADOPTED (L-110),
  after a harness with ceilings (load-only, decode-only, stream) showed the expert GEMVs bound by their access pattern
  (L-108, L-109).
- **REJECTED:** several 16-column tiles per block (L-024), deeper prefetch (v5, L-012), loop-overhead cut (gemv12,
  L-108), gemv13 / gemv14 (L-109).
- **Pitfall:** a faster GEMV in isolation can lose end to end (cache, launch order). Confirm with ms per round.

## Rotations (Hadamard)
- **Input rotation fused into the GEMV:** REJECTED (L-017): every workgroup redoes the rotation (20.3 → 22.7 ms).
- **Output rotation fused into the v11 GEMV:** REJECTED (L-106): bit-identical, 2–3 % slower per round.
- **Decode warp rotations / one warp per 128-chunk:** neutral, REJECTED (L-049, L-111).
- **Prefill rotations by warp shuffles:** ADOPTED (L-048, byte-identical).
- **Rule:** cut kernel count where work isn't duplicated (L-017 verdict).

## Prefill GEMMs
- **Tensor cores + expert pool during the mixers:** ADOPTED (L-027: 8k prompt 590 → ~1,100 t/s across steps).
- **ncu-driven round:** split-K target 164 → 492 blocks (L-061); gate + up in one launch (L-062); rotations + SwiGLU
  fused (L-063); cp.async activation slabs (L-081, neutral, kept); trellis words staged in shared memory (L-087);
  ldmatrix.x4 activation fragments (L-094); 8 warps a block sharing one slab (L-095 / L-096). All bit-identical.
- **REJECTED:** 128-row / 128-token tiles (L-050, L-053, L-099 — the third time), f16 slab accumulation (L-074),
  GEMM v3 with shared decode (L-078), 64-register / 8-blocks-per-SM variant (L-082).
- **When it pays:** follow the stall reasons ncu reports, one at a time; re-check after each change, since the top
  stall moves.

## Graph hygiene (decode / verify)
- **Rule** (engine/SPEC.md "Graph hygiene"): no new D2D copy nodes in decode / verify graphs; producers write into
  their destinations. Removing copies and kernels was worth ~3 ms per round in total (W10 / W11 / W12, L-116–L-118).
- **Dense-weight packing (wtype 5):** exact, no speed gain → OPT-IN (L-115).

## GGUF prefill dense GEMM (L-146 → L-162 → L-164)
- **CUTLASS features in our own kernel** (no cuBLAS link): per-thread precomputed offsets, the next stage's cp.async
  split across the warp MMA steps, vector epilogue (hg5, L-162: +5-9 % isolated, bit-identical); hg7 tile family
  (L-164: beats cuBLAS on 6 of 7 real prefill shapes isolated). ADOPTED. Bench real shapes (mostly M = 1024
  micro-batches) round-robin after a thermal warm-up: back-to-back runs favour whichever runs first on a 280 W card.
- **Strata's Q6_K decode MMVQ** port: equal to ours in isolation (L-156), not wired; the decode dense gap is in-engine.

## CPU expert kernels (GGUF)
- AVX-VNNI i-quant rows, decoded once per 32 values for all verify rows (already Strata's scheme); gathered IQ3_XXS
  decode ADOPTED (L-163). `target/release/cpu_gguf_bench` measures them on real expert shapes streamed from RAM.
- **At the hardware limit (cpu L-002, cuda L-168):** one core spends 8.75 cycles per 32-value IQ3_XXS sub-block at one
  row vs 8.30 for the decode alone (two gathers: `vpgatherdd` 4.4 + `vpgatherdq` 3.3 cycles on Golden Cove); per extra
  row 1.5 cycles. Five threads sit at the roofline knee (one thread needs ~7.6 GB/s, DRAM gives ~40). Ours = Strata's
  per core (205 / 222 / 261 µs vs 194-230 / 228 / 256 at 1 / 2 / 3 rows).
- **What got it there:** decode monomorphized per type (no runtime type `match` / `OnceLock` per sub-block); one
  sub-block decoded at a time and applied to every row; f32 vector accumulators with one hsum per row; Strata's
  per-block prefetch 2 KB ahead; `vpdpwssd` in `asm!` (see pitfall); pipelined pool pass (no gate/up → down barrier, h
  quantized once per job: −4 % served).
- **Pitfall — LLVM and VNNI:** `_mm256_dpwssd_avx_epi32` is lowered to `vpmaddwd` + `vpaddd` (two port 0/1 uops instead of
  one), after which the scheduler hoists all eight gathers of a super-block with spills: +15-30 % on the row kernel.
  Keep `vpdpwssd` in `asm!` (opaque, one uop). `vpdpbusd` has no split form and is safe as an intrinsic. Always read the
  disassembly of a hot SIMD loop next to the reference's (GCC kept Strata's loop as written).
- **Pitfall — measure the bench's premise:** "the down phase is DRAM-bound, prefetch its weights during the compute-bound
  gate/up" (BESPOKE_CPU_DNPF) made gate/up +22 µs and down no faster: both phases share the same DRAM ceiling at five
  threads. Check per-thread busy (BESPOKE_POOL_STATS) and the stream ceiling (`tools/parity/cpu/stream.c`) first.
- **Worth of a faster CPU tier:** BESPOKE_CPU_FAKE_US sweep — hidden up to ~50 µs per expert, then ~0.02 ms per round per
  µs per expert; the tier now costs ~1 ms per round in total. Measured but not built: 6th core −11 % (needs the GPU host
  thread to compute while waiting, Strata's design), SMT −3.5 %, one gather from a 16 KB signed [sign nibble][grid]
  table −4 % decode / −17 % per-row ops. Rejected: signs by pdep + parity (vector ports are the bound, +9 %).
