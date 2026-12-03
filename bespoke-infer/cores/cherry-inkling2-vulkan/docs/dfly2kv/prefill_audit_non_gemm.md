# Prefill Non-GEMM Audit - cherry-inkling2-vulkan (RX 6900 XT, gfx1030)

Baseline: commit 680e8c0, n=2048 chunk, 1,658 tok/s, 1,182 ms GPU for 2048 tokens.
AUX_PROF=1 non-GEMM total 181.2 ms (15.3%) + ~28 ms host/submit gap.

## Hardware roofline (gfx1030)
- GDDR6: 507 GB/s. Infinity Cache 128 MB. FP32 23.0 TFLOPS, FP16 46.1 TFLOPS.
- LDS 64 KiB/WGP, 256 VGPRs/SIMD, wave64.

## Method
Bytes/FLOPs per kernel family from shader source + engine visit count (48 visits/pass, n=2048, D=2304, FF=1152, top_k=8, n_exp=128). Theoretical ms = bytes / 507 GB/s (cold) or FLOPs / 23 TFLOPS. Actual from AUX_PROF.

## Per-kernel roofline (n=2048, full pass)

| Kernel | Actual ms | Cold-mem theory ms | Compute theory ms | Ratio | Bound |
|---|---|---|---|---|---|
| ctrl_down | 26.10 | 14.49 | 10.08 | 1.8x | mem+dispatch |
| ctrl | 21.48 | ~25.0 | ~0 | 0.9x | mem (near roof) |
| ctrl_gf | 19.50 | ~14.7 | ~0 | 1.3x | mem+dispatch |
| conv | 31.04 | 17.87 | ~0 | 1.7x | mem+idle WGs |
| mix_a | 28.64 | 10.25 (half of mix) | ~0 | 2.8x | mem+dispatch |
| mix_b | 15.79 | 10.25 (half) | ~0 | 1.5x | mem |
| situ_q8 | 13.05 | 33.06 (cold)/cached | ~0 | 0.4x (cached) | occupancy |
| router | 9.92 | 0.11 | ~0 | 90x | algorithm/occupancy |
| x_quant | 8.11 | 7.04 | ~0 | 1.15x | mem (near roof) |
| moe_route | 2.65 | 0.006 | ~0 | huge | dispatch overhead |

## Root causes

### R1. ctrl_down uses decode-shaped chunked mat-vec in prefill (engine.rs controls()/control_stages(), ~4480-4720; K::mmv_l ~2134)
NB<=16 tokens/dispatch => ~128 dispatches per control set per visit x 48 visits. Weight [64x4608] F32 re-read each dispatch.

### R2. ctrl_gain/forget (ctrl_gf) chunked mat-vecs AND not grouped in prefill (engine.rs ~4700: `let gf_grouped = !k.pf();`)
Two separate mmv_l calls instead of one grouped dispatch. [D,64] F32, output-dominated (18.9 MB/dispatch).

### R3. conv mode-1 commit launches n rows but only row 0 commits (engine.rs conv_mode ~4767-4790; conv.comp mode 1)
grid.y=n (2048) but shader commits only `if (i == 0)`. 2047/2048 WGs early-return per conv. 2 convs/visit x 48 = 96 dispatches x 9x2048 WGs.

### R4. mix_a/mix_b two passes with global `part` buffer (engine.rs mixes() ~2960-3050; mix_a.comp, mix_b.comp)
mix_a writes [rows][9][60] (4.4 MB/visit) to global; mix_b reads it back. 9 WG/row x2 passes. No fusion for prefill (deadend only batch-1).

### R5. situ_q8 workgroup size 256 but only 144 active threads (shaders/situ_q8.comp)
`i=t*8`, `if (i >= p.F) return;` with F=1152 => t>=144 returns. 112/256 threads idle (44% waste).

### R6. router is 90x off memory roofline (shaders/router.comp; engine.rs ~4250-4280)
Grid (n,1,1)=2048 WGs/visit, 8 rounds of subgroupMax/ballot/shuffle over 128 experts with sigmoid. Memory tiny (1 MB/visit); compute/launch dominates.

### R7. x_quant runs 3 separate dispatches for 3 norms (engine.rs x_quant_pf ~2345-2370)
Three dispatches+barriers for cur/msg/gate norms. ~3 GB/visit, near roofline.

### R8. System-level host/submit gap 28 ms (engine.rs run_cb/segment_cb ~4905-5500; gpu.rs)
Per-chunk record+submit+wait; redundant group barriers.

## Ranked proposals

### P1. Prefill GEMM path for ctrl_down (and ctrl_gain/forget) - save ~16-20 ms
- Files: engine/src/engine.rs controls()/control_stages() (~4480-4720), K::mmv_l (~2134), K::gemm (~2409).
- Root cause: R1/R2 decode-shaped chunking.
- Change: when k.pf(), dispatch k.gemm() (F32 weights) for ctrl_down and ctrl_gain/forget instead of mmv_l/packed/ks8, processing all n rows in one dispatch. Group gain+forget.
- Roofline: ctrl_down 26.10->~8-10 ms; ctrl_gf 19.50->~6-8 ms.
- Risk: F32 accumulation order changes -> tiny logit diffs; spec-check re-baseline. Accuracy relL2 ~1e-7. VRAM: none (ks=1, no gsplit).
- Decode safety: gate on k.pf() only.

### P2. Fix conv mode-1 commit dispatch grid (idle workgroups) - save ~10-15 ms
- Files: engine/src/engine.rs conv_mode() (~4767-4790); shaders/conv.comp mode 1.
- Root cause: R3.
- Change: when only==1, grid.y = number of sequences in chunk (from tick), not n. Or dedicated commit dispatch grid (C/256, n_seq, 1).
- Roofline: conv 31.04->~20-22 ms.
- Risk: low; commit() math unchanged, bit-identical. Need multi-seq handling via row_seq/row_r0.
- Decode safety: decode uses mode2 path (n<=CTL_GROUP).

### P3. Fuse mix_a + mix_b for prefill into one dispatch - save ~15-20 ms
- Files: engine/src/engine.rs mixes() (~2960-3050); shaders/mix_a.comp, mix_b.comp; new mix_fused.comp.
- Root cause: R4.
- Change: prefill-only fused kernel computes phase1 partials into shared memory and reduces to output, avoiding global part and one dispatch. Gate on k.pf()/large n; keep existing for decode.
- Roofline: mix total 44.43->~22-25 ms.
- Risk: shared mem 9x60 floats=2.16 KB. Bit-identity must be verified (reduction order). VRAM: minor.
- Decode safety: decode path untouched.

### P4. Fix situ_q8 workgroup utilization - save ~5-6 ms
- Files: shaders/situ_q8.comp (local_size_x, i stride); engine/src/engine.rs dispatch grid.x.
- Root cause: R5.
- Change: local_size_x=192, i=t*6 (192*6=1152), blk=t>>2 (48 blocks >=36). 3 waves, 100% utilization.
- Roofline: situ_q8 13.05->~7.5 ms.
- Risk: low; bit-identical. VRAM: none.
- Decode safety: situ_q8 is prefill-only already.

### P5. Fuse x_quant for 3 norms into one dispatch - save ~2-3 ms
- Files: engine/src/engine.rs x_quant_pf() (~2345-2370); shaders/x_quant.comp.
- Root cause: R7.
- Change: one dispatch with three base-offset regions or multi-base variant; remove unnecessary intermediate barriers.
- Roofline: x_quant 8.11->~5.5 ms.
- Risk: low; bit-identical.
- Decode safety: gate on pf().

### P6. Reduce router cost via cheaper top-k / occupancy - save ~5-8 ms
- Files: shaders/router.comp; engine/src/engine.rs router dispatch (~4250-4280).
- Root cause: R6.
- Change: replace 8-round subgroup ballot with a two-pass partial sort or use 128 threads (one expert/thread) to reduce rounds. Or gate optimization to prefill.
- Roofline: router 9.92->~3-5 ms.
- Risk: routing accuracy; need bit-exact or spec-check re-baseline. VRAM: small.
- Decode safety: must preserve decode bit-identity or be gated to prefill.

### P7. Conv commit + mode0 fusion / barrier reduction - save ~3-5 ms
- Files: engine/src/engine.rs conv()/conv_mode() (~4730-4795); shaders/conv.comp.
- Root cause: R3 + two dispatches/barrier per conv.
- Change: for prefill, launch mode0+mode1 in same CB without extra barrier; reduce mode1 grid. Consider conv_precombine for n<=2048 if timeout allows (currently <=1024).
- Roofline: additional 3-5 ms on conv.
- Risk: conv_precombine at n=2048 may hit ring timeout (deadend: chunk-2048 non-MMQ). Keep gate unless MMQ. Accuracy: conv_precombine already bit-identical.
- Decode safety: prefill-only.

### P8. System-level: reduce host/submit gap via barriers/chunking - save ~5-10 ms
- Files: engine/src/engine.rs run_cb()/segment_cb() (~4905-5500); gpu.rs submit/wait.
- Root cause: R8.
- Change: remove redundant group_begin/end barriers where command order suffices; pipeline next-chunk recording; reuse cached CBs.
- Roofline: gap 28->~18-20 ms.
- Risk: correctness of barrier removal must be verified. VRAM: none.
- Decode safety: shared CB cache; must not break decode.

## Total estimated savings
P1+P2+P3+P4+P5 ~ 54 ms (30% of 181 ms non-GEMM). P6+P7+P8 ~ 15-23 ms. Combined ~70 ms (38% of non-GEMM), moving prefill from 1,658 to ~1,850-1,950 tok/s if GEMM time unchanged. Accuracy re-baseline required for P1/P3/P6; others bit-identical.

## Decode regression avoidance
All proposals gated on k.pf() or large n; decode path (n<=8, pf() false) retains existing kernels and chunking. P4/P5 prefill-only. P6 must preserve decode bit-identity or be gated. No VRAM increases except negligible. No changes to GEMM numerical paths.
