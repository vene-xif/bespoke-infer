# Plan: `mmv6_ksplit.comp` — Dense Decode K-Split GEMV (`KS ∈ {2, 4}`) + RX 6900 XT Micro-Benchmark (P3)

## Strict File Ownership (DO NOT EDIT ANY `.rs` FILES!)
- Create ONLY: `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mmv6_ksplit.comp` (plus throwaway test in `/tmp/`).
- Other workers are concurrently editing `gpu.rs`, `tune.rs`, `engine.rs`, `mmv6_moe_dedup.comp`, and `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gemm-mmq-v5-isa-analysis.md`. Do NOT touch any `.rs` files or existing shaders.

## Objective
Implement **P3 (§3.2)** of `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-decode-playbook.md`: a K-split dense decode GEMV shader (`KS ∈ {2, 4}`) that multiplies active waves on `q` (`M=3072, K=2304`), `gate` (`M=3072, K=2304`), and `o` (`M=2304, K=3072`) from ~3.6–4.8 waves/CU to ~7.2–19.2 waves/CU, writing `KS` partial outputs `partial[row_batch * KS + slice][m]` so the downstream consumer (`qkvr`, `attn_merge`, `conv`) can sum the `KS` floats with zero extra `ksum` dispatch!

## Reference Files to Read First
1. `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-decode-playbook.md` (§3, lines 348-410)
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mmv6.comp` (exact dense formats `F32=0, BF16=1, Q8_0=2, Q4_K=3, Q5_K=4, Q6_K=5, IQ4_NL=10, NVFP4=11`)

## Exact Shader Specification
- Specialization constants:
  - `0: FMT`, `1: G` (`K/32`), `2: TLDS`, `3: WAVES`, `4: WG` (`64*WAVES`, `local_size_x_id=4`), `5: UNR`, `6: XLDS`, `7: RPW`, `8: KS` (`2` or `4`).
- Grid: `(M.div_ceil(RPW * WAVES), n_rows, KS)` where `gl_WorkGroupID.z` is the K-slice `s ∈ [0, KS-1]`.
- Contiguous K-slice range:
  - Total 32-element groups `G = K / 32` (`72` for `K=2304`, `96` for `K=3072`).
  - Slice `s` owns groups `[g_lo, g_hi)` where `g_lo = (s * G) / KS`, `g_hi = ((s + 1) * G) / KS`.
  - Check divisibility: `72` is divisible by 2 (`36`) and 4 (`18`), and for `Q4_K`/`Q5_K`/`Q6_K` superblocks (256 elements = 8 groups), `72 = 9` superblocks (`KS=3` divides 9, `KS=2`/`4` straddle 1 superblock which `mmv6.comp`'s group-indexed `dotu` already handles cleanly!).
- Each slice `s` uses `mmv6.comp`'s exact per-group `dotu` + `subgroupShuffleXor` reduction and writes `partial[(row_idx * KS + s) * M + m]` (contiguous `[n_rows][KS][M]` layout, so each row's `KS` slices are cleanly separated by `M` floats and row-count invariant!).
- **Verification & RX 6900 XT Micro-Benchmark (`/tmp/ksplittest.c`)**:
  1. `glslc -O --target-env=vulkan1.3 -Ibespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders` + `spirv-val --target-env vulkan1.3`.
  2. Run a standalone RX 6900 XT test (`/tmp/ksplittest.c`, safe while `:8088` is up) comparing `mmv6.comp` vs `sum_s mmv6_ksplit.comp` on:
     - `Q8_0` (`M=3072, K=2304`, `q`/`gate`) and (`M=2304, K=3072`, `o`)
     - `Q6_K` (`M=3072, K=2304`) and `Q4_K` (`M=3072, K=2304`)
  3. Assert relative L2 error `< 1e-6` (pure FP reassociation only, 0 NaNs).
  4. **Micro-benchmark** `mmv6.comp` (baseline `WAVES=4/8`) vs `mmv6_ksplit.comp` (`KS=2, 4`, `WAVES=2, 4, 8`, `XLDS=0, 2`) on cold-ish rotating buffers (or 8-16 dispatches) on RX 6900 XT and report the exact µs/dispatch and effective GB/s!
