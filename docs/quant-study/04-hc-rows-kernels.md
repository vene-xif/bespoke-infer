# HC verify-row kernels at single-row cost (design; harness first)

2026-11-14, forked session, read-only analysis of `kernels/flashnext.cu` (`hc_down_inj_rows`, `hc_up_mix_rows`, the
rejected `*_rows2`, cuda LOG L-107). WORKPLAN: D.S.W0e. Not implemented; nothing measured beyond existing profiles.

## Symptom

Same weight bytes (~6.5 MB per kernel), but at verify T ≈ 3 rows: `hc_down_inj_rows` 15.7 µs and `hc_up_mix_rows`
16.5 µs vs single-row `hc_down_inj` 10.1 µs / `hc_up_mix` 10.5 µs; ~74 launches of each per round (~2.3 ms per round
together).

## Diagnosis (from the code; to be confirmed by brackets)

**`hc_down_inj_rows`** — grid `n_down + n_inj` = 324 blocks × 256 threads, one weight row (in = 10,240) per block, thread
→ 8-value slices strided by 256. For every slice each thread loads the slice of **all T activation rows** (2 × float4 per
row). Every block therefore reads the whole T × 10,240 f32 activation matrix: 324 × T × 40 KB = **13 MB (T=1), 39 MB
(T=3), 104 MB (T=8) of L2 traffic** against 6.5 MB of weights from DRAM. At an L2 bandwidth of ~2–2.5 TB/s (to measure)
T=3 costs ~16–18 µs — the measured 15.7. At T=1 the 13 MB hide under the weight stream (~10 µs). → **L2-bound on
activation re-reads**. D.2 (`hc_down_inj_rows2`, 4 rows per block) cut that traffic 4× but left 81 blocks (≤ 1 per SM,
8 warps per SM) → latency-bound, slower (22.5 µs).

**`hc_up_mix_rows`** — grid h / 8 = 320 blocks × 8 warps, one warp per output i, loop over the 4 streams **in sequence**
(row = s·h + i, in = n_down = 320 → 40 vectors of 8): lanes stride the 40 vectors (second pass 8 of 32 lanes busy), a full
5-shuffle tree per stream per row, sigmoid × normed per row. Dependent chain ≈ 4 × (loads → FMAs → 5 shuffles) per warp →
**latency-bound**; T multiplies the FMA and shuffle work inside the chain.

## Design

Both kernels change their per-row summation order, so to keep the engine's **plain-vs-speculative token identity**
(spec_eval "identical prefix") the new kernels must also serve T = 1 (one kernel family for every T; a row's arithmetic
must not depend on T or on which other rows are present). Not bit-identical to today's build → KL gate (expected equal).

### Down: rows × split-K tiles + deterministic last-block reduce

- grid (⌈R / HR⌉, KS), R = n_down + n_inj = 324; block 256 threads; knobs **HR ∈ {1, 2, 4}, KS ∈ {4, 5, 8, 10}**
  (sweep). With HR = 2, KS = 5: 162 × 5 = 810 blocks; K-chunk = 2,048 values = 256 vectors → one vector per thread.
- Thread j: vector v = chunk_start / 8 + j; loads the T activation vectors once (2 × float4 each), then for each of the HR
  weight rows `load_w8` (works for wtype 0 / 5 / int8) and FMAs into `acc[HR][T]` (≤ 2 × 8 = 16 floats at HR = 2).
- Activation traffic: ⌈R / HR⌉ × T × 40 KB → HR = 2: 6.5 MB at T = 1, 19 MB at T = 3 (half of today); HR = 4 quarters it
  (register pressure: acc 32 floats at T = 8 — the sweep decides).
- Block reduce per (row, t): warp tree + 8-warp smem sum (fixed order) → `part[ks][t][row]`.
- **Last-block reduce** (graph-safe pattern already used by `batch_gemv11o`): per row group an `int` counter;
  `__threadfence(); atomicAdd(cnt, 1)`; the block that sees KS − 1 sums its group's partials **in ks order**, applies
  SiLU(s / div) (down rows) or writes inj, and resets the counter to 0. Deterministic (fixed ks order), one launch.
- Single-row path (`gated_residual_fused`) switches to the same kernel with T = 1 (identity).

### Up: 4 streams in parallel per warp, activation in shared memory

- grid h / 8 blocks × 256 threads (unchanged shape); the block stages the T × 320 down rows into shared memory once
  (3.8 KB at T = 3, 10 KB at T = 8).
- Warp → output i; lane l → stream s = l / 8, sub-lane q = l % 8; each 8-lane group strides the 40 vectors (5
  iterations, all lanes busy), `acc[T]`, 3-shuffle reduction within the 8 lanes.
- Combine: lane q = 0 of each group computes `sigm(acc[t]) * normed[t·out + s·h + i]`; the 4 group leaders are summed
  in fixed stream order (shuffles from lanes 8, 16, 24 to lane 0), `/ hc`, lane 0 writes. Fixed order for every T.
- Same kernel for T = 1 (replaces `hc_up_mix`).

## Harness first (KERNEL-TUNING recipe)

Add an `hc` section to `gpu-gemv-bench` (or a sibling `gpu-hc-bench`): real HC weights of all layers rotated (cache-
honest), T ∈ {1, 2, 3, 4, 8}; brackets per kernel: (a) **weights only** (same loads, no activation reads), (b)
**activations only** (the activation reads of today's pattern), (c) stream of the same weight bytes; then the variants
(today, HR × KS grid, up-parallel), interleaved best-of-3. Confirms or kills the L2 hypothesis in minutes. Report % of
the weight stream for each T. Also measure with wtype 5 (W0c) since packing shifts the balance further toward the
activation side.

## Gates / expected

- Plain vs speculative identity (spec_eval identical prefix, greedy) — hard gate; KL vs BF16 within noise of today.
- Target: rows kernels ≈ single-row cost (~10–11 µs at T = 3) → ≈ −5.5 µs × ~148 launches ≈ **−0.8 ms per round**;
  single-row unchanged or better. Composes with W0c (packing reduces the weight side).
