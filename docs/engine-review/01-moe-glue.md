# Engine review 01 · MoE glue in the verify round (2026-11-14)

Secondary-session review of the CUDA core (`bespoke-infer/cores/vene-flashnext-cuda`), MoE element. Scope: the work
around the expert GEMVs in a verify round, not the GEMVs themselves (L-108 … L-110 cover those). Every change here is
exact: same per-expert, per-row arithmetic; only launch shapes, where buffers are written and which kernel computes
what. WORKPLAN item: D.S.W10.

## Evidence

Event profiles already on VENE (`/mnt/barbara/bespoke/sim/misswait/deep32k-blk2-r1.log`, `sim/ph/default.log`;
BESPOKE_PROF=ev, greedy, 92–93 % expert hit rate). Run before gemv15/16 (L-110) and q8 KV, so absolute numbers moved;
the structure did not. ms per verify round:

| what | marks | deep32k | default |
|---|---|---|---|
| phase 0 (resident experts + shared) | v_gu_rot_in, v_gu_gemv, v_mid, v_dn_gemv, v_dn_rot_out | 8.72 | 9.85 |
| phase 1 (staged misses) | the same with `_p1` | 1.97 | 1.77 |
| routing + descriptor build | u_route_desc | 1.11 | 1.20 |
| exposed miss-copy wait | u_wait | 0.95 | 0.51 |
| tail (shared gate, combine, 4 D2D copies, inject) | m_moe | 0.83 | 0.89 |

Phase 1 handles ~2 staged experts per layer (~7 % of the unique experts) but costs ~20 % of phase 0. Work-proportional
it would be ~0.6 ms; the rest (~1.2–1.4 ms per round) is fixed cost:

- Every phase-1 kernel launches the full phase-0 grid and nearly every block exits on the `phase` check: `rot_in_xb`
  grid (20, 2·U·T) ≈ 6,500 blocks at T = 4 to rotate ~2 experts' inputs (0.33 ms per round); `moe_mid` and
  `rot_out_rows` likewise (0.20 / 0.22).
- The GEMVs run splits = 1 (`exl3_splits(22, 2560, 640)`: 880 base blocks ≥ the 656 target), so a phase-1 gate/up
  block walks all 160 k-tiles alone (0.57–0.76 ms per round, ~15 µs per layer). Splits must stay the same for both
  phases (an expert's arithmetic may not depend on its residency), and L-109 found forced splits 2 / 4 slower on
  phase 0, so the split count is not the lever. Fewer blocks is.

## M1 · Compacted phase 1 (largest; expected −0.8 … −1.2 ms per round)

Today `moe_desc_uniq` gives every unique miss a staging slot (`atomicAdd(stage_ctr)`, ≤ n_stage = 160 per step) and
marks its descriptors phase 1; the phase-1 launches reuse the phase-0 grids.

Change (verify dedup path first; the single-row `moe` path later, its phase-1 grid is already small: 2·11 tables):

1. `moe_desc_uniq` (kernels/flashnext.cu) caps staged experts per layer at `P1_MAX` (Engine-wide, set at load,
   BESPOKE_P1_MAX, default 8; part of the graph shape): the first `P1_MAX` unique misses in slot order are staged as
   now; later misses get `sr = -1`, phase 0 (the existing zero-copy fallback: their descriptors keep the pinned-store
   pointers and the phase-0 GEMV reads them over PCIe, as when staging slots run out). It also writes a compact map:
   `p1_j[P1_MAX]` = uniq slot of the k-th staged expert (-1 unused), `p1_n`. Overflows are counted in a device
   counter (reported under BESPOKE_STAGE_STATS).
2. A `jmap` argument on the five phase-1 kernels (new entry points sharing the bodies, so the phase-0 / dense
   signatures and SASS stay as they are): `rot_in_xb`, `batch_gemv15`, `moe_mid`, `batch_gemv16`, `rot_out_rows`.
   With `jmap`, block row `by` maps to the real descriptor `j = jmap[by]` (exit if -1) and every index (`xb`, `part`,
   `y`, `desc`) uses that `j` — so outputs land exactly where the full-grid launch puts them and `combine_uniq` is
   unchanged. Gate+up tables: `jmap` lists gate slots `j` then up slots `U + j` (2·P1_MAX entries); rows `e = j·T + r`
   for the rotation kernels (`by / T` → j, `by % T` → r). Grids: y = 2·P1_MAX (·T for rotations) instead of 2·U (·T).
3. `moe_multi_dedup` (engine/src/flashnext.rs ~4347): phase 1 launches the jmap kernels with the compact grids;
   phase 0 unchanged. BESPOKE_P1_COMPACT=0: today's launches.

Exactness: per expert, the same body, splits, tiles, order; only the block → descriptor mapping changes. A staged vs
zero-copy expert reads the same bytes. Outputs bit-identical as long as no layer overflows; an overflow changes nothing
numerically either (zero-copy is the same arithmetic), only speed.

Interaction to check: with BESPOKE_ADMIT_STAGED=1 (VENE config, L-092) only staged experts are admitted, so an
overflowed miss is not admitted that round — the cache learns it a round later. Pick P1_MAX from the measured
distribution of staged misses per layer per round (sweep 4 / 8 / 16; target overflow < 1 % of layer-rounds).

Gate: kd.sh fingerprints identical (8k / 32k), overflow rate, ms per round A/B interleaved, then ks.sh sampled.
Pre-check (profiling session): nsys per-kernel durations of the five `_p1` launches at the current build, to confirm
the fixed-cost share before building.

## M2 · Routing + descriptor build (expected −0.2 … −0.5 ms per round; measure first)

`u_route_desc` is ~24 µs per layer on the critical path: router GEMV (`gemv_rows_vt_T`, 512 × 2560 packed), then
`route_topk2` (T blocks), then `moe_desc_uniq` (one block of 128 threads: dependent global loads idx → resid →
sdesc → descriptor writes), then the event fork to the copy stream for `moe_stage`.

1. Per-kernel split from nsys (profiling session) before choosing.
2. Likely change: fold `route_topk2` into `moe_desc_uniq` (one block of 512 threads does the T rows' top-k with
   route_topk2's exact selection and weights, then the dedup / descriptor build in the same block): one launch fewer
   per layer and no idx / wts round trip through global memory. Bit-identical (same selection code).
3. If `moe_desc_uniq` itself dominates: prefetch `resid` / `sdesc` for all T·nr candidates in one coalesced pass
   before the serial parts, and drop the O(nq²) first-occurrence scan for a 512-entry shared bitmap.

Gate: fingerprints identical; ms per round.

## M3 · Tail cleanup (expected −0.25 … −0.4 ms per round)

1. **No D2D record copies.** `moe_multi_dedup` ends with four `memcpy_dtod` per layer (`flashnext.rs:4444–4449`, 192
   graph nodes per round): `idx`/`rec` → `route_idx`/`stage_rec` (last row) and → `route_all`/`rec_all` (all rows).
   Pass `route_all` / `rec_all` slices as the route / desc kernels' outputs (`idx` and `rec` are already [row][nr],
   the same layout as a layer's `route_all` slice), and make `cache_collect` take the last row from `route_all` /
   `rec_all` when `route_rows > 1` (the `route_idx` / `stage_rec` copies then go). Single-row path unchanged.
2. **Shared-expert gate as row 512 of the router.** At load, concatenate `mlp.gate.weight` [512][2560] and
   `mlp.shared_expert_gate.weight` [1][2560] (both f16 holding bf16 values) and pack the 513-row tensor with `pack13`
   (its self-check covers it). Decode: one `gemv_t` / `gemv` over 513 rows (still `whole = out < 1024`, one block per
   row: per-row reduction unchanged → bit-identical logits and gate); `route_topk2` / `route_topk` get a row stride
   argument (513); `combine_uniq` / `moe_combine` read the gate at column 512. Saves one launch per layer (48 per
   round + the MTP layer). Prefill: `dense_rows` decodes wtype 5 to an f16 scratch anyway; decode the merged tensor
   once and run the router GEMM on rows 0..511 and the shared gate on row 512 as two views of that scratch, so the
   prefill GEMM shapes (and split-K) stay exactly today's.

Gate: fingerprints identical (decode and prefill); ms per round.

## Order and totals

M1, then M3 (small, exact), then M2 after its measurement. Together ~1.3–2.1 ms per round, i.e. ~0.5–0.9 ms per output
token at ~2.4 tokens per round (Strata study 01: 2.06 drafts per round at 0.70 acceptance), against the 2.3 ms per
token gap at 8k.

Not in scope here: the expert GEMV body (decode-bound, L-108 … L-110), int8 activations + dp4a (numerics change,
KL-gated, D research), CPU tier (Phase 3).
