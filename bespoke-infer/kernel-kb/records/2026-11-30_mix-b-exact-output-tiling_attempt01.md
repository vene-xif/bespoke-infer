---
task: Inkling-2 depth-mix phase 2 `mix_b.comp` (D = 2304, one wave64 WG with vec4 lanes, ns <= 6 state reads + nq <= 4 dst writes per row, deferred-conv commit block); replace the overlapping 36-tile output grid (grid.y = D/64, i = sl*64 + t*4) with the exact 9 x 256 tiling (grid.y = D/256, i = sl*256 + t*4) and drop the `(sl & 3u) == 0u` commit gate
platform: gfx1030 (cherry, RX 6900 XT, RADV NAVI21)
stage: refine
state: unknown (AUX_PROF audit: n = 1 dispatches sit on the ~5 us stamp floor = launch-bound; n = 4/8 run ~110 GB/s << L2 roofline = latency/instruction-bound on 4x redundant wavefronts + 36x coef recompute, not any listed class)
action: host-only grid change (mixes grid_b 36 -> 9 tiles, selftest mix_a_conv/mix32 grids) plus two shader lines (tile base sl*64 -> sl*256; commit gate `(sl & 3u) == 0u` removed, all 9 r == 0 tiles commit their own 256 channels); per-channel float math untouched
compiled: yes
correct: unknown (bit-exact BY CONSTRUCTION — coef/tot/osc are sl-independent per row and the 4 dropped duplicate writers wrote identical values; NOT GPU-run: zero-GPU task, selftest mix_a_conv/mix32 deferred)
tolerance: 0-bit-diff contract (existing mix_a_conv / mix32 selftest differential), not executed
latency_ms: unknown (zero-GPU task; audit projects 11.9 -> ~6-7 us/dispatch, mix_b 1.43 -> ~0.75 ms/verify at n = 4/8)
speedup_vs_baseline: unknown (projected ~1.9x on the verify mix_b aggregate)
verifier: glslc -O --target-env=vulkan1.3 mix_b.comp -o /tmp/mix_b.spv && spirv-val /tmp/mix_b.spv; cargo build --release --manifest-path Cargo.toml -p cherry-inkling2-vulkan (0 warnings, embedded .spv byte-identical); GPU gate pending: selftest filters mix_a_conv + mix32 (bitwise differential), then AUX_PROF verify profile
verdict: inconclusive
---

## Evidence

- Baseline (from the AUX_PROF audit in the task spec, v23 binary): 120 mix_b dispatches/step,
  1.43 ms/verify at n = 4, 1.40 ms at n = 8, 0.63 ms/step at n = 1 (5.25 us/dispatch = the stamp
  floor); ~90 MB touched per verify vs ~22 MB unique footprint = the 4x overlap.
- `glslc -O --target-env=vulkan1.3` + `spirv-val` green on the new `mix_b.comp`; the OUT_DIR .spv
  from `cargo build` is byte-identical to the standalone glslc output.
- Workspace release build clean, 0 warnings; binary relinked. No GPU run, no deploy, no service
  touch (zero-GPU task).
- Exhaustive `sl` audit in the shader after the edit: only uses are the WG-base (line 48) and the
  tile index (line 77); the commit branch no longer references `sl` at all. Host side: no
  `D / 64` grid remains (`const _: () = assert!(D % 256 == 0)` added at `engine.rs`, D = 2304 = 9*256).

## Why it worked or failed

The 64-lane vec4 rewrite put 256 channels per WG but stepped tiles by 64, so tiles
`c/64-3 .. c/64` all computed and wrote channel `c` for all `c >= 256`; the values were identical
(the softmax/Gram coefficients depend only on the row and `qi`, never on `sl`), so correctness held
while ~87.5 % of state loads, nw loads, dst stores and 27/36 of the coefficient recomputes ran for
nothing. An exact tiling needs 256-channel steps = 9 tiles of 64 lanes x vec4. The `sl & 3` commit
gate existed only to de-duplicate across the overlap; with the exact partition every r == 0 tile
commits channels `[sl*256, sl*256+256)` exactly once — same per-lane `commit()` calls, same loads
before stores within a thread. Wavefronts and stores per dispatch drop ~4x (n = 4: 144 -> 36 WGs).

## When to apply

Any wave64 + vecN output phase: tile width = local_size_x * vec_width, grid.y = D / tile_width.
Whenever consecutive tiles step less than the WG covers, the overlap multiplies loads/stores AND any
per-WG shared-memory prologue (here the whole softmax/Gram chain) by coverage/step.

## When not to apply

If the per-WG prologue cost dominates and the output traffic is negligible, overlap raised CU
coverage at tiny n (n = 1: 36 -> 9 WGs on 320 wave slots); here n = 1 is stamp-floor-bound anyway
(5.25 us/dispatch), and the honest lever for coverage is wave32 (mix32, Opt 3), not double-counted
wave64. Not applied to `mix_b_32` (already exact at 32-channel tiles) or the aux core.
