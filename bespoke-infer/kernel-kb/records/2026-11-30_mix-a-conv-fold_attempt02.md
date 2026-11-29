---
task: Inkling-2 speculative-verify depth-mix conv fold; conv.comp mode 2 (n = 1..8 rows of ONE sequence, static 4-weight / 3-state taps, L-006 hist) folded into mix_a.comp's 256-channel slice i = sl*256+t; D = 2304, CONV_C = 6656, state coff 2048 (post-attn) / 4352 (post-FFN), top_k = 4, flags 1/3
platform: gfx1030 (cherry, RX 6900 XT, RADV NAVI21)
stage: draft
state: launch-bound (one dispatch + its barrier epoch removed per fused conv; kernel work = conv rows + mix partials done in the same workgroup)
action: extend mix_a_conv.comp with the n in 2..8 single-sequence path: each channel lane loops r = r0..r0+nseq-1 (conv output, b.x write, L-006 hist captured once before the loop, per-row mix partials), then one state commit at the end; the n == 1 body is unchanged
compiled: yes
correct: yes
tolerance: bit-identical (0 differing float bits) on b.x[0..n], the committed state, the 11*CONV_C hist block and every n*60*9 mix_a partial
latency_ms: unknown (kernel not wired into engine.rs; no step or dispatch timing measured)
speedup_vs_baseline: unknown (plan projects -93 dispatches / -93 epochs; not measured here)
verifier: glslc -O --target-env=vulkan1.3 -Ishaders shaders/mix_a_conv.comp && spirv-val --target-env vulkan1.3; gcc -O2 /tmp/mix_a_conv_test.c -lvulkan -lm && /tmp/mix_a_conv_test (RX 6900 XT, RADV NAVI21)
verdict: inconclusive
---

## Evidence

- `glslc -O --target-env=vulkan1.3 -Ishaders` and `spirv-val --target-env vulkan1.3` clean for
  `mix_a_conv.comp`, plus the two reference shaders (`conv.comp`, `mix_a.comp`) rebuilt for the test.
- Push constants 176 B (the 164 B n = 1 layout plus `chist` at offset 168), under the device's 256 B
  `maxPushConstantsSize`; the mix prefix keeps `mix_a.comp`'s 0..84 layout and the first conv u64 lands
  at 88.
- Differential on the RX 6900 XT (`/tmp/mix_a_conv_test`, standalone C Vulkan harness): reference =
  `conv.comp` mode 2 dispatched grid 9x1 (the engine's `runs1` spec-verify layout: one workgroup loops
  all `nseq` rows and commits once) then `mix_a.comp` grid n x 9; fused = `mix_a_conv.comp` grid 1 x 9.
  All arms seed identically and compare `b.x[0..n]` (n*2304 f32), the state (3*6656 f32), the L-006
  hist block (11*6656 f32, sentinel beyond 3+nseq) and all `n*60*9` partials. Six cases, **0
  bit-differences in every buffer**: n = 1, 4, 8 x post-attn flags = 1 (residual add, coff 2048, nq 1)
  and post-FFN flags = 3 (routed-expert combine dn+rw plus residual, coff 4352, nq 3), `chist` enabled
  throughout. Reference b.x, state and hist confirmed changed; partials nonzero.
- The n = 1 fast path is unchanged and still bit-identical to `conv.comp` mode 2 + `mix_a.comp` (now
  including the hist write; the previous attempt only covered `hist = 0`).
- Harness note for reruns: the mix state slots are `[rows][ld]`, so the test's independent state buffers
  must hold `NMAXT * D` floats; allocating one row per slot produces a GPUVM fault at n > 1 (not a shader
  bug).
- No existing `.rs` file, shader or service was modified; the engine is not wired to the new path, so
  there is no step-level A/B yet.

## Why it worked or failed

Every conv stream is channel-local, so the 256-channel partition shared by `conv.comp` and `mix_a.comp`
lets one thread own channel `i` for every row of the run. Row j's conv inputs come only from `x`/the
routed combine (`xin`) or the pre-batch state (`past`), never from an earlier row's `b.x` output, so
interleaving the row loop with the mix partials cannot reorder a dependency. The residual read for row j
(`ldf(cy, j*ld+c)` when flags bit 0 is set) happens before that same slot is written; the mix consumes the
new value from the register when `st[s] == cy`, as at n = 1. The hist capture and the single commit reuse
`conv.comp` mode 2's exact body and order (capture all taps before the loop, commit after the last row).

The per-row mix reduction reuses the existing `red[4][60]` scratch, so a trailing `barrier()` after each
row keeps a fast subgroup from overwriting `red` while a slow one still reads it. Helper bodies are copied
verbatim from `conv.comp` / `mix_a.comp` to preserve RADV's FMA contraction (the same lesson as
`mmv6_proj_uber`: identical expression shape, identical bits, confirmed by the GPU differential).

## When to apply

Use for decode/speculative-verify visits with static taps (`hd == 0`), grid.x == 1, and a single
sequence of `n = tick_n(tick) = row_nseq(tick, 0)` rows, n in 1..8: the post-attn conv into the FFN depth
mix and the post-FFN conv into the next visit's attention depth mix. Bit-identical to `conv.comp` mode 2 +
`mix_a.comp` on this driver, including the L-006 hist.

## When not to apply

Do not dispatch with grid.x != 1 or for a batch holding more than one sequence: the kernel follows row 0's
sequence (`row_seq`/`row_r0`/`row_nseq`) and would leave the other rows' partials unwritten. Do not use
for n > 8 (the hist block has only 3+8 slots, matching `conv.comp` mode 2). Dynamic taps (`hd != 0`, the
K/V conv stream) keep `conv.comp`. Do not budget the step win before engine wiring and a paired
`bench-depth`; this record proves correctness only.
