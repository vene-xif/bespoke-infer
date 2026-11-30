---
task: Inkling-2 decode P0 depth-mix residual conv fold; conv.comp mode 2 (n = 1, one row per sequence, static 4-weight / 3-state taps) folded into mix_a.comp's 256-channel slice i = sl*256+t; D = 2304, CONV_C = 6656, state coff 2048 (post-attn) / 4352 (post-FFN), top_k = 4, flags 0/1/3
platform: gfx1030 (cherry, RX 6900 XT, RADV NAVI21)
stage: draft
state: launch-bound (one dispatch + its barrier epoch removed per fused conv; kernel work unchanged, +1 conv row inside the mix workgroup)
action: new mix_a_conv.comp: before the 60 Gram/query partials, each channel thread runs conv.comp's exact mode-2 single-row body (xin / past / 4-tap o / residual / commit), writes x' to b.x, commits the 3-tap state, then substitutes x' for the b.x state slot in the partials
compiled: yes
correct: yes
tolerance: bit-identical (0 differing float bits) on b.x, the committed state and every mix_a partial
latency_ms: unknown (kernel not wired into engine.rs; no step or dispatch timing measured)
speedup_vs_baseline: unknown (plan projects -93 dispatches / -93 epochs and 0.45-0.75 ms/step; not measured here)
verifier: glslc -O --target-env=vulkan1.3 -Ishaders shaders/mix_a_conv.comp && spirv-val --target-env vulkan1.3; gcc -O2 /tmp/mix_a_conv_test.c -lvulkan -lm && /tmp/mix_a_conv_test (RX 6900 XT, RADV NAVI21)
verdict: inconclusive
---

## Evidence

- `glslc -O --target-env=vulkan1.3 -Ishaders` and `spirv-val --target-env vulkan1.3` clean for
  `mix_a_conv.comp`, plus the two reference shaders (`conv.comp`, `mix_a.comp`) rebuilt for the test.
- Push constants 164 B (10 u64 + the mix prefix + 7 u32/float), under the device's 256 B
  `maxPushConstantsSize` (queried at runtime; the engine's `Gpu::pipe` layout already reserves 256 B).
  The mix prefix keeps `mix_a.comp`'s 0..84 layout; the first conv u64 lands at 88 after scalar-layout
  padding (the host `Push::p` aligns to 8).
- Differential on the RX 6900 XT (`/tmp/mix_a_conv_test`, standalone C Vulkan harness, exact shader push
  layouts): reference = `conv.comp` mode 2 (grid 9x1) then `mix_a.comp` (grid 1x9), fused =
  `mix_a_conv.comp` (grid 1x9), same seeds, compared full `b.x` (2304 f32), full state (3*6656 f32) and
  all `60*9 = 540` partials. Four cases, **0 bit-differences in every buffer, every case**:
  post-attn flags = 1 (residual add), post-attn flags = 0 (block start, y = out), post-FFN flags = 3
  (routed-expert combine dn+rw plus residual, top_k = 4), and post-FFN with ns = 6 / nq = 4 to exercise
  every partial lane. Reference buffers were confirmed changed (b.x and state) and partials nonzero.
- No existing `.rs` file and no existing shader was modified; the engine is not wired to the new kernel,
  so there is no step-level A/B yet.

## Why it worked or failed

At n = 1 the mode-2 sequential dependency is one output per channel. The mix workgroup and the conv
workgroup use the same 256-channel partition (`sl*256+t`), and every conv stream is channel-local, so the
conv body is a pure per-thread prologue with no cross-lane or cross-workgroup dependency. The three state
taps are read before the commit writes them (same thread), and the residual state is x' at the same
channel index, so the mix needs no extra barrier: it can consume x' either from the just-written b.x slot
or directly from the register (the shader does the latter when `st[s] == cy`, avoiding any load-after-store
question). Copying `conv.comp`'s helper bodies verbatim preserved RADV's FMA contraction: a source-level
transcription is not enough in general (see mmv6_proj_uber, where a hoisted branch changed contraction),
but here the identical expression shape gives identical bits, which the GPU differential confirms.

The remaining integration hazards are caller-side: fuse only `k.n == 1 && !k.pf() && k.spec == 0 &&
!dump`; keep `conv.comp` for the three boundary visits (slots 5/17/35 and any rq-less visit) where b.x is
read before the mix; keep the mode-2 `hist` (spec rollback) path out of this kernel (it is not written
here); and keep the sqrt(1/5) conv norm separate from mix_b's RMS norm.

## When to apply

Use for the n = 1 decode post-attn conv into the FFN depth mix and the post-FFN conv into the next
visit's attention depth mix, when the sequence has exactly one row and taps are static (`hd == 0`).
It is bit-identical to `conv.comp` mode 2 + `mix_a.comp` on this driver.

## When not to apply

Do not use at n > 1 or with a multi-row sequence: mode 2's per-sequence row loop and the mix's per-row grid
do not coincide. Do not use when `hist` (spec-verify conv rollback) must be written, or with dynamic taps
(`hd != 0`, the K/V conv stream) — both keep `conv.comp`. Do not budget the step win before wiring and a
paired `bench-depth`; this record proves correctness only.
