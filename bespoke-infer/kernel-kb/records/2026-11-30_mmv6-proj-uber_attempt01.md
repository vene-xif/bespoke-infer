---
task: Inkling-2 decode projection uber-dispatch; q 3072x2304 + gate 3072x2304 + rel 384x2304 + sink 24x2304, one shared f32 activation row, one output row each, dtypes Q8_0/Q4_K/Q5_K/Q6_K/BF16/F32 (fmt 0..5), batch 1
platform: gfx1030 (cherry, RX 6900 XT, RADV NAVI21)
stage: refine
state: memory-bound (16.04 MB of weights in 28.8 us = 557 GB/s, above the 490-512 GB/s DRAM baseline because 15 MB stays in Infinity Cache; 819 workgroups, no tail)
action: one dispatch whose workgroups are assigned to a tensor by flattened row-tile ranges [0,e0) [e0,e1) [e1,e2) [e2,e3) in gl_WorkGroupID.x, each running mmv6's exact 8-rows-per-wave / 8-lanes-per-row dot + subtree(shuffleXor 4,2,1), with the runtime-format branch hoisted around the whole group loop
compiled: yes
correct: yes
tolerance: bit-identical (0 differing float bits) against four separate mmv6 dispatches; CPU Q8_0 reference only as an independent sanity (relL2 2.1e-7, summation order differs by design)
latency_ms: q8_0 group 4x mmv6 0.0290 vs uber 0.0288 ms; mixed Q8_0/Q4_K/Q5_K/Q6_K 0.0443 vs 0.0442; same mix WAVES=4 0.0302 vs 0.0299; XLDS=0 0.0495 vs 0.0491 (medians of 256 interleaved dispatches after a 2 s DPM settle, GPU timestamps)
speedup_vs_baseline: 1.003-1.012x (0.1-0.4 us per group; equal dispatch spec for both arms)
verifier: glslc -O --target-env=vulkan1.3 -Ishaders mmv6_proj_uber.comp && spirv-val --target-env vulkan1.3; gcc -O2 /tmp/uber_proj_test.c -lvulkan -lm; /tmp/uber_proj_test diff|self|bench|stats; RADV_DEBUG=shaderstats
verdict: inconclusive
---

## Evidence

- `glslc -O --target-env=vulkan1.3` and `spirv-val --target-env vulkan1.3` clean. Push constants 148 B (10 u64 + 17 u32),
  under the device's 256 B `maxPushConstantsSize` (the engine's `Gpu::pipe` layout already reserves 256 B).
- Differential (`/tmp/uber_proj_test diff`, RX 6900 XT / RADV NAVI21), uber vs four separate mmv6 dispatches issued
  back-to-back with no barrier between them (the engine's `L1071` group semantics), 6,552 output floats per shape case:
  q8_0 2/2/2/2, mixed 2/3/4/5, F32/BF16/Q8_0/Q4_K, Q5_K/Q6_K/Q8_0/BF16, XLDS=0, UNR=1, WAVES=4, uneven M
  1000/77/33/5, and two empty descriptor slots: **0 bit-differences, 0 nonfinite in every case**.
- mmv6's own invariance re-verified first (`/tmp/uber_proj_test self`): WAVES 1/XLDS 2/UNR 0 vs WAVES 4/XLDS 0/UNR 1 is
  0/6552 bit-different on all shapes, so the playbook's "all variants bit-identical" claim holds on this driver. Any
  uber diff would therefore be a real fusion defect, not an unstable baseline.
- RADV stats (`RADV_DEBUG=shaderstats`), WAVES=1, XLDS=2: mmv6 Q8_0 specialization 301 instructions / 1,736 B code /
  72 VGPR / 108 SGPR / 6 subgroups per SIMD; uber 1,632 instructions / 8,792 B / 96 VGPR / 108 SGPR / **6 subgroups per
  SIMD**. The uber carries all six decode bodies but keeps mmv6's occupancy; a workgroup fetches only its one arm.
- Timing, 256 interleaved iterations per arm after a 2 s continuous warm-up (DPM settled), GPU timestamps, 10 ns ticks:

| case | 4x mmv6 median | 1x uber median | delta |
|---|---:|---:|---:|
| q8_0 all four | 29.0 us | 28.8 us | -0.2 us (-0.8 %) |
| Q8_0/Q4_K/Q5_K/Q6_K | 44.3 us | 44.2 us | -0.1 us (-0.2 %) |
| same, WAVES=4 | 30.2 us | 29.9 us | -0.4 us (-1.2 %) |
| same, XLDS=0 | 49.5 us | 49.1 us | -0.4 us (-0.8 %) |

  Two further runs agreed within 0.2 us on every median; the delta is always 0.1-0.4 us, never a step-level win.

## Why it worked or failed

The lane geometry is mmv6's exactly: a wave covers 8 rows, lane `ib` decodes groups `ib, ib+8, ...` in ascending order,
then the xor 4/2/1 tree. The tensor (hence the format) is constant per workgroup, so every arm is workgroup-uniform and
there is no intra-wave divergence; small rel/sink tensors fill their own tile ranges instead of leaving a sparse grid.

The one non-obvious requirement is **codegen**: with the `fmt` branch inside `group_dot` (per 32-weight group), RADV
formed different FMA contractions than it does for a monomorphic mmv6 specialization and 60 % of outputs differed by
1 ulp (relL2 1e-7). Hoisting the branch around the whole per-lane group loop (`if (fmt == 2u) for (g...) acc +=
group_dot(wr, g, 2u); ...`) restores exactly the loop body shape RADV sees for one mmv6 specialization and every format
becomes bit-identical. `precise` on the accumulators is *not* a fix: it disables the contraction mmv6 actually uses and
made the mismatch worse. A monomorphic (format as specialization constant) copy of the same shader was bit-identical,
which is what pinned the cause to the runtime branch shape rather than to the transcription.

Dispatch count: 4 binds + 4 push-constant writes + 4 dispatch commands become 1; three barriers per group are already
absent because the four projections sit in one `L1071` group. Per step the projections are 304 dispatches -> 96
(q/rel/gate/sink and k/v/kdyn/vdyn, both fused), i.e. -208 as the plan counts, but the measured saving is the command
processing itself: ~0.2-0.4 us per fused group, so ~10-20 us per step over 48 groups, not the plan's 0.15-0.30 ms.
That matches the playbook's own caveat for packed controls: barrier-free siblings already overlapped, so dispatch
count alone does not buy much.

## When to apply

Use for decode projections that share one activation row and whose `mmv6_rpw(fmt, K) == 8` (G = K/32 a multiple of 8,
K = 2304 here). It is bit-exact and never slower at equal spec, so it can replace the four-dispatch group as-is.
Set MAXG >= G (72 at this call site); `fmt` 0..5 only.

## When not to apply

Do not budget a step-level win from the dispatch count; measure the step. Do not use it when the four tensors would be
tuned to different (WAVES, XLDS, UNR) values — one spec constant set serves the whole dispatch, and the mixed-format
bench shows WAVES=4 vs 1 alone moves this group 30 us <-> 44 us. Do not move the format branch back inside the group
loop: it silently costs bit-exactness. Do not add IQ codebook formats without re-checking the bit-exactness (they need
`tabs`/TLDS staging, which this shader deliberately omits).
