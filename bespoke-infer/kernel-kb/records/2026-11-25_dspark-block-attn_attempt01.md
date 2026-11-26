---
task: DSpark drafter block attention (dspark_attn.comp stage A + dspark_merge.comp stage B): 8 query rows x 24 heads against own q8_0 KV planes + in-block f32 K/V; grid (chunk, kv-head), 256 threads, LDS S[24][256]
platform: gfx1030 (RX 6900 XT)
stage: draft
state: sync-bound (was: silently wrong)
action: fixed two self-consistent-but-wrong GPU bugs that zeroed the drafter's attention output: phase-2 softmax assumed 32-lane subgroups, and the q8_0 plane layout let scale writes clobber i8 bytes
compiled: yes
correct: yes
tolerance: bit-exact acceptance harness (spec-check W=0 vs W>0, 0 mismatches)
latency_ms: draft block pass ~6 ms (3 tiny layers + chain), unchanged by the fix
speedup_vs_baseline: drafter first-token acceptance 8.5 % -> 93.9 % (short ctx); decode W=3 13.2 -> 10.3 ms/step (+27 %)
verifier: cherry-inkling2-vulkan spec-check short/long.tokens --widths 0,1,2,3,4,7 (bit-identical streams) + acceptance histogram
verdict: adopted
---

## Evidence

Before the fix the drafter drafted one constant token (196997) regardless of context: the attention output feeding
`cur` was ~zero (post-merge rms 0.0027) and softmax sums in the partial buffer were **negative** (L ∈ [-19, 19]),
which is impossible for Σexp. Two independent causes, both found by dumping kernel-internal state through a BAR
mirror (device-coherent) and replicating the kernel in Python from the same bytes:

1. **Subgroup-size assumption** (the dominant one). Phase 2 softmax assigned pair `pp = 3*sg + j` to subgroup
   `sg = gl_SubgroupID`, 8 subgroups x 3 = 24 pairs — assuming 32-lane subgroups. RDNA1 waves are **64 lanes**: a
   256-thread workgroup has only 4 subgroups, so pairs 12..23 (all of block rows 4..7) were never softmaxed and
   their `ML[]` slots held uninitialized LDS (negative "sums"). The failing-pair set was exactly `pp >= 12`,
   which is also exactly what the merge kernel's `L > 0` guard zeroed out.
2. **q8_0 plane layout clobber** (`dspark_nrq.comp` write side). i8 bytes were packed contiguously from byte 2
   (`row + 2 + g*32 + l`) while the per-block f16 scales went to `row + g*34` — so scale writes overwrote the i8
   bytes of dims 32, 66 and 100 of every head row. The attn kernel's read side used the same packed offsets, so
   write and read agreed with each other and nothing was detectable except three corrupted dims per 128.

## Why it worked or failed

- gl_SubgroupID/gl_SubgroupInvocationID are correct on any wave size, but any *fixed* subgroup count or 32-strided
  lane partition is not: on gfx1030/RADV `gl_SubgroupSize == 64`. A partitioning must derive from
  `gl_SubgroupSize` (256/nl subgroups, lanes stride nl) — the fixed rewrite covers 24 pairs for both 8 and 4
  subgroups. Uninitialized shared memory then produces plausible-looking floats, not NaN: impossible-value
  invariants (Σexp ≥ 1) are what make this class of bug catchable.
- The q8 layout was "self-consistent" because both sides used the same wrong offsets; only an offline standard-Q8_0
  decoder disagreed. Cross-checking device buffers with an independent implementation (Python) of the *format*,
  not just the kernel, caught it. The 3 clobbered dims per head were enough to wash out the draft scores.

## When to apply

Any workgroup-level two-phase reduction on gfx1030: never hardcode subgroup counts/sizes; loop
`for (pp = sg; pp < N; pp += 256/gl_SubgroupSize)`. Add cheap algebraic invariants (softmax sum >= 1, max in
range) as assert-style debug writes. For quantized planes, decode them with an off-device reference in tests.

## When not to apply

Wave32-only ports of these kernels (VENE sm86): the 32-lane assumption would have been correct there — the bug is
platform-specific, the fix is portable.
