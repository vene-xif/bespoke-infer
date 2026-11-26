---
task: cherry Inkling 2 KV cache suite — per-slot (K,V) block formats bf16/q8_0/q6_0/q5_0/q4_0/q4_1/iq4_nl (cells of
128 dims, 32-dim f16 scale blocks), a bf16 recent-token tail ring, and KVarN 2..6-bit pool tiles (Sinkhorn
dual-axis balanced, 128-token x 128-channel, sealed from the tail), read back by attn2 / attn3 / attn_pf; 8 full
slots per pool page + 40 SWA rings per sequence, RX 6900 XT
platform: gfx1030
stage: measured
state: memory-bound (attn read path), launch/compute-bound (kvarn_seal, 16 Sinkhorn iterations per tile)
action: wrote the whole suite (kvq / kv_commit / kv_tail / kvarn_seal + generic per-key loaders in the three attn
kernels, sealed-boundary pushed via a BAR block), plus a standalone selftest (kv_check) that byte-matches every
quantizer against a CPU model and CPU-reference-checks every attention source mix
compiled: yes
correct: yes
tolerance: selftest byte-exact (quantizers) / rel 2e-3 (attention partials, single f32 reassociation); engine gates
below
latency_ms: decode ms/step (1 seq) at depth 0 / 8k / 32k / 131k / 250k - q4_0 13.1/13.6/14.5/17.5/21.2,
q5_0 13.3/13.7/14.9/18.3/22.5, q6_0 13.3/13.7/15.0/19.0/23.7, q8_0 13.2/13.7/15.2/20.5/(pool-bound);
iq4_nl 13.6/14.3/16.7/23.5/31.5 (LUT decode compute-bound at depth - do not use at depth on gfx1030)
speedup_vs_baseline: n/a (new capability). Paired k6v6 A/B vs the L-006 deployed binary: +2-3 % at depth 0 and
250k, -0.7 % at 8k - the cost of the per-key source-compare loader chain, accepted; G2 reproduced the L-005
quality numbers exactly (0.005191 short / 0.005934 long).
verifier: cherry-inkling2-vulkan selftest (filter kv), forward + cmp_logits.py vs golden and vs bf16-KV,
state-check / spec-check / multi-check / decode-check, bench-depth
verdict: adopted
---

## Evidence

Selftest `kv_check` (all on-card, CPU references in `selftest.rs`):
- `kvq` byte-exact for all 7 block formats against an independent CPU cell model.
- `attn2` / `attn3` (fast path and per-key loader path) / `attn_pf` over a mixed fixture - pool cells (each
  format), bf16 tail ring, q8_0 batch cells, one row with sealed < base so all three sources are live in one
  workgroup - match m / l / acc within f32 reassociation.
- KVarN 2/4/6-bit: `kvarn_seal` tile bytes read back and CPU-decoded (loader round-trip) and used as the
  reference for the attention checks.
- `kv_commit` copies the batch cells into the pool byte-exact (slot 2 -> per-slot offsets exercised).

## Bugs the oracle caught (each broke GPU-vs-CPU equality, all fixed in-shader)

1. Plane sizing: `bat_plane_bytes` / `pool_plane_bytes` sized a plane as cells only; the f16 scale region
   (`cap * 8 * sb` after the cells) was outside -> K scales aliased onto V data (and the last scale region wrote
   past the allocation). Every plane is cells + scale region on both sides.
2. `kv_db(q5_0)` = 64: the hi-bit block (16 B) landed in the scale area and clobbered the next cell. q5_0 cells are
   80 data bytes + 8 scales (matches the format comment "64 B nibbles + 16 B high bits").
3. `kvq` iq4_nl used the q4_0 divisor: `d = amax / 7` instead of `amax / 127` (the divisor chain fell through),
   so the codes pinned at the 7/8 midpoint indices.
4. `kv_tail` (NOT caught by the oracle - the selftest never dispatched it standalone): the ring offset was
   written `(... + kv*cap*1024 + idx) * 1024`, multiplying the res / tslot / plane terms by an extra 1024
   (tslot 7 -> ~33 GB offset), and the engine pushed the u64 `tick` into a `uint tick` push field (the Push
   builder aligns u64 to 8: shader read a garbage address). First KVarN engine run: GPUVM PERMISSION fault,
   client TCP, RW:1. Fixed, the selftest gained a `kv_tail` ring-addressing case - which then exposed a third bug.
5. `kv_tail`, the driver miscompile (the selftest caught it; nothing else would): the write loop was
   `for (e = tid; e < 2048; e += 256)` with `plane = e >> 11` selecting the source and the plane offset. glslc -O
   emitted correct SPIR-V (verified with spirv-dis), but radv/LLVM on gfx1030 executed only the `plane == 0`
   iterations - the V plane of every tail row was silently never written (writes verified absent by scanning the
   whole ring: zero nonzero elements in the V half; unchanged under RADV_DEBUG=nowc, so not a cache). Restructured
   to two independent 1024-element loops, one per plane (plane constant per loop, also removes the per-element
   branch). Lesson: on radv, a loop whose *derived* index selects disjoint write regions can lose iterations in
   the backend; when a store never lands but the loop bound is provably right, split the loop by region before
   hunting the engine.

## The attn3 short-chunk regression (depth-0 A/B vs L-006: 12.4 -> 13.1 ms/step, attn3 0.38 -> 0.83 ms/step)

- Shrinking LDS (acc2 sized by an `NSUB` spec constant + per-visit `kmax` from the batch's actual max keys,
  with the replay-cache key extended by a `shallow` flag so a shallow batch never replays a deep-sized pipeline)
  moved it 0.83 -> 0.79 only: occupancy was not the cause.
- Bisecting by stripping branches (temporary kernels, k6v6 so only the raw path is valid): phase-1 tail branch
  0.76 (no change); replacing the short-path V loop with per-key sequential loads 0.46; sequential loads +
  the full mode tree 0.39 == baseline. Cause: the 8-keys-per-step software-prefetch array (lo4/hiw/scw/tv/vm/raw
  x8) in phase 3's short path blew the register budget, and the spills taxed every workgroup of every chunk.
  gfx1030, 256-thread workgroups: batch-prefetch staging in a latency-bound decode kernel loses to issuing the
  load right where the value is consumed; LDS staging (VAD/VSC) is cheap, large register-resident pipelines are not.

## Why it works

The per-key source branch (`key < sealed` pool / `< base` tail / else batch) is shared by all three attn kernels
through `kv.glsl`, so a format only needs one loader (`kv_row8` / `kvn_row8` / `tail_row8`) and the selftest can
exercise every combination without the full engine. KVarN seals whole 128-token tiles from the tail ring + the
exact source rows of the sealing pass, so a pass longer than the ring is still sealed exactly; attention only ever
reads sealed prefixes (`sealed` is pushed per (res, slot)).

## When to apply

Quantized cache read paths where correctness must be provable per format: keep the loader small, make the source
selection a single integer compare chain, and byte-match the quantizer against a CPU model before trusting any
end-to-end KL.

## The staging-ring / speculation incompatibility (G4 spec-check, L-007)

The verify pass stages every candidate row into the tail ring (accept is unknown at dispatch time), so the first
reject leaves ghost rows at ring slots pos % cap whose owners (pos - cap) are still live whenever `base - sealed`
exceeds cap - w - and during pure spec rounds sealing is skipped (a seal may only cover committed rows), so that
lag grows by w per round. Symptom: bit-identical to the first reject, then every logit shifts (kvarn6: W=0 PASS;
W=1..7 first divergence exactly at the first reject, gen position 23). Block formats are immune because
uncommitted full-slot rows have no write path. Guard: `Engine::spec_attach` returns false on KVarN cards (serve
warns and decodes plain). A real fix needs shadow slots past the ring for uncommitted rows, a ring re-dispatch
of the accepted prefix before the next pass, and seal-on-verify clipped to align128(base) - recorded, not built,
because the format carrying the ring is rejected on quality.

## When not to apply

Anything reusing `packHalf2x16` for byte-exact scales without truncation - see `hardware/gfx1030/packhalf_rounding.md`.
A ring-staged cache plus speculation without a shadow region for uncommitted rows.
