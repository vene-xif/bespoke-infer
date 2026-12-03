# mix_b at verify (n = 4 / 8): read-only audit + bit-exact optimization spec

Target: `bespoke-infer/cores/cherry-inkling2-vulkan` (the core that reads `AUX_PROF=1`, `engine.rs:2370`;
gfx1030 / RX 6900 XT, 80 CU × 4 SIMD = 320 wave64 slots).
Files audited (no repo edits, no GPU runs): `engine/shaders/mix_b.comp`, `engine/shaders/mix_a_conv.comp`,
`engine/shaders/mix_b_32.comp`, `engine/src/engine.rs` (`mixes` 2241–2320, `mix_a_conv` 2203–2227,
`visit` 2578–2650, FFN mix 3140–3148, `slot_layer` 855), `engine/src/gpu.rs` (prof stamps 867–897, 1008–1023).

Constants: `D = 2304` (= 9 × 256 = 36 × 64), `CONV_C = 6656`, phase-1 partial layout `[rows][9][60]`
(`nsl = 9u` hardcoded in `mix_b.comp:47`), `TOPK` comb `ck = 4`.

---

## 0. Where the 120 dispatches/verify come from

`slot_layer` (`engine.rs:855`): 48 slot visits per step = pass 1 layers 0..23 (24 visits) + pass 2
layers 6..17 + pass 3 layers 6..17 (12 + 12 visits, `messages = pass > 1`). Every visit with
`rq = attn_res_query` dispatches, through `K::mixes`, one phase-2 `mix_b` per `Mix` item:

| call site | items | mix_b dispatches |
|---|---|---|
| `visit` 2633 `mixes(&[am])` (pass 1) | 1 (am, carries pending conv) | 24 |
| `visit` 2631 `mixes(&[msg_mix(), am])` (pass 2/3) | 2 | 48 |
| FFN 3144/3147 `mixes(&[.. fconv])` | 1 | 48 |

**24 + 48 + 48 = 120 mix_b dispatches per step**, × 8 verify rounds = 960 ✓. Same count at n = 1
(one visit batch per step, grid.x = n): 0.63 ms / 120 = **5.25 µs/dispatch** at n = 1,
1.43 ms / 120 = **11.9 µs/dispatch** at n = 4, 1.40 / 120 = **11.7 µs/dispatch** at n = 8.

Item shapes: `msg_mix` ns=2, nq=4, eps=0. `am` ns = blocks_before+1 ∈ 1..5, nq=3 on the 8 full slots /
nq=1 on the 40 SWA slots, eps>0 only on pass 1. `ffn` ns = blocks_after+1 ∈ 2..5, nq=1, eps>0 only on
pass 1. At verify all 96 am+ffn dispatches carry the conv block (`fconv`/`pending`, `mix_conv_fuse()`
default ON); the 24 msg_mix items carry the zero block.

---

## 1. Per-call geometry, traffic, LDS — and why n=4 costs 2.3× n=1

### Grid (wave64 path; verify always uses it, see §2)

- `grid_b = (n, D/64 = 36, 1)` (`engine.rs:2252`), `local_size_x = 64` (one wave64 per WG).
- WGs / waves: **n=1 → 36** (11 % of the 320 wave slots busy — deeply under-parallel, ~44 CUs idle),
  n=4 → 144, n=8 → 288 (all co-resident, ≤ 0.9 wave/SIMD; no wave ever waits for another).
- LDS per WG: `tot[60] + coef[4][6] + osc[4]` = 352 B; **two `barrier()`s** — with one wave per WG
  these are intra-wave (subgroup barriers), effectively free. The phase-1 load→barrier→coef→barrier
  chain is one L2 round trip (9 independent scalar loads per lane, contiguous 2 160 B block).

### Exact bytes per dispatch (per WG: 64 lanes; state/nw reads and stores are one vec4 = 16 B/lane
= 1 024 B per WG per stream)

| stream | bytes / WG | bytes / dispatch (n rows, ns, nq) |
|---|---|---|
| mixp partials (9×60 scalars) | 2 160 (L1/L2) | n·36·2 160 = n·77.8 KB |
| state reads (`st[s]`, ×4 overlap ↓) | ns·1 024 | n·ns·36 KB (unique: n·ns·9 KB) |
| gain reads (`nw`, eps>0 only, ×4) | nq·1 024 | n·nq·36 KB |
| stores (`dst`, ×4 overlap ↓) | nq·1 024 | n·nq·36 KB (unique: n·nq·9 KB) |
| conv commit (cstate≠0, n≥2; 9 WGs of 36) | ≤ 48 scalar loads + 12 stores = ≤ 240 B read | ≤ 83 KB read + 28 KB stores (post-FFN `comb`: 3 taps × (4×`GF32(rw)` + 4×`dn`) per channel); ~8 KB read for post-attn (`cx` direct) |

Worked example, am at pass 2/3 ns=4, nq=3, eps=0, n=4: reads 4·4·36 = 576 KB + 311 KB partials,
writes 4·3·36 = 432 KB → ~1.3 MB per dispatch in 11.9 µs ≈ **110 GB/s — far below Navi21 L2
bandwidth, so mix_b is latency/instruction bound, not bandwidth bound.** Aggregate over the 120
dispatches at n=4: ~90 MB touched per verify vs a unique footprint of ~22 MB.

### The dominant finding: the output phase is 4× redundant

`mix_b.comp:74`: `uint i = sl * 64u + t * 4u;` — a WG of 64 lanes doing vec4 covers channels
`[sl·64, sl·64 + 256)`, but consecutive tiles step by **64**, not 256. With `grid.y = 36` every
channel `c ∈ [256, 2304)` is read (all ns states + nw) and written by **four** workgroups
(tiles `c/64−3 … c/64`). The writes are identical (coef/tot/osc are deterministic per row, independent
of `sl`), so it is correct — and the header comment at `mix_b.comp:5-7` even relies on the 256-wide
coverage for the commit partition (`(sl & 3u) == 0u` tiles 0,4,…,32 cover [0, D) exactly). But the
main output phase pays ~3.9× (87.5 % of channels 4×, tile-0 edge 1×) on:

- vec4 state loads, nw loads, and dst stores (bytes, wavefronts, L2 sectors),
- the whole coef/osc recompute: the softmax, `sqrt`, `exp`, ns²-term Gram loop and divisions run in
  **every one of 36 tiles per row** instead of 9.

This was introduced by the 64-lane vec4 rewrite ("more output tiles raise CU coverage", header line 3)
on top of the pre-redesign scalar shape (aux `mix_b.comp`: `local_size_x = 256`, grid `(n, 9)`, exact
partition). The CU-coverage goal is legitimate at n=1; the tiling math double-counts the work.

### Why n=1 → n=4 is 2.3×, but n=4 → n=8 is flat

Per-WG work is identical at every n (a WG always covers 256 channels of one row). What scales with n:
total WG count and hence total traffic (∝ n). Decomposition of the 5.25 → 11.9 → 11.7 µs/dispatch:

1. **Launch/drain floor (~5 µs/dispatch).** `Rec::stamp` (`gpu.rs:867-873`) writes a
   BOTTOM_OF_PIPE timestamp *after* each dispatch and `profile` charges
   `ts[i+1] − ts[i]` to dispatch *i* (`gpu.rs:1008-1023`): the attributed time = dispatch i full
   completion (every dispatch is followed by a barrier — full drain) **plus** the CS gap until the
   next stamp. At n=1 the 36-wave kernel is shorter than this floor → measured ≈ floor.
2. **n=4: work emerges above the floor.** 4× waves and 4× traffic (mostly the 4× overlap waste),
   plus the commit tail: the 9 r==0 tiles run ~48 scattered scalar loads (dn/rw rows, written
   seconds earlier — L2, not L1) + 12 stores *before* their own output phase, so the slowest waves
   of the dispatch are the r==0 ones; every one of the 96 conv dispatches pays that serial tail.
3. **n=8 adds almost nothing.** 288 waves are all co-resident (≤ 1 wave/SIMD); kernel time ≈ one
   wave's latency + a bandwidth bump still far from the roofline; commit touches only r==0 (same
   absolute size as at n=4). 1.40 vs 1.43 ms is scheduling noise. Scaling only "shows" once waves
   exceed slots or traffic nears the roofline — neither is true at 2..8 rows.

So the 2.3× step is (floor + 4× redundant waves + commit tail) vs (floor alone); the flat n=4≈n=8
confirms the kernel is latency- not throughput-bound, i.e. the fix is removing redundant work and
the tail, not more scheduling.

---

## 2. Did the conv_state move / the 36-grid add the overhead?

**Commit ≈ small, tiling ≈ dominant, w32 exclusion ≈ total.** Numbers:

- Commit payload: 9 of 36 tiles, ≤ 240 B/thread worst case (post-FFN `comb` = `ci.comb.is_some()`):
  ≤ 83 KB L2 reads + 28 KB stores per dispatch, executed by one wave each. Byte-wise < 10 % of the
  dispatch's traffic; its cost is the **tail serialization** (r==0 waves finish last → they set the
  dispatch completion time that the stamp attributes). Removing it entirely could not explain the
  6.6 µs/dispatch gap alone; the 4× overlap accounts for ~¾ of the output-phase work.
- The 36-tile grid *is* the overhead source: at `local_size_x = 64` with vec4 lanes, grid.y = D/64
  mathematically forces the 4× overlap (a correct D/64 tiling needs 16 lanes per WG). At n = 1 the
  wave count 36 vs 9 is the *only* thing keeping the kernel from 9 waves (which is why the redesign
  kept it) — but the honest alternative is wave32 (mix32), not double-counted wave64.
- `mix_a_conv` n=2..8 grid `(n, 9)` (`engine.rs:2225`) is exact (channel-local, no overlap) and its
  phase-1 barrier already exists; moving the commit to mix_b was the correct race-free choice (the
  row-parallel phase-1 WGs read old taps — a mix_a-side commit would race). The regression is where
  mix_b *pays for it and for itself*: 36-tile vec4 overlap + commit tail.
- w32 accounting, with a flag: the `mixes` gate (`engine.rs:2243`) is
  `mix32_on() && n <= 16 && … && ms.iter().all(|m| m.conv.is_none())` — but `mix32_on()`
  (`engine.rs:138-140`) is `CHERRY_MIX32 == "1"`, i.e. **default OFF, contradicting the "Default ON"
  comment at engine.rs:135**. Either way verify ran wave64 in v23 (the profiled kernel is `mix_b`, not
  `mix_b_32`): every am/ffn call carries a conv, and with rq present at all 48 visits msg_mix never
  dispatches solo. So during fused decode/verify, **mix32 is dead code and 100 % of mix_b work is on
  the overlapping wave64 grid**.

A/B to separate the pieces (both existing toggles, bit-exactness unaffected): `CHERRY_NO_MIX_CONV=1`
(unfuses conv → mix_a/mix_b without commit; isolates commit tail + fusion-forced w64) and
`CHERRY_MIX32=1` (affects only the rare conv-free calls; expect ≈ nothing at verify until Opt-3 below).

---

## 3. Concrete bit-exact optimizations (ranked; none applied)

Bit-exactness contract for all of them: per-channel math (`v[s]` loads, `a += coef[qi][s]*v[s]`
order, `× osc[qi] × nw`) and the coef/softmax/Gram chain are unchanged; access width (vec1/vec2/vec4)
and WG partitioning do not touch float arithmetic; the commit already executes after the phase-1
barrier in every variant. Validate with the existing differential: selftest bit-diff (0-bit contract)
+ greedy spec-check, then AUX_PROF verify profile.

### Opt 1 — kill the 4× output overlap (host-only, biggest win)

`t = 64` lanes × vec4 = 256 channels ⇒ a correct exact tiling is **9 tiles of 256**:

- `engine.rs:2252`: `grid_b = (self.n as u32, (D / 256) as u32, 1)` (36 → 9);
- `mix_b.comp:74`: `uint i = sl * 256u + t * 4u;`
- `mix_b.comp:77`: drop the `(sl & 3u) == 0u` gate — with exact tiling **all 9 tiles** partition
  [0, D) once (the current gate is only correct *because* of the overlap).

Traffic and store/load wavefronts ÷4, coef recompute 36→9 per row; WG count n=4: 144→36 (= what n=1
runs today inside the 5 µs floor). Expected n=4/8: 11.9 → ~6–7 µs/dispatch → **mix_b ≈ 0.75 ms/verify
(1.9×)**; n=1 stays floor-bound (~0.55 ms/step, 1.15×).

### Opt 2 — commit without recompute (shader + tiny host scratch, pairs with Opt 1)

The commit re-derives `h[k]` from `cx`/`dn`/`rw` (`xin`), duplicating conv math mix_a_conv already did.
`mix_a_conv`'s row-parallel WGs for `r ∈ {n−3..n−1}` hold their own `h[0..2]` in registers when they
compute the conv for their channel; have them write the new taps to a per-**row** scratch
(`tapbuf[(r−(n−3))·D + c]`, distinct rows ⇒ no race, same phase-1 barrier orders mix_b after it), and
mix_b's commit becomes `h[k] = tapbuf[k·D + i+u]` + the same 3 stores. Removes ≤ 48 scalar loads + the
rw-dot FMAs per lane from the r==0 tail (the waves that define dispatch completion). Bit-exact: `h[k]`
is the same float, produced by the same code path. Est. −1–2 µs on each of the 96 conv dispatches.

### Opt 3 — make mix32 conv-compatible and use it for the whole fused path (2–3× target)

Today `Some(conv)` forces wave64 for **both** items (partial layout `[rows][9][60]` written by
mix_a_conv vs mix_a_32's `[rows][72][60]`). Port the fusion to the wave32 pair instead:

- `mix_a_32.conv` variant: the conv fold is per-channel (`c = sl·32 + lane`, tap reads and commit are
  channel-local — the KB differential for mix_a_conv proved the identical-partition trick gives
  bit-identical contraction; wave32 changes lanes per WG, not the per-channel expression), writing
  the 72-slice partials;
- `mix_b_32` gains the commit block + the `nseq >= 2` gate: with its exact 32-channel partition
  (`i = sl·32 + t`), **every** r==0 WG commits its own 32 channels — no `sl & 3` gate needed at all.

n=4 then runs 288 exact wave32 tiles (72 per row, 8.3 % under the 320-wave slot budget even at n=4…
72·4 = 288 ✓), quarter the wavefronts of today's overlapping wave64, and n=1 gets 72 instead of 36
waves. Combined with Opt 1/2 for the prefill wave64 path (prefill never fuses). Target
**≤ 0.5–0.6 ms/verify at n=4/8 (2.4–2.9×)**; the residual is the ~5 µs/dispatch stamp floor
(120 × 5 µs = 0.6 ms) — which is also why further dispatch batching (one phase-2 kernel per
`mixes` call covering both items, item id from `gx`) is the *next* lever but is not needed for 2–3×.

### Sequencing & expected end state

| step | n=4/8 mix_b | mechanism |
|---|---|---|
| today | 1.43 / 1.40 ms | 36-tile vec4 4× overlap + commit recompute + w64-only |
| Opt 1 | ~0.75 ms | exact 9×256 tiling (host + 2 shader lines) |
| Opt 1+2 | ~0.60 ms | tap scratch, r==0 tail shortens |
| Opt 1+2+3 | ~0.45–0.55 ms | wave32 72-slice grid on the fused path |

n=1: ~0.63 → ~0.45–0.5 ms via Opt 3 (floor-bound; the big n=1 lever remains dispatch count, not
this kernel's internals).

Open flag for the owner: `engine.rs:135` says mix32 "Default ON" but `mix32_on()` requires
`CHERRY_MIX32=1` — either the comment or the default is stale; worth settling when Opt 3 lands.
