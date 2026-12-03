# Follow-up spec: ROI #19 (mix32), ROI #17b (attn_merge xq_o), ROI #12 (x_quant dispatch census)

Audit only — **no repo file was modified**. Target core:
`bespoke-infer/cores/cherry-inkling2-vulkan` (all paths below relative to it).
Line numbers are from the working tree as of 2026-12-01 (engine.rs has moved ~32 lines since the
brief that cites `engine.rs:3932`; see §2.4).

Commands used for verification are in §4. Nothing here was run on a GPU.

---

## 0. Two premises in the brief are factually wrong — read first

**(0a) `mix_b_32`'s phase-2 partial loads are NOT coherent GF32.**
`mix_b_32.comp:58-59` call `ldf()`, and `ldf()` is `F32(base + i*4).v[0]` on the
**non-coherent** `F32` buffer reference (`common.glsl:16` declares `F32` without `coherent`;
`common.glsl:54` is the helper). `GF32` appears in `mix_b_32.comp` only twice, both inside
`xin()` (`:33`, `:38`), i.e. the routed-conv weight plane on the n≥2 path, where the qualifier is
deliberate. Consequence: there is **no** "L1-bypassing coherent load" to remove, and no coherency
work to do — see §1.1.

**(0b) `ctrl.comp` mode 2 does NOT write `b.nrm[0..3]`.** Mode 2 writes the **concat gate buffer**
`g` (`[row][2D]`: `norm(cur)` at `[0,D)`, `norm(msg)` at `[D,2D)`), `ctrl.comp:56-60`
(`F32 g = F32(ga + (r*2D + off)*4); g.v[i] = x[j]*sa;`). `b.nrm[j]` is written later, by the
post-gate stage: `ctrl_post_w4` + a batched `rmsnorm_n` (`engine.rs:4636-4669`) with the
`Some((b.nrm[j].addr, gains[j]))` target handed in at `engine.rs:3481`; or, on the non-ks8
fallback, by `ctrl.comp` **mode 1**'s eps epilogue (`ctrl.comp:102-108`, `out_` = the same target,
`engine.rs:4692`). See §3.3.

Consequence for both §1 and §3: the "coherent /L1" and "mode 2 writes nrm" theories are dead ends;
the specs below are built on what the code actually does.

---

## 1. ROI #19 follow-up — `CHERRY_MIX32=1` costs +2.85 ms/step

State: `mix32_on()` is strict opt-in (`engine.rs:371-373`), gated at `engine.rs:2960`
(`n<=16 && D%32==0 && supports_w32()`); kernels `mix_a_conv_32` / `mix_a_32` / `mix_b_32` via
`pipe_w32` (required subgroup 32, `gpu.rs:476-490`), layouts `[rows][72][60]` (`D=2304`).
Evidence of the regression: `kernel-kb/deadends.md:86` (12/12 bit-exact, 0/64 spec-check,
`bench-ram 32768` 13.99 → 16.81-16.88 ms/step, 0 spills).

### 1.0 Step 1 (do this before touching a shader): attribute, don't guess

The mix path already splits into two tag groups with distinct pipeline names, and the profiler keys
per-dispatch timestamps by pipeline name when `rec.tag` is None (`gpu.rs:887-892`; `mixes()` sets no
tag), so:

```
AUX_PROF=1 ./target/release/cherry-inkling2-vulkan bench-ram 32768 --steps 64 --warm 8 --qsa <indexer>
```
run twice (`CHERRY_MIX32=0`, `CHERRY_MIX32=1`) and compare the `prof` rows (`src/main.rs:771-786`
prints `ms/step` per name):

| row | baseline | mix32 |
|---|---|---|
| `mix_a_conv` / `mix_a` / `mix_b` | X | — |
| `mix_a_conv_32` / `mix_a_32` / `mix_b_32` | — | Y |

This splits **phase 1 vs phase 2** for ~120 mixes/step (§3.1 count: 48 FFN-side + 71 attention-side
+ 1 coda; every `K::mixes` call dispatches phase 2 once per mix, `engine.rs:3016-3020`).

Predicted split from the code (see §1.3 arithmetic): phase 2 ≈ 0.8-1.2 ms of the 2.85, phase 1
≈ 0.02-0.05 ms. **If the profile disagrees, the fix below is the wrong fix** — re-open the
investigation with the measured 3-way split rather than proceeding. This is the only honest way to
resolve an attribution the source cannot settle.

### 1.1 (a) `mix_b_32.comp` phase 2 — the real defect is a 72-deep dependent load chain, not coherency

Facts:
* `mix_b_32.comp:54` `uint nsl = gl_NumWorkGroups.x;` → **runtime** trip count → the compiler cannot
  unroll, so each of the 72 iterations issues 2 loads and then a dependent `FADD`
  (`:57-59`). With `local_size_x = 32` at required subgroup 32 that is **one wave per workgroup**
  and grid `(72, n)` (`engine.rs:2963`), i.e. 72 waves on ~72 CUs → occupancy 1, **zero latency
  hiding**: 72 × (L2-hit ≈ 250 cycles) ≈ 18 kcycles ≈ 9 µs per mix at 2 GHz.
* Bandwidth is *not* the limit: each WG re-reads the whole `[r][*][*]` record, 72 × 17,280 B
  ≈ 1.24 MB per mix, ~0.6 µs at 2 TB/s L2. Latency-bound by ~15x.
* Phase-1 → phase-2 ordering is a **full `vkCmdPipelineBarrier`** (`engine.rs:3015` group_end →
  `gpu.rs:810-814` sets `pending` → `gpu.rs:859-885` emits `VkMemoryBarrier`
  SHADER_WRITE→SHADER_READ|SHADER_WRITE, stages COMPUTE|TRANSFER). That makes the partials
  available *and* visible to the phase-2 dispatch, so non-coherent `F32` is and stays correct;
  the `coherent` qualifier only affects caching *inside* one dispatch. **No change to the load
  qualifier is needed** (and it already isn't `GF32`).

Patch (replace `mix_b_32.comp:55-63`). Invariant: the eight adds per block stay in ascending k, the
tail loop keeps the ascending remainder, so every row's `tot[]` keeps today's bits — the spec=2
row-count invariance contract (`mix_b_32.comp:5-10`) is preserved exactly. There is no mul in the
reduction, so RADV cannot contract to fma; ACO does not reassociate FP.

```glsl
    {
        // 8-deep load block: the eight slice loads are independent, so they can be issued back to
        // back and their L2 latency overlapped; the adds stay in strict ascending-k order (no
        // reassociation, row-count invariant). Two accumulators: slots t and t + 32 (t < 28).
        float s0 = 0.0, s1 = 0.0;
        bool a1 = t < 28u;
        uint64_t off = uint64_t(uint64_t(r) * nsl) * 60ul + uint64_t(t);
        uint k = 0u;
        for (; k + 8u <= nsl; k += 8u) {
            float c0 = ldf(p.part, off);
            float c1 = ldf(p.part, off + 60ul);
            float c2 = ldf(p.part, off + 120ul);
            float c3 = ldf(p.part, off + 180ul);
            float c4 = ldf(p.part, off + 240ul);
            float c5 = ldf(p.part, off + 300ul);
            float c6 = ldf(p.part, off + 360ul);
            float c7 = ldf(p.part, off + 420ul);
            // slot t + 32: only lanes t < 28 store it, so folding 0.0 for the others is exact
            float d0 = a1 ? ldf(p.part, off + 32ul) : 0.0;
            float d1 = a1 ? ldf(p.part, off + 92ul) : 0.0;
            float d2 = a1 ? ldf(p.part, off + 152ul) : 0.0;
            float d3 = a1 ? ldf(p.part, off + 212ul) : 0.0;
            float d4 = a1 ? ldf(p.part, off + 272ul) : 0.0;
            float d5 = a1 ? ldf(p.part, off + 332ul) : 0.0;
            float d6 = a1 ? ldf(p.part, off + 392ul) : 0.0;
            float d7 = a1 ? ldf(p.part, off + 452ul) : 0.0;
            s0 += c0; s0 += c1; s0 += c2; s0 += c3;
            s0 += c4; s0 += c5; s0 += c6; s0 += c7;
            s1 += d0; s1 += d1; s1 += d2; s1 += d3;
            s1 += d4; s1 += d5; s1 += d6; s1 += d7;
            off += 480ul;   // 8 slices x 60 floats
        }
        for (; k < nsl; ++k) {
            s0 += ldf(p.part, off);
            if (a1) s1 += ldf(p.part, off + 32ul);
            off += 60ul;
        }
        tot[t] = s0;
        if (t < 28u) tot[t + 32u] = s1;
    }
```

Notes:
* Latency exposures drop 72 → 9 (block) + ≤1 (tail) with 16 loads in flight; expected phase-2 cost
  9 kcycles → ~1.2 kcycles, i.e. **parity with the wave64 `mix_b` 9-slice chain** (`mix_b.comp:53`).
* Register cost: 16 floats live per block. The w32 twins have slack (0 spills reported) and 32-lane
  waves have 2x the per-lane VGPR budget of wave64; still, gate on `shaderstats` spill = 0.
* If spills appear, drop to a 4-deep block (8 floats live); the chain still improves 4x.
* Do **not** replace the accumulation with 2/4 independent accumulators: that changes the summation
  tree and breaks the `part` bit-equality gate in `selftest.rs:2330-2333`.

### 1.2 (b) `mix_a_conv_32.comp` + `mix_a_32.comp` phase 1 — drop LDS + barrier, keep only active slots

Facts:
* `mix_a_conv_32.comp:83-99`: `float a[60]`, 60 zero inits, 60 **unconditional** `subgroupAdd`
  (`:89`), staged through `red[4][60]` (`:30`) by `subgroupElect()` (`:90`), `barrier()` (`:91`),
  then re-read and stored (`:93-99`).
* `local_size_x = 32` on a required-subgroup-32 pipeline ⇒ `gl_NumSubgroups == 1`
  (`engine.rs:2942`), so the staging is an identity round trip: `red[w][t]` with `w` only ever 0.
  The `for (uint w = 0; w < gl_NumSubgroups; ++w)` loops (`:94`, `:96-98`) are 1-trip.
* Only `NS*(NS+1)/2 + NS*NQ` slots are ever active (`:85-88`); with `NS=5, NQ∈{1,3}` (spec ids 0/1)
  that is **20 / 30 of 60**. The wave64 twin already does exactly this (`mix_a_conv.comp:60-78`,
  active-only reductions + explicit `is_active` zeroing) — the w32 twin is the odd one out.
* `mix_a_32.comp:33-45` has the same shape (and is live at decode: the `msg_mix`/coda mixes carry no
  conv, so `engine.rs:3012` dispatches `mix_a_32`).

Patch, `mix_a_conv_32.comp` — delete `shared float red[4][60];` (`:30`) and replace `:83-100` with:

```glsl
    uint64_t pb = uint64_t((uint64_t(b) * gl_NumWorkGroups.x + sl) * 60u);
    // Zero the whole 60-slot record first: lane t owns slots t and t + 32 (t < 28) and is also the
    // writer of every active slot it zeroes (writer lane = slot & 31), so same-lane program order is
    // the only ordering needed - no LDS, no barrier. Inactive slots stay deterministically 0.0 for
    // mix_b_32's [row][72][60] contract.
    stf(p.part, pb + uint64_t(t), 0.0);
    if (t < 28u) stf(p.part, pb + uint64_t(t + 32u), 0.0);
    // Active slots only (15 Gram + NS*NQ query dots at this specialization), straight to the record.
    // subgroupAdd stays in uniform control flow: only the store is lane-guarded.
    for (uint s = 0u; s < NS; ++s) {
        for (uint s2 = s; s2 < NS; ++s2) {
            uint slot = s * 6u + s2;
            float x = subgroupAdd(v[s] * v[s2]);
            if (t == (slot & 31u)) stf(p.part, pb + uint64_t(slot), x);
        }
        for (uint qi = 0u; qi < NQ; ++qi) {
            uint slot = 36u + s * 4u + qi;
            float x = subgroupAdd(v[s] * qv[qi]);
            if (t == (slot & 31u)) stf(p.part, pb + uint64_t(slot), x);
        }
    }
```

`mix_a_32.comp` — same replacement for `:33-45`, but its bounds are **runtime** push constants
(`p.ns`, `p.nq`, `:25`), so keep the gates and make them uniform (they are: push constants):

```glsl
    uint64_t b = uint64_t((uint64_t(r) * gl_NumWorkGroups.x + sl) * 60u);
    stf(p.part, b + uint64_t(t), 0.0);
    if (t < 28u) stf(p.part, b + uint64_t(t + 32u), 0.0);
    for (uint s = 0u; s < 6u; ++s) {
        if (s >= p.ns) break;                 // uniform (push constant)
        for (uint s2 = s; s2 < 6u; ++s2) {
            if (s2 >= p.ns) break;
            uint slot = s * 6u + s2;
            float x = subgroupAdd(v[s] * v[s2]);
            if (t == (slot & 31u)) stf(p.part, b + uint64_t(slot), x);
        }
        for (uint qi = 0u; qi < 4u; ++qi) {
            if (qi >= p.nq) break;
            uint slot = 36u + s * 4u + qi;
            float x = subgroupAdd(v[s] * qv[qi]);
            if (t == (slot & 31u)) stf(p.part, b + uint64_t(slot), x);
        }
    }
```

Correctness argument:
* Bit-identical to today: the operands `v[s]*v[s2]`, `v[s]*qv[qi]` and the wave32 `subgroupAdd` tree
  are unchanged; the removed LDS hop was an identity (1 subgroup). Inactive slots were
  `subgroupAdd(0.0) = 0.0` before and are literal `0.0` now.
* No race: slot `s` is zeroed and (if active) stored by the same lane `s & 31`; for `s ∈ [32,60)` the
  zeroing lane is `s-32` and the active-store lane is `s & 31 = s-32` — the same lane again.
* `subgroupAdd` is never inside a divergent branch (the `break`s are on push-constant values, lane
  uniform; the `if (t == …)` only guards the store). This is the failure mode recorded in
  `deadends.md:2026-11-29` (subgroup op inside `subgroupElect()`) — avoided by construction.
* Expected saving: 60 reductions (≈300 VALU) → 20/30, plus 60 LDS stores + 60 LDS loads + 1 barrier
  + 960 B LDS per WG. **Honest magnitude: ~0.15 µs/mix × ~120 ≈ 0.02 ms/step** — a real cleanup, not
  the fix for +2.85 ms. Do it for the LDS/barrier removal and the parity with the wave64 twin, and
  expect the profile in §1.0 to confirm a small win.

### 1.3 (c) Is the 72-slice reduction still fundamentally bound, and is another tile better?

No and no (with (1.1) applied):
* Bandwidth is irrelevant: 1.24 MB per phase-2 mix (§1.1). Latency is everything: chain depth × L2
  latency with occupancy 1.
* Wave64 phase 2 (`mix_b`, 9 slices, `mix_b.comp:50-55`) is only faster *because* its chain is 9
  deep — not because it moves fewer bytes in a way that matters (155 KB vs 1.24 MB, both < 1 µs).
* Therefore **any** phase-2 shape with a pipelined inner loop reaches parity; changing the slice
  count is unnecessary. 18/36-slice variants (4/2 channels per lane) would also change the phase-1
  reduction tree per 32-channel block, re-baselining `selftest.rs:2330-2333` `part` bit-equality for
  no measured reason. Reject.
* "wave64 only for phase 2, keeping the 72-slice layout" is not a fix either: `mix_b` would need
  `nsl` as a new value (it hardcodes `9u`, `mix_b.comp:50`), its chain stays 72, and it drops phase-2
  to 9 WGs. Strictly worse. Reject.
* Only fallback if (1.1) still loses: transpose the partial record to `[row][60][72]` so lane `t`
  reads its own slot's 72 values with 18 × 16 B loads (chain 18, no block registers), at the cost of
  8x worse store coalescing in both phase-1 shaders and a `[row][60][72]` rewrite of `mix_b_32:57-63`
  and of the `part` gate in the selftest. Keep in reserve.

So: **keep 72 phase-1 slices** (that is where the 72/80-CU occupancy win is), pipeline phase 2.

### 1.4 Gates for §1

1. `glslc -O --target-env=vulkan1.3 -Ishaders shaders/{mix_a_conv_32,mix_a_32,mix_b_32}.comp`
   + `spirv-val --target-env vulkan1.3 --scalar-block-layout <spv>`.
2. `RADV_DEBUG=shaderstats` on the three w32 pipelines: 0 spills, 0 scratch, LDS
   `mix_a_*_32` 960 B → 0 B, `mix_b_32` unchanged.
3. `cargo build --release && cargo test -p bespoke-cherry-inkling2`.
4. `selftest --filter mix_a_conv_32` (12/12: y / state / hist / **part** / dst bitwise, and
   row0(n=1) == row0(n=4,8)), plus `--filter mix_a_32`/`mix_b_32` if the suite has them.
5. `AUX_PROF=1 bench-ram 32768` A/B (≥6 fresh-process reps, 95 % CI) with `CHERRY_MIX32=0/1`;
   the §1.0 profile split reported alongside.
6. `spec-check --widths 0,1,2,3,4,7` = 0 mismatches (already the record's gate; must stay 0).

### 1.5 Risks for §1

* Row-count invariance is the one thing that must not move: it rests on (i) each row's WG set being
  identical for any n (grid `(72, n)`, `engine.rs:2963`) and (ii) ascending-k ordering. (1.1) keeps
  both; any "tree fold" or multi-accumulator variant breaks (ii).
* `pb`/`off` arithmetic is 64-bit float-index based; keep `ldf`'s float units (`base + i*4`) — the
  code above passes float indices, never byte offsets.
* Removing `red` from `mix_a_32.comp` removes that shader's only `barrier()`; grep confirms nothing
  else in the file depends on it.

---

## 2. ROI #17b follow-up — `attn_merge.comp` `xq_o` epilogue via `H[128]` LDS reuse

State: `CHERRY_MERGE_XQ_O` (`engine.rs:541-543`, default 0), epilogue `attn_merge.comp:120-171`,
region `b.xq + Q4_PF_MAX` (`engine.rs:551-553`, `:4140-4145`), reader `mmv_l_prexq`
(`engine.rs:4162-4163`). Measured: bit-exact but 14.15 vs 13.84-13.95 ms/step
(`engine/LOG.md:3137`); baseline spread ±0.11, so the +0.25 sits near 2σ — treat both numbers as
provisional and re-measure with reps (§2.5).

Why the current form is the wrong shape: it gathers each part's 8 values with
`subgroupShuffleXor` masks 1/2/4 (`:129-136`, ~12 shuffle instructions per lane on 16 lanes), keeps
`vv[8]`+`q[8]` live (16 VGPRs) across the tail of a shader that was tuned down to 64 VGPRs
(`engine.rs:4123`), and then runs a 32-lane XOR-1/2/4/8/16 butterfly (`:150-158`) with
identity values (`-3e38`, `-0.0`) to *emulate* x_quant's 4-lane tree.

### 2.1 Patch (replace `attn_merge.comp:120-171`)

`H[128]` already exists (`:20`) and is free at this point: the rot fold (`:107-116`) ends with a
barrier and reads `H[d]` after it, so one WAR barrier + one RAW barrier are all that is needed.
Because channel `d` maps to `H[d]` and lane `l = 4*blk_local + part` needs channels
`32*blk_local + 8*part .. +7` = `8l .. 8l+7`, the read is 32 B contiguous per lane — no shuffle
gather at all.

```glsl
    if (p.xq_o != 0u) {   // push constant -> uniform: both barriers are legal
        barrier();        // WAR: the rot fold above read H[d] after its last barrier
        H[d] = v;
        barrier();        // RAW: lanes 0..15 read H[8l .. 8l+7]
        uint l = d;
        if (l < 16u) {
            uint blk = gl_WorkGroupID.y * 4u + (l >> 2u);
            if (blk < p.o_blocks) {
                uint part = l & 3u;
                uint64_t dst = p.xq_o + (uint64_t(r) * uint64_t(p.o_blocks) + uint64_t(blk)) * 40ul;
                uint hi = 8u * l;   // 32 B-aligned: two ds_read_b128
                float vv[8] = { H[hi], H[hi + 1u], H[hi + 2u], H[hi + 3u],
                                H[hi + 4u], H[hi + 5u], H[hi + 6u], H[hi + 7u] };
                // x_quant.comp:47-52 verbatim: ascending 8-value max/sum, then xor 1 / xor 2
                float mx = 0.0, sum = 0.0;
                [[unroll]] for (uint j = 0u; j < 8u; ++j) { mx = max(mx, abs(vv[j])); sum += vv[j]; }
                mx = max(mx, subgroupShuffleXor(mx, 1u));
                mx = max(mx, subgroupShuffleXor(mx, 2u));
                sum += subgroupShuffleXor(sum, 1u);
                sum += subgroupShuffleXor(sum, 2u);
                float dx = mx / 127.0, inv = dx > 0.0 ? 1.0 / dx : 0.0;
                int q[8];
                [[unroll]] for (uint j = 0u; j < 8u; ++j) q[j] = clamp(int(round(vv[j] * inv)), -127, 127);
                U32(dst + uint64_t(2u * part) * 4ul).v[0] = pack4(q[0], q[1], q[2], q[3]);
                U32(dst + uint64_t(2u * part + 1u) * 4ul).v[0] = pack4(q[4], q[5], q[6], q[7]);
                if (part == 0u) {
                    F32(dst + 32ul).v[0] = dx;
                    F32(dst + 36ul).v[0] = sum;
                }
            }
        }
    }
```

Keep `uint64_t oi / float v / stf(p.dst, oi, v)` (`:117-119`) exactly as is — the f32 merge output is
still written, and `v` is the value x_quant would have quantized (`b.att` is `p.dst`,
`engine.rs:4163`).

### 2.2 Why this is bit-identical to `x_quant.comp`

* `x_quant.comp:41-46` computes `mx = max(mx, abs(v[j]))`, `sum += v[j]` over exactly 8 ascending
  values, `mx` from 0.0 and `sum` from 0.0, then `mx = xor1, xor2` and `sum += xor1, xor2`
  (`:48-52`). Here the same 8 values (same f32 bits, LDS round trip is exact), the same two-step
  tree, the same `dx = mx/127`, the same `inv`, the same `clamp(int(round(v*inv)), -127, 127)`
  (`:54-56`).
* The 4 lanes with the same `blk` are `l = 4*blk_local .. 4*blk_local+3` (`part = l & 3`), exactly
  x_quant's `t & 3` grouping inside one 4-lane group, so xor-1 pairs `(p0,p1)`, `(p2,p3)` and xor-2
  gives `(p0+p1)+(p2+p3)`. 4-lane groups are wave-internal for **both** wave32 and wave64 (masks
  < 4 never cross a 4-lane boundary).
* No identity tricks are needed (all 4 lanes of a group hold real values), so the signed-zero and
  NaN-identity reasoning at `:137-151` disappears entirely; NaN propagation matches x_quant because
  the operand order per `max` step is identical.
* Layout: 8 B per part at `2*part`, `dx` at 32, `sum` at 36 — same 40-byte block, same rows
  (`r*o_blocks + blk`), and `blk = WG.y*4 + (l>>2)` reproduces `d>>5`'s block split because
  `8l = 32*(l>>2) + 8*(l&3)`.

### 2.3 Barrier-divergence audit

* Both new barriers sit inside `if (p.xq_o != 0u)` — a push constant, uniform per dispatch — and
  **outside** `if (l < 16u)` / `if (blk < p.o_blocks)`, so every lane of every wave reaches them.
* The pre-existing `if (r >= tick_n(p.tick)) return;` (`:25`) is uniform per dispatch because the
  grid is `(k.n, 24, 1)` (`engine.rs:4151`) — unchanged hazard, not made worse.
* The rot branch's barriers (`:110-113`) are inside `if ((p.rot & 4u) != 0u)` — also a push constant.
* Net: +2 barriers per WG unrestricted (24 WGs × 48 layers = 1152 WGs, 4 waves each at
  `local_size_x = 128`/wave32), replacing ~19 shuffles + 8-gather + the 5-step 16/32-lane butterfly.

### 2.4 Is `engine.rs:4155`'s extra `rec.barrier(g)` redundant? — **Yes, provably**

`rec.group_end(g)` at `engine.rs:4113` closes the L1152 group and sets `pending` (`gpu.rs:810-814`).
`rec.dispatch(...)` at `:4151` then runs `if !self.grouped || … { self.barrier(g) }`
(`gpu.rs:911-913`), and `barrier()` is just `self.pending = true` (`gpu.rs:852-854`). The call at
`:4155` therefore sets an already-set flag: it emits **no** second `vkCmdPipelineBarrier` (only
`sync()` emits, `gpu.rs:859-885`, and it clears `pending`). Zero cost either way; delete it or keep it
as documentation of the RAW epoch. (The brief's `engine.rs:3932` is stale — that line is
`p(b.bkv.addr)` in the attn2 push.)

### 2.5 Gates / expectation for §2

* `selftest --filter attn_merge` (`selftest.rs:1429-1430`, `:6404`): 32/32 f32 bits vs
  `attn_merge_ref.comp` and 0 Q8_1 byte diffs vs `x_quant.comp`, over n ∈ {1,4}, chunks ≤ 16 and
  1200, `rot` ∈ {0,4}, both wave pipelines, plus the poisoned-region replay case.
* `RADV_DEBUG=shaderstats` both pipelines: 0 spills; expect **fewer** VGPRs than today (the 8-gather
  and its 16 live floats are gone).
* Paired `AUX_PROF=1 bench-ram 32768`, `CHERRY_MERGE_XQ_O=0/1`, ≥6 fresh-process reps each, 95 % CI.
  Expected net: 48 `x_quant` dispatches + their barriers removed (§3.1) ≈ 0.02-0.04 ms/step, against
  an epilogue cost that this design should push under the noise floor. **Adoption still requires the
  CI to clear the threshold; do not flip the default on the strength of the code shape alone** (the
  previous shape also looked free and measured +0.25).
* Only then unlock the `o` + residual-copy grouping deferred in `LOG.md:3114` /
  `deadends.md:2026-12-01 (o + residual copy epoch)`.

---

## 3. ROI #12 follow-up — how many `x_quant` dispatches a decode step really has

Model: Inkling-2-Mini, `D = 2304` (`engine.rs:12`), 24 physical layers, 48 slot visits
(`slot_layer`, `engine.rs:1159-1167`: s<24 → (s, pass 1); 24..35 → (s-18, pass 2); 36..47 →
(s-30, pass 3); `ensure!(nf == 8 && ns == 40)` at `:1613`), `NMAX = 2048` (`:591`), decode `n = 1`.

Which tensor names exist matters (branch selection), verified against the GGUF headers:
`blk.{1..23}.attn_res_query.weight` **present**, `blk.0` absent; `blk.{6..17}.loop_*_ctrl_*` and
`loop_msg_query.weight` present in the mainline-named file
(`/mnt/off/50-tool/model-building/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf`).
Caveat: the UD-IQ3_XXS file at `/mnt/off/bespoke/models/inkling2/` uses `loop_attn_down`-style names
and has **no** `loop_msg_query`/`loop_*_ctrl_*`, so it cannot run this engine's loop paths at all
(`lw.get` panics, `model.rs:299-301`) — it is a VENE-core artifact, not a cherry bench model.

### 3.1 Census (default toggles: `mix32=0`, `merge_xq_o=0`, `xq_fuse=0`, dot4 on)

| # | consumer | site | producer of R | dispatches/step |
|---|---|---|---|---|
| 1 | `q4_pf` for `nrm[0..2]`, !full (SWA) visits | `engine.rs:3513`, `:2367-2390` | `mix_b` (rq path: `nrm = src = b.inp[0]`, one shared region) | 39 |
| 2 | `q4_pf`, full visits (3 distinct `b.inp[0..2]`) | same | `mix_b` (nq = 3) | 8 × 3 = 24 |
| 3 | `q4_pf`, slot 0 only (ip 0, `attn_res_query` absent → `rmsnorm_n`) | `:3501-3505` | `rmsnorm_n` | 1 |
| 4 | `o` (`mmv_l` → `mmv_l_q4` with `xq_pre = 0`, `!rec.grouped`) | `engine.rs:4165` → `:2159` | `attn_merge` (`b.att`) | 48 |
| 5 | head (`mmv7_*_dot4`, `nout ≤ 8`) | `engine.rs:5227` | `gather` (`b.hg`) | 1 |

**Total = 113 `x_quant` dispatches per decode step** (`113 × 2` barrier flags from
`engine.rs:2282/2285`). With `CHERRY_MERGE_XQ_O=1`: **65**. Plus `CHERRY_XQ_FUSE=1`: **64**
(only row 3 is removable by the rmsnorm epilogue).

Zero-dispatch paths, confirmed: FFN gate_up is `mmv_moe_situ` (`engine.rs:4355`, reads `b.xn`
f32), FFN down is `mmv_moe` (`:4428`, f32 `b.act`), router is `router_gemv1`/`router`
(fmt-0 F32), `gemm_moe`'s internal `x_quant` (`:2598`) is prefill/verify only (`mmq` requires
`tn ∈ {64,128} && tx == 16`), `x_quant_pf` (`:2331`) needs `pf()`, `gemm_prexq/gemm_inner`
(`:2418`) needs prefill.

Breakdown of producers for the 64 attention-input dispatches: **63 follow `mix_b`** (rows 1-2), 1
follows `rmsnorm_n` (row 3), **0 follow `ctrl.comp`**. That is the ROI #12 headline: the fused
`rmsnorm` epilogue can only ever remove 1 dispatch on this model, so the audit's "-0.25..-0.30 ms"
target (built on "153 dispatches", `kernel-kb/records/2026-12-01_roi12-rmsnorm-xq_attempt01.md:10`)
is not reachable from that kernel, and its 153 figure does not match the code (my 113/65 above is
derived line by line; re-derive before quoting either number).

### 3.2 The real lever for the 63: a `mix_b` Q8_1 epilogue (feasible, bit-exact; separate ROI)

`mix_b.comp:88-96` writes `a` (the normed, gated value) for `i = sl*256 + t*4` with `vec4` per lane (store at `:95`) —
i.e. lane `t` owns 4 consecutive channels. In x_quant's terms a part owns 8 consecutive values, so a
part is **two adjacent lanes**. That is enough to reproduce x_quant exactly, with no LDS:
`sum_part = ((((s_own4) + w4) + w5) + w6) + w7` where `s_own4` is the ascending 4-chain of this lane
and `w*` are the neighbour's 4 values (`subgroupShuffleXor(v, 1)` on a `vec4`), which equals the
ascending 8-chain `x_quant.comp:45` computes (same left-association). Then xor-2 and xor-4 combine
the four parts as `(p0+p1)+(p2+p3)` — masks 1/2/4, all inside 8 lanes. `mx` is exact regardless of
order; `dx`, `inv`, `q`, layout as in §2.1. Stores: only lanes with `(t&1)==0 && (t&7)==0`-style
lane-guards write bytes, `dx`/`sum` from the part-0 lane.
This is the only way to remove up to 63 dispatches + 126 barriers per step; `mix_b_32` cannot
(1 channel per lane → a 32-lane transpose, `deadends.md` 2026-12-01 "mix_b_32 … no partner vec4").
Do not start it before §1 lands, since it touches the same w32 pair — but note it would also make
ROI #12's 5.3 ms-scale `x_quant` count drop by 63, not 1.

### 3.3 `ctrl.comp` mode 2: geometry, and why it cannot emit Q8_1 blocks

Facts:
* `layout(local_size_x = 256)` (`ctrl.comp:13`), push `ctrl.comp:14-19`.
* Grids: batch3 = `(k.n, same ? 4 : 6, 1)` (`engine.rs:4536`); single control = `(k.n, 2, 1)`
  (`engine.rs:4542`). `y` selects cur-half (`y < ncur`) or msg-half (`y - ncur`), `off = norm_cur ?
  0 : D` (`ctrl.comp:45`).
* Channel ownership: lane `t` owns `i = t + 256*j` for `j = 0..11` (`ctrl.comp:38-42`, `:58-61`) —
  **strided by 256, one channel per lane per j**.
* Output: the concat gate buffer `g` (`ctrl.comp:56-60`), `[row][2D]`, consumed by `ctrl_down_ks8`
  (`engine.rs:4546-4566`) whose weight is fmt 0 (F32, `ks8_shape` requires `t.fmt == 0`,
  `engine.rs:4494`) → a plain F32 GEMV: **no Q8_1 reader exists for `g` at all**.
* `b.nrm[j]` is produced downstream by `ctrl_post_w4` + `rmsnorm_n` (`engine.rs:4658-4669`), not here.

Two independent structural blockers, then:
1. **Wrong buffer** (same class as `ctrl_post_w4` in `deadends.md:2026-12-01`): mode 2's output feeds
   an F32 GEMV, not a dot4 kernel. Q8_1 blocks emitted there would have zero readers.
2. **Wrong ownership**: a 32-channel block's values live one-per-lane across lanes `32b..32b+31`
   (for blocks `b < 8`, all in `j = 0`; deeper blocks straddle j-slices). x_quant needs 4 lanes ×
   8 consecutive channels, so a 32→4 transpose (LDS staging of the row + a 4-lane re-read, or 8
   gather shuffles) would be required — i.e. you would rebuild `rmsnorm`'s epilogue inside a kernel
   whose output nobody quantizes. Not worth it.
3. Even the count is unattractive: mode 2 at decode runs only for the **FFN** control (24 messages
   visits, `engine.rs:4188`, `nc == 1` → `(n, 2, 1)`); the batch3 attention variant is dead on this
   model because `rq.is_some()` for every messages visit (`attn_res_query` on blocks 1..23), so
   `nrm` takes the `src` branch (`engine.rs:3484-3485`) and `controls()` for the attention side is
   never reached.

**Verdict: do not fuse into `ctrl.comp` mode 2 or mode 1.** The norm producer that matters for the
attention input is `mix_b` (§3.2); the FFN-side `b.xn`/`b.nrm` producer (`ctrl_post_w4` +
`rmsnorm_n`) already has the negative finding in `deadends.md:2026-12-01`.

---

## 4. Commands (for the implementing worker)

```sh
# shaders
glslc -O --target-env=vulkan1.3 -Ishaders -o /tmp/mix_b_32.spv    shaders/mix_b_32.comp
glslc -O --target-env=vulkan1.3 -Ishaders -o /tmp/mix_a_conv_32.spv shaders/mix_a_conv_32.comp
glslc -O --target-env=vulkan1.3 -Ishaders -o /tmp/mix_a_32.spv    shaders/mix_a_32.comp
glslc -O --target-env=vulkan1.3 -Ishaders -o /tmp/attn_merge.spv  shaders/attn_merge.comp
spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/<each>.spv

# build + unit tests (build.rs compiles every shader, engine/build.rs:1-27)
cargo build --release
cargo test -p bespoke-cherry-inkling2

# on-card gates
./target/release/cherry-inkling2-vulkan selftest --device <pci> --filter mix_a_conv_32
./target/release/cherry-inkling2-vulkan selftest --device <pci> --filter attn_merge
AUX_PROF=1 RADV_DEBUG=shaderstats ./target/release/cherry-inkling2-vulkan \
  bench-ram 32768 --steps 64 --warm 8 --qsa <indexer>          # x CHERRY_MIX32=0/1, CHERRY_MERGE_XQ_O=0/1
./target/release/cherry-inkling2-vulkan spec-check --widths 0,1,2,3,4,7
```

## 5. Ledger obligations (ground rule 4/0)

* §1: `kernel-kb/records/<date>_roi19-mix32-phase2-blocked_attempt01.md` with the §1.0 profile split,
  the filtered/unfiltered A/B, and the `part`-bit-equality result; `kernel-kb/index.md` row; replace
  the `deadends.md:86` line with the measured outcome (it is currently a "72-slice reduction
  regresses" claim that the source does not support — the phase-1 LDS/60-add shape and phase-2 chain
  are now separated and each has its own fix).
* §2: append to `records/2026-12-01_attn-merge-q4o_attempt01.md` (or a `-attempt02`) with the LDS
  epilogue's byte-compare counts and the paired A/B CI; only then the default flip.
* §3: correct the 153-dispatch figure in `records/2026-12-01_roi12-rmsnorm-xq_attempt01.md:10` and in
  the `deadends.md` ROI #12 rows; record the 113/65/64 census and the `mix_b`-epilogue finding.
