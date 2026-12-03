# Design #1, ready-to-apply spec: row-parallel `mix_a_conv` for verify (n = 2..8)

**Date:** 2026-11-30. **Target:** `bespoke-infer/cores/cherry-inkling2-vulkan`.
**Plan item:** `verify_95pct_plan.md` §5 rank 1 — 91 fused phase-1 dispatches run 9 WGs looping all n
rows with a full WG barrier per row. Map WG to (row, slice): grid `(1, 9)` → `(n, 9)` = 18/36/72 WGs
for n = 2/4/8, zero row-loop barriers (273 removed at n=4, 637 at n=8, on 91 dispatches).
**Constraint honored:** no repo file edited, no GPU run. Only `glslc`/`spirv-val`/`spirv-opt` were run.

**Status: READY TO APPLY.** Both drafted shaders pass `glslc -O --target-env=vulkan1.3 -I.` +
`spirv-val --target-env vulkan1.3` + `spirv-opt -O` (identical flags to `engine/build.rs`). Push-block
member offsets verified against the SPIR-V and against the Rust `Push` auto-alignment builder.

---

## 0. The three audit questions, answered

### Q1: does row `b` read only `x[0..b]` + old `conv_state`, making all rows independent?

**For the products (conv output, Gram, query dots): YES. For the conv_state *lifecycle*: NO — and
that is the whole design.** Per-WG (row `b` = `r0 + b`, channel column `i`) access map, derived from
`mix_a_conv.comp` (`xin`/`past`/`conv_row`/`commit`/`capture`/`mix_row`):

| access | address | other writers/readers inside the dispatch |
|---|---|---|
| READ `x[r0+j][c]` (static) or `dn[(r0+j)*k+e][c]`, `rw[(r0+j)*k+e]` | j ≤ b | none (inputs written by earlier groups; `GF32` coherent loads for `rw`) |
| READ old state taps | row `b` reads `past(seq, t)` for t = 3+i−k < 3, k > i ⇒ **t ∈ {b..2}** (row 0: {0,1,2}; row 1: {1,2}; row 2: {2}; rows ≥ 3: {}) | **`commit` writes taps {0,1,2}** ⇒ commit must not overlap rows 0..2 |
| WRITE `y[r0+b][c]` (= `p.cy` = `b.x`, incl. the `acc` read-modify-write of the same address) | row-owned | every row's mix reads only its own row (`fused && st[s]==cy` uses the register `xout`, never re-reads global); other dispatches in the same group never read `b.x` (guaranteed by the `PendingConv` flush protocol, engine.rs:778-780, 3054-3056, debug_assert engine.rs:2556) |
| READ `st[s][(r0+b)*D + i]` | row-owned | disjoint across rows |
| READ `q[qi*D + i]` | weight, stable | none |
| WRITE `part[((r0+b)*9 + sl)*60 + t]` | row+slice-owned (`grid.y` stays 9) | none |
| `capture` (WG row 0 only today): READ old taps {0,1,2} + `xin[0..nseq-1]`, WRITE `hist[seq][0..3+nseq)[coff+c]` | `hist` block | **no other writer in the dispatch or the step** (only `conv_rewind`, a later barriered dispatch reads it) |
| WRITE `red[4][60]` | WG-local shared | none |

The Gram products (15 active for NS=5) and query dots (NS*NQ) inside `mix_row` read only row-owned
addresses ⇒ 100 % row-independent. **The only cross-row coupling is the conv_state read/commit
ordering.** The caller gate (engine.rs:2540) proves all rows are one run:
`k.n <= 8 && (k.n == 1 || k.spec == 2 && k.runs1)` with `runs1` = all rows same sequence
(engine.rs:4116), and `write_tick` (engine.rs:2386-2417) writes row 0 = `(seq, r0=0, nseq=n)` with
`tick[0] = n`. So reading row 0 metadata for the whole batch (as the current shader already does)
is sound; row table entries r ≥ 1 are never read by the row-parallel variant either.

### Q2: which single WG writes updated `conv_state`/`hist`, race-free and bit-identical?

**Verified negative result first (this kills the "row n−1 commits" hypothesis in the task):** with
`grid = (n, 9)` and no cross-workgroup sync available in one Vulkan dispatch, a commit done by WG
`b == n−1` (or any single WG) inside `mix_a_conv` **races**: the commit writes taps {0,1,2} while
rows 0, 1, 2 (WGs that may still be running) read taps {0,1,2}/{1,2}/{2} in `conv_row`, and WG 0's
`capture` reads taps {0,1,2}. Identical-valued WAW would be benign; a reordered **read-after-write
of different values is not**. An atomic spin-counter would fix it but adds a cross-WG hazard class
and ACO-visible atomics for 91 dispatches — rejected.

**Design (adopted):**
- `hist`: unchanged — WG `(b == 0, sl)` runs the existing `capture()` verbatim. `hist` has no
  in-dispatch competitor; values are pure copies ⇒ bit-identical by construction.
- `conv_state`, **n == 1**: unchanged — the single row-0 WG captures, convs, commits inline, mixes
  (the only old-tap reader in that dispatch is that same WG; no race possible). 9 WGs, grid `(1, 9)`.
- `conv_state`, **n = 2..8**: **no WG writes it inside `mix_a_conv`** (phase 1 becomes read-only w.r.t.
  `conv_state`). The commit runs in the **phase-2 `mix_b` dispatch**, which the recorder always places
  after a **full pipeline barrier** (`Rec::group_end` → `barrier` → `sync` emits
  `vkCmdPipelineBarrier` covering SHADER_WRITE→SHADER_READ/WRITE, gpu.rs:788-836; dispatch sites
  engine.rs:2221-2232: L842 group → barrier → L847 group). Writers there: the WGs of `mix_b` grid
  `(n, 36)` with `x == 0` (row 0 — commit reads only row metadata, writes only state) and
  `y % 4 == 0` — exactly **9 workgroups × 64 threads × vec4 channels = 2304 channels**, a verified
  exact partition of `[0, D)` (each channel written exactly once: `channel = sl*64 + t*4 + u`,
  `sl ∈ {0,4,…,32}`; checked exhaustively, §4). Race analysis:
  - vs phase 1 (old-tap reads): separated by the L842→L847 barrier — zero RAW.
  - within `mix_b`: other mix_b WGs read activation `st` buffers, never the conv_state block;
    two pending convs can never share a `mixes()` call (only the `am`/final mix carry `conv:`; the
    paired `msg_mix` has `conv: None`, engine.rs:2526+2557-2563; each fused conv has a distinct
    visit → distinct `conv_state(v)` block, engine.rs:2127-2129) — zero WAW.
  - `n == 2` reads old tap 2 inside the commit (`h[0] = past(seq, 2)`): the same thread loads all
    three `h[]` before any store (existing `commit()` shape) ⇒ same-thread program order.
  - commit values are produced by the **same `commit()` math** as today (identical `xin`/`past`),
    and mix_b's channel indices equal mix_a_conv's channel indices ⇒ final `conv_state` bytes are
    bit-identical to the row-serial shader and to `conv.comp` mode 2 (the pair reference).

Note on `mix_b`'s tiling: its threads cover 256 channels per WG at grid.y stride 64 (4× overlapping
tiles writing identical values — existing benign behavior). The `y % 4` filter makes the **state
stores** non-overlapping; identical-value WAW would be benign anyway, but exact partitioning is
cheaper and easier to audit.

### Q3: behavior per shape

| shape | phase 1 | conv_state commit | hist |
|---|---|---|---|
| n == 1 (decode, incl. spec-2 depth) | `mix_a_conv` grid **(1, 9)** — path byte-identical to today | inline in the n==1 WG (unchanged) | inline capture (unchanged) |
| n = 2..8 verify, `spec=2`, `runs1` (widths 0..7 → n = 1..8) | `mix_a_conv` grid **(n, 9)** = 18/36/72 WGs, one row per WG, **0 row-loop barriers** | `mix_b` grid (n, 36), WGs x==0, y%4==0 (9 WGs), gate `cstate != 0 && nseq >= 2` | WG (0, sl) capture, `nseq <= 8` cap (unchanged) |
| flushed pending convs (6 per verify: tap/bank slots 4/5/17/28/35/46, rq-less rmsnorm, engine.rs:3836-3895) | plain `conv.comp` mode 2 grid (9, 1) + plain `mix_a` + `mix_b` (cstate = 0) | inside conv.comp mode 2 (unchanged) | inside conv.comp (unchanged) |
| n = 9..NMAX decode batches (multi-seq) | gate `n <= 8` ⇒ never fused: plain conv + mix_a (unchanged) | conv.comp (unchanged) | n/a (spec != 2 or not runs1) |
| prefill n = 16..2048 | gate `!k.pf()` ⇒ never dispatched (`mix_a_conv` untouched behaviorally); `mixes()` passes the zero commit block | conv state committed by the prefill conv path (unchanged) | n/a |
| `CHERRY_MIX32=1` | fusion forces the wave64 pair (`ms.iter().all(|m| m.conv.is_none())` gate, engine.rs:2184) — `mix_a_32`/`mix_b_32` unchanged | n/a (no fusion on w32) | n/a |

Barrier removal is structural, visible in the compiled SPIR-V: baseline `mix_a_conv.spv` contains
3 `OpControlBarrier` (mix_row reduction barrier × 2 inlined call sites + the row-loop barrier); the
v2 module contains 2 (the loop is gone). `mix_b` keeps exactly its 2 existing barriers — the commit
block adds none (it sits after the last barrier, before barrier-free code).

---

## 1. Shader 1/2: `engine/shaders/mix_a_conv.comp` — full replacement

Only `main()` changes; `xin/past/conv_row/commit/capture/mix_row` are byte-identical to the shipping
shader. `commit()` stays in the module (used by the n==1 path).

```glsl
#version 460
// mix_a_conv.comp with compact active products: 21 Gram + NS*NQ query dots instead of 60.
// Specialize NS/NQ (constant IDs 0/1). Active partial values keep the exact wave64 reduction tree.
// Verify row-parallel (design #1): for n = 2..8 the grid is (n, D / 256) and workgroup (b, sl) owns
// batch row r0 + b alone - no row loop, no per-row barriers, 9 -> 9*n workgroups. The workgroup READS
// conv_state (conv taps, hist capture) but never WRITES it: the post-batch state commit runs in the
// phase-2 mix_b (the next barriered group), where no phase-1 tap read can still be in flight. For
// n == 1 the unchanged single-workgroup path runs (capture, conv, inline commit, mix in one WG).
#include "common.glsl"
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint NS = 5u;
layout(constant_id = 1) const uint NQ = 1u;
layout(push_constant, scalar) uniform P {
    uint64_t st[6]; uint64_t q, part, tick; uint ns, nq, D;
    uint32_t pad; uint64_t cx, cy, cw, cstate, cdn, crw;
    uint cC, ccoff, csstride, cld; float cnorm; uint cflags, ck; uint64_t chist;
} p;
shared float red[4][60];
float xin(uint row, uint c) {
    if ((p.cflags & 2u) != 0u) {
        float s = 0.0;
        for (uint e = 0u; e < p.ck; ++e) s += GF32(p.crw).v[row * p.ck + e] * ldf(p.cdn, uint64_t((uint64_t(row) * p.ck + e) * p.cld + c));
        return s;
    }
    return ldf(p.cx, uint64_t(row) * p.cld + c);
}
float past(uint seq, uint tap, uint c) {
    uint totc = p.csstride / 3u;
    return ldf(p.cstate, uint64_t(uint64_t(seq) * p.csstride + tap * totc + p.ccoff + c));
}
float conv_row(uint r, uint r0, uint seq, int i, uint c) {
    float xs[4];
    for (int k = 0; k < 4; ++k) { int j = i - k; xs[k] = j >= 0 ? xin(r0 + uint(j), c) : past(seq, uint(3 + j), c); }
    float o = 0.0;
    for (uint j = 0u; j < 4u; ++j) o += xs[3u - j] * F32(p.cw).v[c * 4u + j];
    uint64_t yi = uint64_t(r) * p.cld + c;
    float res = (xs[0] + o) * p.cnorm;
    if ((p.cflags & 1u) != 0u) res = ldf(p.cy, yi) + res;
    stf(p.cy, yi, res); return res;
}
void commit(uint r0, uint seq, uint nseq, uint c) {
    float h[3];
    for (uint k = 0u; k < 3u; ++k) {
        int j = int(nseq) - 3 + int(k);
        h[k] = j >= 0 ? xin(r0 + uint(j), c) : past(seq, uint(int(k) + int(nseq)), c);
    }
    uint totc = p.csstride / 3u;
    for (uint k = 0u; k < 3u; ++k) stf(p.cstate, uint64_t(uint64_t(seq) * p.csstride + k * totc + p.ccoff + c), h[k]);
}
void capture(uint seq, uint r0, uint nseq, uint c) {
    uint totc = p.csstride / 3u; uint64_t hb = p.chist + uint64_t(seq) * 11u * totc * 4u;
    for (uint k = 0u; k < 3u; ++k) stf(hb, k * totc + p.ccoff + c, past(seq, k, c));
    for (uint j = 0u; j < nseq; ++j) stf(hb, (3u + j) * totc + p.ccoff + c, xin(r0 + j, c));
}
void mix_row(uint r, uint i, bool in_, float xout, bool fused) {
    uint t = gl_LocalInvocationID.x;
    float v[NS], qv[NQ];
    for (uint s = 0u; s < NS; ++s) v[s] = in_ ? (fused && p.st[s] == p.cy ? xout : ldf(p.st[s], uint64_t(uint64_t(r) * p.D + i))) : 0.0;
    for (uint qi = 0u; qi < NQ; ++qi) qv[qi] = in_ ? F32(p.q).v[qi * p.D + i] : 0.0;
    {
        for (uint s = 0u; s < NS; ++s) for (uint s2 = s; s2 < NS; ++s2) {
            float x = subgroupAdd(v[s] * v[s2]);
            if (subgroupElect()) red[gl_SubgroupID][s * 6u + s2] = x;
        }
        for (uint s = 0u; s < NS; ++s) for (uint qi = 0u; qi < NQ; ++qi) {
            float x = subgroupAdd(v[s] * qv[qi]);
            if (subgroupElect()) red[gl_SubgroupID][36u + s * 4u + qi] = x;
        }
    }
    barrier();
    if (t < 60u) {
        uint s = t / 6u, s2 = t % 6u;
        bool is_active = t < 36u ? (s < NS && s2 >= s && s2 < NS) : ((t - 36u) / 4u < NS && (t - 36u) % 4u < NQ);
        float sum = 0.0;
        if (is_active) for (uint w = 0u; w < gl_NumSubgroups; ++w)
            sum += red[w][t < 36u ? s * 6u + s2 : 36u + ((t - 36u) / 4u) * 4u + (t - 36u) % 4u];
        stf(p.part, uint64_t((uint64_t(r) * gl_NumWorkGroups.y + gl_WorkGroupID.y) * 60u + t), sum);
    }
}
void main() {
    uint sl = gl_WorkGroupID.y, t = gl_LocalInvocationID.x, i = sl * 256u + t;
    bool in_ = i < p.D; uint nrows = tick_n(p.tick);
    uint b = gl_WorkGroupID.x;
    if (b >= nrows || nrows == 0u) return;
    // The caller gates the fusion on a single run covering every row (n == 1, or spec-2 verify with
    // runs1), so row 0's (seq, r0, nseq) describes the whole batch: nseq == nrows, r0 == 0.
    uint seq = row_seq(p.tick, 0u), r0 = row_r0(p.tick, 0u), nseq = row_nseq(p.tick, 0u);
    if (nrows == 1u) {
        // decode row: unchanged single-workgroup path - capture, conv, inline commit (the only state
        // reader of this dispatch is this workgroup), mix; grid (1, D / 256).
        float xout = 0.0; bool fused = false;
        if (in_ && nseq == 1u) {
            if (p.chist != 0u) capture(seq, r0, nseq, i);
            xout = conv_row(0u, 0u, seq, 0, i); commit(0u, seq, 1u, i); fused = true;
        }
        mix_row(0u, i, in_, xout, fused);
        return;
    }
    // Row-parallel verify (n = 2..8): WG (b, sl) owns row r0 + b. conv_state is read-only here
    // (taps b..2 for rows < 3, the hist snapshot on WG 0); the state commit is mix_b's job in the
    // phase-2 group. mix_row keeps the per-workgroup shared-memory barrier only.
    if (b == 0u && in_ && p.chist != 0u && nseq <= 8u) capture(seq, r0, nseq, i);
    float xout = 0.0; bool fused = false;
    if (in_) { xout = conv_row(r0 + b, r0, seq, int(b), i); fused = true; }
    mix_row(r0 + b, i, in_, xout, fused);
}
```

Push layout is **unchanged** (still the 176-byte block asserted at engine.rs:2163 and
selftest.rs:1623).

## 2. Shader 2/2: `engine/shaders/mix_b.comp` — full replacement

The phase-1 partial math is byte-identical. Added: a 9-field commit block at the push tail
(`cstate == 0` ⇒ no commit) and the commit branch (no new barriers; placed after the last `barrier()`
and before the `i >= D` return, which the 9 commit WGs never take: their max `i` is
`32*64 + 63*4 = 2300 < 2304`).

```glsl
#version 460
// mix_b.comp math, one wave64 per 64-channel output tile, vec4 loads/stores.
// Partial reduction and coefficient order are unchanged; more output tiles raise CU coverage.
// Decode P0 addendum: when the mix carries a deferred convolution (cstate != 0) and the batch has
// n >= 2 rows, the post-batch conv-state commit runs HERE (grid.x row 0, every 4th tile: the vec4
// threads of a workgroup cover 256 channels, so the sl % 4 == 0 tiles partition [0, D) exactly).
// The row-parallel phase-1 workgroups of mix_a_conv read conv_state but never write it; this
// dispatch follows the phase-1 barrier, so the old taps can no longer be read while they are
// rewritten. Bit-identical to conv.comp mode 2 / the mode-1 commit (same commit() math). For n == 1
// the commit stays inline in mix_a_conv (cstate is passed but the n >= 2 gate skips it here).
#include "common.glsl"
layout(local_size_x = 64) in;
layout(push_constant, scalar) uniform P {
    uint64_t st[6]; uint64_t q, dst, tick, part; uint64_t nw[3];
    uint ns, nq, D, ostride; float eps;
    uint32_t pad;
    uint64_t cx, cdn, crw, cstate; // conv commit block: cstate == 0 -> no commit
    uint ccoff, csstride, cld, cflags, ck;
} p;
shared float tot[60];
shared float coef[4][6];
shared float osc[4];
float xin(uint row, uint c) {
    if ((p.cflags & 2u) != 0u) {
        float s = 0.0;
        for (uint e = 0u; e < p.ck; ++e) s += GF32(p.crw).v[row * p.ck + e] * ldf(p.cdn, uint64_t((uint64_t(row) * p.ck + e) * p.cld + c));
        return s;
    }
    return ldf(p.cx, uint64_t(row) * p.cld + c);
}
float past(uint seq, uint tap, uint c) {
    uint totc = p.csstride / 3u;
    return ldf(p.cstate, uint64_t(uint64_t(seq) * p.csstride + tap * totc + p.ccoff + c));
}
void commit(uint r0, uint seq, uint ns, uint c) {
    float h[3];
    for (uint k = 0u; k < 3u; ++k) {
        int j = int(ns) - 3 + int(k);
        h[k] = j >= 0 ? xin(r0 + uint(j), c) : past(seq, uint(int(k) + int(ns)), c);
    }
    uint totc = p.csstride / 3u;
    for (uint k = 0u; k < 3u; ++k) stf(p.cstate, uint64_t(uint64_t(seq) * p.csstride + k * totc + p.ccoff + c), h[k]);
}
void main() {
    uint r = gl_WorkGroupID.x, sl = gl_WorkGroupID.y, t = gl_LocalInvocationID.x;
    if (r >= tick_n(p.tick)) return;
    uint nsl = 9u; // phase-1 partial layout stays 9 x 60; output tiling is independent
    if (t < 60u) {
        float s = 0.0;
        for (uint k = 0u; k < nsl; ++k) s += ldf(p.part, uint64_t((uint64_t(r) * nsl + k) * 60u + t));
        tot[t] = s;
    }
    barrier();
    if (t < p.nq) {
        uint qi = t; float isd = 1.0 / sqrt(float(p.D));
        float rr[6], sc[6], m = -1e30;
        for (uint s = 0u; s < p.ns; ++s) {
            rr[s] = 1.0 / sqrt(tot[s * 7u] / float(p.D) + 1e-6);
            sc[s] = tot[36u + s * 4u + qi] * rr[s] * isd; m = max(m, sc[s]);
        }
        float l = 0.0;
        for (uint s = 0u; s < p.ns; ++s) { sc[s] = exp(sc[s] - m); l += sc[s]; }
        float c[6];
        for (uint s = 0u; s < 6u; ++s) c[s] = s < p.ns ? sc[s] / l * rr[s] : 0.0;
        for (uint s = 0u; s < 6u; ++s) coef[qi][s] = c[s];
        if (p.eps > 0.0) {
            float o2 = 0.0;
            for (uint s = 0u; s < p.ns; ++s) for (uint s2 = 0u; s2 < p.ns; ++s2)
                o2 += c[s] * c[s2] * tot[min(s, s2) * 6u + max(s, s2)];
            osc[qi] = 1.0 / sqrt(max(o2, 0.0) / float(p.D) + p.eps);
        }
    }
    barrier();
    uint i = sl * 64u + t * 4u;
    // Deferred-conv state commit (see the header): row 0's workgroups, sl % 4 tiles; every channel of
    // [0, D) exactly once. The loads (old taps when nseq < 3) all precede the stores within a thread.
    if (p.cstate != 0u && r == 0u && (sl & 3u) == 0u) {
        uint nseq = row_nseq(p.tick, 0u);
        if (nseq >= 2u) {
            uint r0 = row_r0(p.tick, 0u), seq = row_seq(p.tick, 0u);
            for (uint u = 0u; u < 4u; ++u) commit(r0, seq, nseq, i + u);
        }
    }
    if (i >= p.D) return;
    vec4 v[6];
    for (uint s = 0u; s < 6u; ++s) v[s] = s < p.ns ? V4(p.st[s] + uint64_t(uint64_t(r) * p.D + i) * 4u).v[0] : vec4(0.0);
    for (uint qi = 0u; qi < 4u; ++qi) if (qi < p.nq) {
        vec4 a = vec4(0.0);
        for (uint s = 0u; s < 6u; ++s) a += coef[qi][s] * v[s];
        if (p.eps > 0.0) a = (a * osc[qi]) * V4(p.nw[min(qi, 2u)] + uint64_t(i) * 4u).v[0];
        V4(p.dst + uint64_t(qi * p.ostride + uint64_t(r) * p.D + i) * 4u).v[0] = a;
    }
}
```

**Push offsets (from `spirv-dis mb.spv`, verified):** eps@120, pad@124, cx@128, cdn@136, crw@144,
cstate@152, ccoff@160, csstride@164, cld@168, cflags@172, ck@176 ⇒ block 180 B. The Rust `Push`
builder (`gpu.rs:726-748`) auto-aligns u64 to 8 ⇒ appending `.p(×4).u(×5)` to the existing 124-byte
prefix lands at exactly the same offsets. `dispatch` pads to the fixed 256 B range
(`push_bytes = 256`, gpu.rs:433), so all old short pushes read zeros in the new fields.

## 3. Rust changes — `engine/src/engine.rs`

### 3.1 `K::mix_a_conv` (engine.rs:2140-2172): grid + doc

```rust
    /// Decode P0: dispatch `mix_a_conv.comp` - mix_a phase 1 with the preceding short convolution folded in
    /// (bit-identical to conv.comp mode 2 + mix_a). `push_a` is the item's mix_a phase-1 push (identical
    /// prefix, offsets 0..84); the conv block is appended at 88 on (exact 176-byte scalar layout, see the
    /// shader). Grid (n, D / 256, 1): workgroup (b, sl) owns batch row b of the single gated run
    /// (n == 1, or the spec-2 verify batch with all rows in one run - the caller gates on it). For n == 1
    /// the workgroup captures/commits the state inline; for n = 2..8 phase 1 is conv_state READ-ONLY and
    /// the post-batch commit runs in the phase-2 `mix_b` of this item (see `mixes`).
```
and the dispatch tail:
```rust
        rec.dispatch(self.g(), &p, &push, (self.n as u32, D.div_ceil(256) as u32, 1));
```
(was `(1, D.div_ceil(256), 1)`; `self.n == tick_n` by `write_tick`).

### 3.2 `K::mixes` (engine.rs:2193-2214): the `mix_b` commit block

Inside the `pushes` closure, after the existing `let b = b.p(m.q)…f(eps);` line (engine.rs:2212),
replace that `let b = …;` binding's tail so the closure ends:

```rust
                let b = b.p(m.q).p(m.dst).p(self.tick).p(part).p(nw[0]).p(nw[1]).p(nw[2]).u(m.states.len() as u32).u(m.nq as u32).u(D as u32).u(m.ostride as u32).f(eps);
                // Design #1: a deferred conv commits its conv_state in this phase-2 dispatch (the row-parallel
                // mix_a_conv workgroups read the state but never write it; the phase-1 barrier precedes the mix_b
                // group). A mix without a deferred conv gets the zero block and commits nothing.
                let b = match m.conv {
                    Some(pc) => {
                        let (dn, rw, kk) = pc.ci.comb.unwrap_or((pc.x, pc.x, 0));
                        b.p(pc.x).p(dn).p(rw).p(self.conv_state(pc.v))
                            .u(pc.coff as u32).u((3 * CONV_C) as u32).u(D as u32)
                            .u(pc.ci.acc as u32 | (pc.ci.comb.is_some() as u32) << 1)
                            .u(kk)
                    }
                    None => b.p(0).p(0).p(0).p(0).u(0).u(0).u(0).u(0).u(0),
                };
                assert_eq!(b.0.len(), 180, "mix_b push layout");
                (a, m.conv.as_ref(), b)
```

`CONV_C`, `D`, `K::conv_state`, `PendingConv` are already in scope in that impl block. The
`cstate == 0` runtime gate (no extra pipeline / specialization variant) keeps the single
`pipe("mix_b", &[])` site; mix_b's added cost for the ~97 unfused verify dispatches and prefill is
one uniform push word test per thread.

### 3.3 Doc-comment truthfulness (no behavior)

- engine.rs:774-778 (`PendingConv`): change "commits the state / L-006 history exactly as `conv_mode`'s
  mode-2 dispatch did" to: "…captures the L-006 history in phase 1 exactly as `conv_mode`'s mode-2
  dispatch did and commits the state inline for n == 1, in the phase-2 `mix_b` (commit block below)
  for the n = 2..8 verify batch".
- engine.rs:2175-2179 (`mixes`): extend with "the item with `Some(conv)` carries the conv commit block
  in its phase-2 push (`mix_b` writes the post-batch conv_state for n >= 2)".
- engine.rs:66 (tune-choices note): append "(row-par redesign 2026-11-30: n = 2..8 grid (n, 9), state
  commit in mix_b; mix_a_conv_check re-validated bitwise)".

### 3.4 No other call sites change

`grep '"mix_b"'`: engine.rs:2188 (the only engine dispatch) and selftest.rs:1725 (`mix32_check` builds
a 124-byte pushb — still valid: dispatch pads to 256 B, so `cstate` reads 0 and the commit branch is
skipped; leave as is or extend with `.p(0).p(0).p(0).p(0).u(0).u(0).u(0).u(0).u(0)` for symmetry).
`build.rs` compiles `shaders/*.comp` automatically with exactly the flags used for validation — no
registration needed. `mix_a_32`/`mix_b_32` are untouched (fusion never pairs with w32, engine.rs:2184).

## 4. Rust changes — `engine/src/selftest.rs::mix_a_conv_check` (full replacement, :1551-1655)

Extends the pair-parity check to the row-parallel shader: fused arm grid `(n, 9)`; **both arms run
phase 2** (mix_b), the fused arm carrying the commit block — so state/hist comparison now proves the
**commit-moved-to-mix_b** equivalence, and `dst` adds output parity. Cases: n = 1 (inline commit,
mix_b gate off), **n = 2 (the commit's `past(tap 2)` path)**, 4, 8 (hist cap `nseq <= 8`).

```rust
/// Decode P0 + design #1: the fused conv + depth-mix phase 1 (row-parallel `mix_a_conv`, grid
/// n x 9; the n >= 2 state commit runs in the phase-2 `mix_b`) vs the `conv` (mode 2) + `mix_a` +
/// `mix_b` trio, BITWISE on the residual (`y`), the conv state, the L-006 history, all n * 9 * 60
/// partials AND the mix output `dst` (nq x n x D, ostride n * D; both arms run phase 2 so the moved
/// commit is compared). Both engine shapes x batch: post-attn (flags 1, plain input + residual, the
/// FFN mix: nq 1) and post-FFN (flags 3, routed-expert combine, the attention-input mix: nq 3) at
/// n = 1 (decode: inline commit, mix_b commit gate closed), n = 2 (commit reads old tap 2), n = 4
/// and n = 8 (hist cap) - one sequence of n rows, the engine's `runs1` gate shape.
/// filter: mix_a_conv.
fn mix_a_conv_check(g: &Gpu, arena: &mut Arena) -> Result<usize> {
    use crate::engine::{D, CONV_C};
    const TOTC: usize = CONV_C; // one (sequence, slot) state row: K/V [0, 2048), attn [2048, 4352), ffn [4352, 6656)
    const NS: usize = 5; // four blocks + the residual: the LAST state is the conv output at `cy`
    const KE: usize = 8; // top_k of the routed combine
    let slices = D.div_ceil(256); // 9
    let mut fails = 0usize;
    let mut seed = 0xda7a_0c07u64;
    for &(n, nq, flags, comb, coff) in &[
        (1usize, 1usize, 1u32, false, 2048usize), // post-attn, decode row
        (1, 3, 3, true, 2048 + D),                // post-FFN combine, verify width 0
        (2, 1, 1, false, 2048),                   // post-attn, run of 2: commit past-tap path
        (2, 3, 3, true, 2048 + D),                // post-FFN combine, run of 2
        (4, 1, 1, false, 2048),                   // post-attn, single run of 4
        (4, 3, 3, true, 2048 + D),                // post-FFN combine, single run of 4
        (8, 1, 1, false, 2048),                   // post-attn, run of 8 (hist cap)
        (8, 3, 3, true, 2048 + D),                // post-FFN combine, run of 8
    ] {
        let norm = 1.0f32 / 5f32.sqrt();
        let xs: Vec<f32> = (0..n * D).map(|_| lcg(&mut seed) * 2.0).collect();
        let y0: Vec<f32> = (0..n * D).map(|_| lcg(&mut seed)).collect(); // residual (flags bit 0)
        let ws: Vec<f32> = (0..D * 4).map(|_| lcg(&mut seed)).collect();
        let blocks: Vec<Vec<f32>> = (0..NS - 1).map(|_| (0..n * D).map(|_| lcg(&mut seed)).collect()).collect();
        let qs: Vec<f32> = (0..nq * D).map(|_| lcg(&mut seed)).collect();
        let dns: Vec<f32> = (0..n * KE * D).map(|_| lcg(&mut seed) * 2.0).collect();
        let rws: Vec<f32> = (0..n * KE).map(|_| lcg(&mut seed)).collect();
        let state0: Vec<f32> = (0..3 * TOTC).map(|_| lcg(&mut seed)).collect(); // one sequence per case
        let mut up = |v: &[f32]| -> Result<gpu::Slice> {
            let s = arena.alloc(g, v.len() * 4)?;
            s.write(0, v);
            Ok(s)
        };
        let x = up(&xs)?;
        let w = up(&ws)?;
        let blk: Vec<gpu::Slice> = blocks.iter().map(|b| up(b)).collect::<Result<Vec<_>>>()?;
        let q = up(&qs)?;
        let dn = up(&dns)?;
        let rw = up(&rws)?;
        let mut tickw = vec![0u32; 16 + 12 * n];
        tickw[0] = n as u32; // tick_n
        tickw[16 + 0] = 0; // row_seq(0)
        tickw[16 + 3] = 0; // row_r0
        tickw[16 + 4] = n as u32; // row_nseq: one run covers all rows (the runs1 / n == 1 shape)
        let tick = arena.alloc(g, tickw.len() * 4)?;
        tick.write(0, &tickw);
        // the conv's x / dn / rw mirror conv_mode: the unused slots carry the x address
        let (cx, cdn, crw, kk) = if comb { (dn.addr, dn.addr, rw.addr, KE as u32) } else { (x.addr, x.addr, x.addr, 0u32) };
        // one run = conv + mix_a + mix_b (fused = false) or mix_a_conv + mix_b-with-commit (true), fresh outputs
        let mut run = |fused: bool| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
            let ys = arena.alloc(g, n * D * 4)?;
            let stt = arena.alloc(g, 3 * TOTC * 4)?;
            let hi = arena.alloc(g, 11 * TOTC * 4)?;
            let pt = arena.alloc(g, n * slices * 60 * 4)?;
            let dt = arena.alloc(g, nq * n * D * 4)?;
            ys.write(0, &y0);
            stt.write(0, &state0); // the arena does not zero: seed both runs with the SAME state / residual
            hi.write(0, &vec![0f32; 11 * TOTC]);
            pt.write(0, &vec![0f32; n * slices * 60]);
            dt.write(0, &vec![0f32; nq * n * D]);
            // the mix state list: the blocks, then the conv output y (== cy, the fused state slot)
            let st: Vec<u64> = blk.iter().map(|s| s.addr).chain([ys.addr]).collect();
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            if fused {
                let push = Push::new()
                    .p(st[0]).p(st[1]).p(st[2]).p(st[3]).p(st[4]).p(st[0]) // pad to 6 as K::mixes does
                    .p(q.addr).p(pt.addr).p(tick.addr)
                    .u(NS as u32).u(nq as u32).u(D as u32)
                    .p(cx).p(ys.addr).p(w.addr).p(stt.addr).p(cdn).p(crw)
                    .u(D as u32).u(coff as u32).u((3 * TOTC) as u32).u(D as u32)
                    .f(norm).u(flags).u(kk)
                    .p(hi.addr);
                assert_eq!(push.0.len(), 176, "mix_a_conv push layout");
                // NS / NQ specialization constants, as K::mix_a_conv passes them
                let p = g.pipe("mix_a_conv", &[NS as u32, nq as u32])?;
                // row-parallel verify grid: (n, slices); n == 1 keeps the inline-commit path
                rec.dispatch(g, &p, &push, (n as u32, slices as u32, 1));
            } else {
                let pc = g.pipe("conv", &[])?;
                let push = Push::new()
                    .p(cx).p(ys.addr).p(w.addr).p(cx).p(stt.addr).p(tick.addr)
                    .u(D as u32).u(coff as u32).u((3 * TOTC) as u32).u(D as u32).u(32).u(0).u(2).f(norm)
                    .p(cdn).p(crw).u(flags).u(kk)
                    .p(hi.addr);
                rec.dispatch(g, &pc, &push, (slices as u32, n as u32, 1));
                let mut pa = Push::new();
                for a in st.iter().chain(st.iter().take(1)) {
                    pa = pa.p(*a); // pad to 6 as K::mixes does
                }
                let pa = pa.p(q.addr).p(pt.addr).p(tick.addr).u(NS as u32).u(nq as u32).u(D as u32);
                let pm = g.pipe("mix_a", &[])?;
                rec.dispatch(g, &pm, &pa, (n as u32, slices as u32, 1));
            }
            // phase 2 both arms: the fused arm commits the conv state (n >= 2), the reference arm
            // carries the zero commit block (conv mode 2 committed already); eps = 0 (norm weights unused)
            let pb = g.pipe("mix_b", &[])?;
            let pushb = Push::new()
                .p(st[0]).p(st[1]).p(st[2]).p(st[3]).p(st[4]).p(st[0]) // pad to 6 as K::mixes does
                .p(q.addr).p(dt.addr).p(tick.addr).p(pt.addr)
                .p(q.addr).p(q.addr).p(q.addr)
                .u(NS as u32).u(nq as u32).u(D as u32).u((n * D) as u32).f(0.0);
            let pushb = if fused {
                pushb.p(cx).p(cdn).p(crw).p(stt.addr).u(coff as u32).u((3 * TOTC) as u32).u(D as u32).u(flags).u(kk)
            } else {
                pushb.p(0).p(0).p(0).p(0).u(0).u(0).u(0).u(0).u(0)
            };
            assert_eq!(pushb.0.len(), 180, "mix_b push layout");
            rec.dispatch(g, &pb, &pushb, (n as u32, (D / 64) as u32, 1));
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe { g.device.destroy_fence(f, None) };
            Ok((ys.read(0, n * D), stt.read(0, 3 * TOTC), hi.read(0, 11 * TOTC), pt.read(0, n * slices * 60), dt.read(0, nq * n * D)))
        };
        let (ya, sa, ha, pa, da) = run(false)?;
        let (yb, sb, hb, pb, db) = run(true)?;
        let mut bad = 0usize;
        for (name, a, b) in [("y", &ya, &yb), ("state", &sa, &sb), ("hist", &ha, &hb), ("part", &pa, &pb), ("dst", &da, &db)] {
            let d = a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            bad += d;
            eprintln!("mix_a_conv n {n} flags {flags} {name}: {d} bit diffs");
        }
        let ok = bad == 0;
        fails += !ok as usize;
        eprintln!("mix_a_conv n {n} flags {flags} coff {coff} nq {nq} ({}): {}", if comb { "routed combine" } else { "conv input" }, if ok { "ok" } else { "FAIL" });
    }
    Ok(fails)
}
```

Notes: the selftest `Rec` records with no groups ⇒ every dispatch gets its own barrier (gpu.rs:838),
so the selftest arms are barrier-serialized; the engine's group batching is exercised by the
end-to-end gates (§6), and the group barrier is exactly the ordering the design depends on.
Row table: only row 0's metadata is read by the new arms (rows ≥ 1 are zero, and the reference
`conv` mode 2 / `mix_a` behavior on that table is unchanged from the current test).

## 5. Race / bit-identity ledger (design core)

| hazard | resolution | evidence |
|---|---|---|
| conv_row old-tap reads (rows 0..2) vs state commit | commit moved out of the dispatch to `mix_b`, behind the L842→L847 `vkCmdPipelineBarrier` | `Rec::group_end`→`barrier`→`sync` (gpu.rs:788-836); tap-read table (Q1) |
| hist capture (reads taps 0..2) vs commit | same barrier (capture stays in phase 1) | capture unchanged, WG (0, sl) |
| part/y/state/hist writes | unique writer per address: y, part by (row, slice); hist by WG (0, sl); commit state partition `sl ∈ {0,4,…,32} × t ∈ [0,64) × u ∈ [0,4)` = each channel of [0, 2304) exactly once | exhaustive Python partition check: `sorted(chans) == list(range(2304))`, no duplicates |
| commit WAW across the two mixes of one call | at most ONE item per `mixes()` call carries `conv:`; distinct visits ⇒ distinct state blocks | engine.rs:2557-2563 (`msg_mix` `conv: None`), engine.rs:2127-2129 |
| n = 2 commit old-tap read vs its own write | same thread, `h[3]` loaded before stores (existing `commit()` shape) | shader code |
| bit-identity of conv outputs / partials / hist / dst | helper bodies untouched; `mix_row` reduction tree untouched; `part` index uses `gl_NumWorkGroups.y = 9` (grid.y unchanged); commit math identical to mode 2 | selftest §4 |
| commit gate for n == 1 (double write) | `nseq >= 2` branch in mix_b; n == 1 commits inline only | shader §1/§2 |
| `mix_b` commit after `i >= D` return | commit branch precedes the guard; the 9 commit WGs never hit it (max i = 2300 < 2304) | arithmetic; branch has no barrier → divergence safe |
| debug knob `AUX_NO_GROUPS` removes phase barriers | pre-existing global correctness assumption of the whole graph (conv y → mix_b st reads already depend on it) | gpu.rs:784-787 |

WG/barrier accounting: fused phase-1 WGs `9 → 9·n` (18/36/72 for n = 2/4/8; ≤ 72 WGs ≤ the 6900
XT's 72 CUs ⇒ single residency wave); loop-end barriers removed `91·(n−1)` = 273 / 637 at n = 4 / 8
(matches plan §5 rank 1); mix_b adds 9 WGs of trivial work per fused item, 0 barriers
(`OpControlBarrier`: 2 before / 2 after in `mb.spv`); `mix_a_conv` SPIR-V `OpControlBarrier` 3 → 2.

## 6. CPU validation already run (zero GPU)

```
cd /tmp/mixrowpar   # copies of the two v2 shaders + common.glsl
glslc -O --target-env=vulkan1.3 -I. mix_a_conv.comp -o ma.spv   # OK (build.rs uses the same flags)
glslc -O --target-env=vulkan1.3 -I. mix_b.comp    -o mb.spv     # OK
spirv-val --target-env vulkan1.3 ma.spv mb.spv                  # OK
spirv-opt -O ma.spv -o /dev/null; spirv-opt -O mb.spv           # OK
# originals (HEAD shaders) compile+validate the same way: OK
spirv-dis mb.spv | grep OpMemberDecorate  # offsets 0..176 as in §2; Rust Push chain matches (180 B)
```
Plus the exhaustive partition/tap arithmetic in §5. Not run (needs GPU, deferred): ACO shaderstats
(`RADV_DEBUG=shaderstats` on a device — glslc does not run ACO, plan §0.4), spills expected 0
(mix_b adds ~10 live scalars).

## 7. Apply procedure and required gates (plan §7 applies unchanged)

1. Replace the two shaders (§1/§2); apply engine.rs §3.1-§3.3; replace `mix_a_conv_check` §4.
2. `cargo build` (glslc runs in build.rs) + `cargo test` CPU parts; **selftest filter `mix_a_conv`**
   on gfx1030: expect 0 bit diffs on all 8 cases (y/state/hist/part/dst) — this is the bit-identity
   gate for the moved commit, including the n=2 old-tap path.
3. `spec-check --widths 0..7` short + deep contexts: zero committed-token mismatches (raw tensors
   first, then the token stream).
4. Measure: `AUX_NO_REPLAY=1 AUX_PROF=1` arm sweep; end-to-end same-text W3/W7 A/B, medians ≥ 16
   steps, clocks recorded. Keep only a ≥ 0.30 ms whole-verify win (plan gate 5). Expectation from
   plan §5: ~1.5 ms @ n=4, ~2.6 ms @ n=8 (34.4 → ~32.9, 36.4 → ~33.8 planning points); honest floor
   for a win: the removed barriers alone are 273/637 full-GPU syncs.
5. Record in `bespoke-infer/kernel-kb/` (index + record, per README schema: row-par mix_a_conv +
   mix_b commit, barriers removed, measured W3/W7 deltas, VGPR/spills from ACO shaderstats) and a
   LOG.md entry (L-number next free). Regenerate the tune/bundle ledger per ground rule 4 — the
   change is unconditional in-shader (no new env toggle; git HEAD is the A/B arm).

**Residual risks (stated):** (a) ACO may register-pressure `mix_b` slightly (tiny block; watch
spills). (b) At n=2/4 the 18/36-WG dispatch is still latency-dominated — the win is barrier +
serial-pipeline removal, so n=4 is the weaker point estimate. (c) Any future caller that dispatches
`mix_b` OUTSIDE the phase-2 group of a fused `mix_a_conv` (none exists today; the only dispatch is
`K::mixes`) would reintroduce the commit race — the `assert_eq!(180)` and this §5 ledger are the
tripwires. (d) The design leaves the 6 flushed plain convs and all multi-seq/prefill shapes on the
unchanged path — zero exposure there.
