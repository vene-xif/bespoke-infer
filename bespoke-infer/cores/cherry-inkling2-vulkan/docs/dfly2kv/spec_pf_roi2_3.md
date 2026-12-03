# Spec — Prefill ROI #2 (attn chunk budget) and ROI #3 (attn_merge 3-head + single-chunk path)

Status: implementation-ready. Author: read-only spec pass, 2026-12-01.
Baseline: `bespoke-infer/cores/cherry-inkling2-vulkan` (commit `680e8c0`), gfx1030, n=2048 chunk,
unsloth UD-IQ3_XXS, KV = KVarN (`sp[0] >= 12`), rot&4 set.
Source of the proposals: `~/…/scratch/prefill_audit_attn.md` §6 R2 / R3.

**No repo file was modified and no GPU binary was run for this spec.** Every line number is from the
tree as it stands; every number is either read from source, derived from the constants, or marked
**[estimate]**.

---

## 0. Files, symbols, and the contract this spec protects

| file | region | what changes |
|---|---|---|
| `engine/src/engine.rs` | 384-388 `attn_chunk` | ROI #2 core: budget term |
| `engine/src/engine.rs` | 700-713 `PART_BYTES` | comment only (no value change) |
| `engine/src/engine.rs` | 3352-3370 (`write_tick` chunk words) | both pairs via one helper; SWA pair switches `n` → `nb` (**required**, §2.4) |
| `engine/src/engine.rs` | 4024-4033 (`gz`) | via the same helper |
| `engine/src/engine.rs` | 4146-4176 (`attn_merge` pipe/push/dispatch) | spec constants, grid `(n,8,1)` or `(n,24,1)`, `c1` |
| `engine/src/engine.rs` | 4905/4930/4959 (`segment_cb`) | pass `chunk_keyed` down |
| `engine/src/engine.rs` | 4965+ `record_into`, 3428+ `visit` | one extra `bool` parameter |
| `engine/shaders/attn_merge.comp` | whole file | 2 spec constants, `hj` loop, `C1` branch, `blk` fix |
| `engine/src/selftest.rs` | 6404-6565 `attn_merge_check` | new spec/grid/case matrix |
| `engine/shaders/attn_pf.comp` | — | **no change** (R2 is host-side) |
| `engine/shaders/attn_merge_ref.comp` | — | **no change** (frozen reference) |

Hard invariants (all three must hold after both ROIs):

1. **Decode is bit-for-bit unchanged.** `attn3` / `attn_qsa` grids, `attn3`'s own
   `attn_chunk(k.n, MAXPAGES*256, …)` KMAX sizing (`engine.rs:4089-4094`), and every `nch` for
   `n <= 8` keep their exact values. Proofs in §2.3 and §3.5.
2. **ROI #17a/#17b stay intact**: the ascending-`c` arithmetic order and the fused Q8_1 epilogue
   (`H[128]`, 16 lanes, XOR-1/2 tree, `blk = h*4 + blk_loc`, 40 B/block) are preserved byte-for-byte.
3. **`attn_merge`'s push is unchanged at 60 B**; only the grid and two new specialization constants
   move. `attn_pf`'s push is untouched.

---

## 1. Facts the design rests on (all verified in source)

| # | fact | evidence |
|---|---|---|
| F1 | `attn_chunk` = `nch_max = PART_BYTES/(n*8*392*4)`, `ck = max(maxkeys.div_ceil(nch_max), min).next_multiple_of(256)`, `nch = maxkeys.div_ceil(ck)` | `engine.rs:384-388` |
| F2 | `PART_BYTES = 256 MiB`; its comment states the design budget is **≤ 7.3 M row-key units per dispatch** (L-022: 512 × 13568 proven clean) and that `nch_max = 10` is a cap, not a target | `engine.rs:700-713` |
| F3 | `attn_chunk` is called with the **rounded** batch size `nb = next_power_of_two(n).min(NMAX)` (or `n` for `spec==2`) for full attention, and with **actual `n`** for SWA | `engine.rs:3352-3359` |
| F4 | `maxkeys_full = max_r(pos_r+1)`, `maxkeys_swa = max_r min(pos_r+1, window)`; both are returned by `write_tick` and become `K.maxkeys` | `engine.rs:3313-3326`, `3423`, `5448` |
| F5 | `maxkeys_swa == min(maxkeys_full, window)` exactly (max of a monotone min == min of the max). `window` is a model constant, so SWA chunking is a pure function of (`nb`, `maxkeys_full`) — **after** the `n→nb` fix of §2.4 | F3 + monotonicity |
| F6 | tick words: `w[4]=ckf`, `w[5]=nchf_stride`, `w[6]=cks`, `w[7]=nchs`, `w[8]=nchf` (indirect arg), `w[12]=nchs`; shaders read `ck = v[4+2*which]`, `nch = v[5+2*which]` | `engine.rs:3363-3371`, `attn_merge.comp:27`, `attn_pf.comp:83` |
| F7 | `nchf_stride = nchf + 1` only when `n <= SPARSE_ROWS (=8)` **and** sparse bg compensation is armed and not exact-mass. Prefill `n >= 16`, so the stride never widens a prefill chunk count | `engine.rs:1295`, `3363-3365` |
| F8 | `attn_pf`'s split gate is `p.window == 0 && (kvn_fmt(KQ) \|\| khi > 24576)` — independent of `ck`/`nch`; when unsplit it writes chunk 0 **and the empty partials 1..chunks-1** with `chunks = min(ceil(nk/ck), nch)` | `attn_pf.comp:102`, `120-121`, `279-292` |
| F9 | engine's `gz` gate is the same predicate: `which == 0 && (sp[0] >= 12 \|\| maxkeys.0 > 24576)`; `gz = nch_full`, else 1 | `engine.rs:4024-4033` |
| F10 | replay key = `(m, nb, ob, multi, cands, spec, shallow, sparse, qsa, qsa_chain, dump) × (pfz, qsa_union, qsa_union8, dev, arms, runs1, rewind_armed)` with `pfz = if cb_pfz_stable() && !pf { 0 } else { (pf_chunks << 1) \| (pf_split as usize) }`, `pf_chunks = attn_chunk(nb, maxkeys.0, ckf_min()).1` | `engine.rs:4939-4950` |
| F11 | `pf` at the key site is computed from the **actual** `n`; `record_into` is called with `nb` on the cached path and `n` on the uncached path | `engine.rs:4930`, `4939`, `4959` |
| F12 | `attn_merge` push = 4×u64 + 4×u32 + u64 + u32 = **60 B**; grid `(k.n, 24, 1)`; `merge_xq_o_on()` defaults **ON** (`CHERRY_MERGE_XQ_O=0` opts out) and `o_blocks = 96` | `engine.rs:4152-4176`, `552-557` |
| F13 | partial slot = 392 f32: `m` at `[j]`, `l` at `[3+j]`, `acc` at `[8 + 128*j + d]` | `attn_merge.comp:38-44`, `91` |
| F14 | `attn_pf` grid is `(ceil(n/21), 8, gz)` and `attn_pf` is the only prefill attention; the `qattn` arm is unreachable while `pf` | `engine.rs:3992-4034` |
| F15 | the early return `if (r >= tick_n(p.tick)) return;` is before any `barrier()` and WG-uniform | `attn_merge.comp:26` |

### 1.1 What the replay key does and does not cover (this is the crux of R3's soundness)

`attn_merge` reads `ck`/`nch` from the **tick** at execution time (`F6`), so one recorded CB is
replayed at many depths. That is deliberate (`F10`: `pfz = 0` for decode means **no chunk term in the
key**). Consequence:

> Any value baked into a recorded `attn_merge` pipeline that depends on `ck`/`nch` must be a
> **function of key fields**, or the CB must be keyed by `pf_chunks`.

ROI #3 adds exactly such a value (the `C1` specialization constant). Therefore:

* `C1` is only set when `pfz != 0` (**chunking is in the key**) — see §3.4. In every other case
  `C1 = 0` and the kernel takes the general path, which reads `ck`/`nch` from the tick exactly as
  today. This keeps decode correct *and* unchanged.
* For `pfz != 0`, `nch` must be a pure function of (`nb`, `maxkeys.0`, `spec`). It is — for full
  attention already, and for SWA after the `n → nb` fix required in §2.4.

---

## 2. ROI #2 — derive the prefill chunk count from the row-key budget

### 2.1 Change 1: `attn_chunk` (engine.rs:384-388)

```rust
/// PF-ROI2: per-dispatch row-key budget (rows x keys) proven clean by L-022 (512 rows x 13568 keys).
/// `CHERRY_PF_CHUNK_BUDGET=0` restores the PART_BYTES-only chunking for a clean paired A/B.
const PF_ROWKEY_BUDGET: usize = 7_300_000;

fn pf_chunk_budget() -> usize {
    static B: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_PF_CHUNK_BUDGET") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => 0,
                Ok(1) => PF_ROWKEY_BUDGET,
                _ => panic!("CHERRY_PF_CHUNK_BUDGET must be 0 or 1 (got {v})"),
            },
            Err(_) => PF_ROWKEY_BUDGET,      // default 1 once the GPU gate passes
        }
    });
    *B
}

/// (keys per chunk, chunks) for `n` rows over up to `maxkeys` keys: the partials of all rows fit
/// PART_BYTES, and (PF-ROI2) one dispatch stays inside the L-022 row-key budget.
fn attn_chunk(n: usize, maxkeys: usize, min: usize) -> (usize, usize) {
    let nch_max = (PART_BYTES / (n * 8 * 392 * 4)).max(1);
    let mut ck = maxkeys.div_ceil(nch_max).max(min).next_multiple_of(256);
    let budget = pf_chunk_budget();
    if n >= 128 && budget != 0 {
        // only ever widens ck: the PART_BYTES floor and the `min` floor stay in force
        let want = (budget / n).max(256).next_multiple_of(256);
        ck = ck.max(want.min(maxkeys.next_multiple_of(256)));
    }
    (ck, maxkeys.div_ceil(ck))
}
```

Why `want.min(maxkeys.next_multiple_of(256))` and not `.min(maxkeys)`: it keeps `ck` a multiple of
256 (an invariant of the current code) and `>= maxkeys`, which is what makes `nch == 1` mean
"one chunk covers every row" (§2.2, I2).

### 2.2 Invariants (each checkable as a unit test)

Let `nch = maxkeys.div_ceil(ck)`.

* **I1 (`PART_BYTES`)**: `n * 8 * nch * 1568 <= PART_BYTES`. Holds because `ck >= ck_old >=
  maxkeys.div_ceil(nch_max)` ⇒ `nch <= nch_max`, and `nch_max` is defined as `PART_BYTES/(n*8*1568)`.
* **I2 (coverage)**: `ck * nch >= maxkeys`, so `attn_pf`'s window
  `[klo + z*ck, klo + (z+1)*ck)` for `z in 0..gz` covers `[klo, khi)` with `gz = nch` (F8/F9).
  Consequently **`nch == 1` ⇒ `ck >= maxkeys` ⇒ every row's `nk <= ck`** — the property `C1` needs.
* **I3 (budget)**: `n * ck <= max(n * ck_old, PF_ROWKEY_BUDGET + 256*n)` — the budget term only
  widens `ck` up to `budget/n` rounded up to 256 (+7 % slack at n=2048). Where `ck_old` already
  exceeds the budget (deep + wide: `nch_max = 10` forces `ck >= maxkeys/10`, so `n*ck > 7.3 M` for
  `maxkeys > 35.6 k` at n=2048) the value is unchanged from today — that is the pre-existing deep
  case the `PART_BYTES` comment documents (serve drops to 512-row chunks past 32k). ROI #2 never
  increases `nch`, so it never increases the *number* of dispatches either.
* **I4 (monotone)**: the new `ck >= ck_old` always. The budget term can only widen a chunk.

### 2.3 Decode bit-identity proof (`n <= 8`)

`n <= 8 ⇒ nb <= 8` (since `nb = next_power_of_two(n).min(NMAX)`), and `maxkeys_full` for a decode
visit is `<= NMAX`. The `n >= 128` guard is false ⇒ `ck`/`nch` are the pre-change values, and `nchs`
is unchanged too (see §2.4 for why the `nb` switch is a no-op there). `attn3`'s KMAX call
(`engine.rs:4089`) passes `k.n <= 15`, guard false ⇒ untouched. `spec == 2` verify batches are
`n <= 7` ⇒ untouched.

Effective floor in prefill terms: because `nb` is rounded up, `nb >= 128` turns on at real `n = 65`
(`next_power_of_two(65) = 128`) and stays on for every larger batch (up to `NMAX = 2048`). All of
that is prefill (`pf ⇔ n >= gemm_min() = 16 || multi`), covered by the L-022 acceptance band, not by
bit-equality.

### 2.4 Change 2 (required): SWA chunking must use `nb`, not `n`

`write_tick` currently computes `(cks, nchs) = chunking(n, maxkeys_swa, 256)` (`engine.rs:3359`).
`n` is the **actual** row count, which is *not* in the replay key; `nb` is. After ROI #2 the SWA
chunk count becomes a function of `nb` (4 → 1 at full depth), so with `n` the same key could publish two different
`nchs` (e.g. n=65 → old branch, n=128 → new branch, both `nb=128`) while `record_into` bakes `C1`
from `k.n = nb`. That is an ABI mismatch inside one CB. Fix: use `nb` for both pairs via one helper.

```rust
/// PF-ROI3: the (ck, nch) pair the tick publishes for `which`, derived ONLY from replay-key fields
/// (`nb`, `maxkeys`, `spec`), so a spec constant baked into attn_merge can never disagree with the
/// tick of a later step replaying the same CB.
fn attn_tick_chunk(n: usize, spec: u8, maxkeys: (u32, u32), which: u32) -> (usize, usize) {
    let nb = if spec == 2 { n.min(NMAX) } else { n.next_power_of_two().min(NMAX) };
    if which == 0 { attn_chunk(nb, maxkeys.0 as usize, ckf_min()) }
    else { attn_chunk(nb, maxkeys.1 as usize, 256) }
}
```

Call sites: `write_tick` (`ckf/nchf/nchs`), the `gz` expression, and the `attn_merge` dispatch
(§3.4). `write_tick` line 3359 becomes `attn_tick_chunk(n, spec, (maxkeys_full as u32,
maxkeys_swa as u32), 1)`; line 3358 likewise with `which = 0` (identical to today).

**Decode invariance of the `n → nb` switch**: decode runs `attn_merge` over SWA visits with
`maxkeys_swa <= window = 1024`. For every `nb <= 8`, `nch_max = PART_BYTES/(nb*8*1568) >= 1070`, so
`maxkeys.div_ceil(nch_max) = 1 <= 256 = min` ⇒ `ck = 256`, `nchs = ceil(maxkeys_swa/256)`, identical
for every `nb in 1..8` (the `nch_max` branch is inert). With ROI #2 on, `nb < 128` still takes the
old branch. ⇒ **SWA decode chunking is bit-identical.**

### 2.5 What ROI #2 changes in `attn_pf` and `attn_merge` — nothing in the shaders

* `attn_pf`: `chunks = ksplit || ck == 0u ? 0u : min((nk+ck-1)/ck, nch)` (F8). With `nch = 1` this is
  `1` (unsplit) or `0` (split) ⇒ the zero-fill loop `for (c = 1; c < chunks; ++c)` never runs. The
  empty-partial stores (3 of every 4 slots at n=2048) disappear. No edit.
* `attn_merge`: reads `nch = 1` from the tick and walks one chunk. No edit.
* Coverage: for KVarN full attention `gz = nch = 1` and `ck >= maxkeys` (I2) ⇒ `z=0` scans the whole
  range. For SWA `gz` stays 1 by the existing gate, `nch = 1`, `ck >= maxkeys_swa`.

### 2.6 Resulting `nch` (n = 2048, `PF_ROWKEY_BUDGET` on)

| depth (keys) | ck | nch today | nch after | PART bytes after |
|---|---|---|---|---|
| 2 048 | 2 048 | 4 | **1** | 25.7 MB |
| 4 096 | 3 584 | 8 | **2** | 51.4 MB |
| 8 192 | 3 584 | 8 | **3** | 77.1 MB |
| 16 384 | 3 584 | 10 | **5** | 128.4 MB |
| 32 768 | 3 584 | 10 | **10** | 256.9 MB = 245 MiB (≤ `PART_BYTES` 256 MiB, I1) |

SWA (`maxkeys_swa = 1024`) at every prefill `n`: `ck = 1024`, `nch = 1` (was 4).

Exact traffic at n=2048, depth 0, per forward: partials 4.94 GB → **1.23 GB**; `attn_merge` moves
4.83 + 1.2 + 1.2 = 7.2 GB → **3.6 GB**. Numbers in §5.

### 2.7 Risks

* **Accumulation order changes** (one partial instead of four). This is the documented L-022
  "acceptance band, not bit-equality" case for any `(ck, nch)` change. Do **not** demand bit-identity
  on the 32k forward; record the KL delta.
* **TDR**: per-dispatch work is `n*ck` (I3). At keys=2048 it is 2048 × 2048 = 4.2 M units; at
  keys=4096 it is 2048 × 3584 = 7.34 M. Both are at or below the 7.3 M L-022 figure (the 4096 case
  is 0.5 % over, inside the `next_multiple_of(256)` slack and far below the 10 s ring). The 131k probe only needs a re-run if the constant
  itself changes.
* **Not** the `deadends` 2026-11-28 entry: that one made the split unconditional for formats/SWA;
  this one removes splits that were never needed and keeps the depth gate.
* `AUX_CKF` (`ckf_min()`) is read per call and is *not* in the replay key — pre-existing; if an A/B
  flips it mid-process the tick and the CB already disagree today. Documented, not fixed here.

---

## 3. ROI #3 — `attn_merge`: one WG per (row, kv-head), plus a `chunks == 1` fast path

### 3.1 New shader ABI: two specialization constants

`gpu.rs::pipe` maps `constant_id = index` of the spec slice (`gpu.rs:423-443`). `attn_merge.comp`
currently uses none, and `#include "common.glsl"` declares none ⇒ ids 0 and 1 are free.

```glsl
layout(constant_id = 0) const uint G3H = 0u;  // 1 = one WG per (row, kv head) covering 3 query heads -> grid (n,8,1)
layout(constant_id = 1) const uint C1  = 0u;  // 1 = every row of this visit has exactly one chunk (no cm/ce/barriers)
#define HJN (G3H != 0u ? 3u : 1u)
```

Host: `g.pipe("attn_merge", &[g3h, c1])` / `g.pipe_w32("attn_merge", &[g3h, c1])` (replace the
`&[]` at `engine.rs:4148`/`4150`). The pipe cache key already includes the spec vec, so the variants
are distinct pipelines. Push constant block is **unchanged** (60 B).

Note: keep the arrays declared unconditionally and gate their *uses* with `if (C1 != 0u)`. RADV
applies specialization constants before ACO, so the dead branch and the arrays vanish — but this is
a claim, hence the LDS line of the shaderstats gate (§5.1). Do **not** try `#if C1 == 0` (spec
constants are not preprocessor symbols; unknown identifiers evaluate to 0 in `#if` and the test would
always be true).

### 3.2 Exact `main()` shape

Only lines 24-33 (mapping), 36-104 (the chunk body, wrapped in the `hj` loop) and 131 (`blk`) move;
105-130 and 132-158 are untouched apart from re-indentation.

```glsl
void main() {
    uint r = gl_WorkGroupID.x, wg = gl_WorkGroupID.y;
    if (r >= tick_n(p.tick)) return;                       // unchanged, WG-uniform (F15)
    uint ck = U32(p.tick).v[4u + 2u * p.which], nch = U32(p.tick).v[5u + 2u * p.which];
    uint pos = row_pos(p.tick, r);
    uint lo = (p.window != 0u && pos + 1u > p.window) ? pos + 1u - p.window : 0u;
    uint nk = pos + 1u - lo;
    uint chunks = ck == 0u ? 0u : min((nk + ck - 1u) / ck + p.bg, nch);
    uint g  = G3H != 0u ? wg : wg / 3u;                    // kv head
    uint j0 = G3H != 0u ? 0u : wg % 3u;                    // first query head of this WG
    uint d  = gl_LocalInvocationID.x;
    uint64_t b = (uint64_t(r) * 8u + g) * nch;
    for (uint jj = 0u; jj < HJN; ++jj) {
        uint j = j0 + jj, h = g * 3u + j;                  // h == wg when G3H == 0  (identity)
        float o;
        if (C1 != 0u) { …§3.3… } else { …lines 36-104 verbatim, with `j`… }
        // lines 105-119 verbatim, using `h` for oi
        … xq_o staging, `blk = h * 4u + blk_loc` …
        if (jj + 1u < HJN) barrier();                      // H[] WAR between heads; dead when HJN == 1
    }
}
```

* `h = g*3u + j` is exactly `wg` when `G3H == 0` (`g = wg/3`, `j = wg%3`), so the `G3H=0`
  variant's `dst`/`gate`/`xq_o` indices are bit-identical to today's.
* `G3H`/`HJN` are spec constants ⇒ the loop is a single iteration in the `G3H=0` variant and the
  trailing `barrier()` is dead.
* **Every head's arithmetic is unchanged** (same loads, same order, `wg_max`/`wg_sum` called per head,
  same argument order) ⇒ for `chunks >= 2` the output is **bit-identical** to the current shader for
  both `G3H` values. That is gate-able exactly (§5.2).

### 3.3 The `chunks == 1` path (exact math)

```glsl
// C1: host proved nch == 1, bg == 0, ck != 0 and that this CB's chunk count is part of the replay
// key (§3.4). nch == 1 ⇒ ck >= maxkeys ⇒ every row has exactly one chunk.
float m = ldg(p.part, uint64_t(b * 392u + j));                              // cm[0]
float M = max(0.0, m);                                                      // == wg_max(max(0, cm[0]))
float e = exp(m - M);                                                       // == ce[0]
float L = exp(-M) + ldg(p.part, uint64_t(b * 392u + 3u + j)) * e;           // == exp(-M) + wg_sum(l*ce[0])
float A = ldg(p.part, b * 392u + 8u + uint64_t(j) * 128u + d) * e + 0.0;    // == 0.0 + acc*ce[0]
o = A / L;
```

Bit-identity argument, term by term (the general path at `chunks == 1`, `bg == 0`):

* `M`: general `wg_max(mloc)` with `mloc = max(0.0, cm[0])` in lane 0 and `0.0` elsewhere; the
  subgroup/`wg_red` tree returns that same value (`max(-3e38, ...)` is inert). `max(0.0, m)` is the
  same instruction with the same operand order; signed zero resolves identically (`0.0 < -0.0` is
  false in GLSL `max`, so `+0.0` both ways).
* `e`: `ce[0]` is `exp(cm[0] - M)` written by lane 0 and read back by all 128 lanes; recomputing the
  same expression on the same inputs is bit-identical.
* `L`: the general `wg_sum` sums 31/127 zeros with the single term `l*e`. Adding `+0.0` is exact for
  every finite value, and `exp(-M) + x` is the same final add. `L` is also unchanged in the
  `M = +inf` corner (`exp(-M) = +0.0`, and `+0.0 + (-0.0) = +0.0`).
* `A`: the general tail loop is literally `A = 0.0 + acc*ce[0]`. Keep the `+ 0.0` **written** (do not
  let a reviewer "simplify" it): it reproduces the `+0.0` normalisation for the `acc*e = -0.0` case.
* `chunks == 0` never reaches this branch: `C1` implies `ck != 0` (§3.4), and `nk >= 1` for every row,
  so `chunks == 1`.

Deleted by the specialization: `cm[1024]`, `ce[1024]`, both explicit `barrier()`s, and the 2+2
internal `barrier()`s of `wg_max`/`wg_sum` (`common.glsl:61-80`). The `chunks > 1024` scalar fallback
is dead in this variant and must be kept in the general one.

### 3.4 Host side: grid, `c1`, `g3h`

At `engine.rs:4146-4176`:

```rust
let (ckm, nchm) = attn_tick_chunk(k.n, k.spec, k.maxkeys, which);
let bgv: u32 = spv.filter(|s| s.bg && !s.mass).map_or(0, |_| 1);
// C1 is a baked spec constant: only when this CB's key contains the chunk count (F10/F11), so a
// later step's tick cannot disagree. `chunk_keyed == !(cb_pfz_stable() && !pf)` with pf computed at
// the KEY site (segment_cb), threaded into record_into/visit.
let c1: u32 = (merge_c1_on() && chunk_keyed && ckm != 0 && nchm == 1 && bgv == 0) as u32;
let g3h: u32 = (merge_3h(k) && !k.emu) as u32;
let p = if g.supports_w32() && std::env::var("CHERRY_ATTN_MERGE_W64").is_err() {
    g.pipe_w32("attn_merge", &[g3h, c1])?
} else { g.pipe("attn_merge", &[g3h, c1])? };
…
rec.dispatch(g, &p, &push, (k.n as u32, if g3h != 0 { 8 } else { 24 }, 1));
```

Toggles:

```rust
/// PF-ROI3: one WG per (row, kv head) over the 3 query heads. Default: prefill visits only
/// (`k.pf()`); decode (n <= 8) keeps (n, 24, 1) because 8 WGs/row underfill 80 CUs.
/// `CHERRY_ATTN_MERGE_3H=1` forces it on every visit, `=0` disables it (clean A/B).
fn merge_3h(k: &K) -> bool {
    match std::env::var("CHERRY_ATTN_MERGE_3H").as_deref() {
        Ok("1") => true, Ok("0") => false,
        _ => k.pf(),                    // decode (n <= 8) keeps (n, 24, 1)
    }
}

/// PF-ROI3: single-chunk fast path (drops cm/ce + 4-6 barriers). `CHERRY_ATTN_MERGE_C1=0` forces
/// the general path — the bisection switch if a C1 regression is ever suspected.
fn merge_c1_on() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("CHERRY_ATTN_MERGE_C1").map_or(true, |v| v != "0"));
    *ON
}
```

`chunk_keyed` plumbing: `segment_cb` already computes `pf` (line 4939) and `pfz` (4946). Pass
`let chunk_keyed = !cb_pfz_stable() || pf;` as one new `bool` argument through `record_into` and
`visit` (2 signatures, 2 call sites at 4930/4959). Do **not** re-derive `pf` inside `visit` from
`k.n`: on the cached path `k.n == nb`, so `pf` there is true for n=10..15 where the key's `pf` was
false (§2.3, F11) — that is exactly the unsafe direction.

Why `nchm == 1` is enough for `C1`: I2 gives `ckm >= maxkeys >= nk` for every row ⇒ the shader's
`chunks = min(ceil(nk/ckm) + 0, nchm) = 1`. `bgv == 0` is required because `bg` adds a virtual slot
(`F7`) and would make `chunks == 2`.

Budget-off arm (`CHERRY_PF_CHUNK_BUDGET=0`, the A/B control): `nchm == 1` then requires
`maxkeys.0 <= 256` (SWA `ck = 256`) or `maxkeys.0 <= 512` (full), and `shallow = maxkeys.0 <= 256`
plus `pfz` already pin that case in the key — so `C1` remains a function of key fields in both arms.

### 3.5 Decode safety invariants (explicit)

| invariant | why it holds |
|---|---|
| decode's `attn_merge` grid is `(n,24,1)` | `g3h = 0` whenever `!k.pf()`; `k.pf() = n >= gemm_min() = 16 \|\| multi`, and decode/verify batches are `n <= 8` with `multi = false` |
| decode's `chunks` comes from the tick at runtime | `C1 = 0` for every non-pf visit because `chunk_keyed` is false (`pfz = 0` under the default `CHERRY_CB_PFZ_STABLE=1`). The general path then reads runtime `ck`/`nch` exactly as today — which it must, because decode's `nchs` legitimately sweeps 1..4 with depth |
| decode's `nchs`/`ckf` are unchanged | §2.3 + §2.4 proofs (`nch_max` inert for `nb <= 8`, SWA `ck = 256` always) |
| decode's WGs/visit are unchanged | `(n,24,1)` exactly as today |
| `attn3` KMAX sizing unchanged | `attn_chunk(k.n <= 15, …)` guard false |
| `attn_qsa_merge` unchanged | different shader, different push (56 B), its own `nch` space; not touched |

Consequence: with defaults, **decode never executes a line of the new code** (`G3H=0`, `C1=0`), so the
decode gate is a no-regression proof rather than a performance bet. `CHERRY_ATTN_MERGE_3H=1` exists to
re-open that question deliberately, not as a production lever.

### 3.6 Barrier / LDS / VGPR analysis

| item | current (wave32) | `G3H=0,C1=0` | `G3H=1,C1=1` |
|---|---|---|---|
| LDS | `H[128]`=512 + `cm`=4096 + `ce`=4096 (+`wg_red[128]`=512) = **8.7-9.2 KiB** | same (arrays still used) | **512-1024 B** |
| barriers / WG | 2 explicit + 2 (`wg_max`) + 2 (`wg_sum`) ∈ {4 at `NumSubgroups==1`, 6} | same | **0** from the reduction; 14 from the 7-step Hadamard (`rot&4`) |
| WG count / visit (n=2048) | 49 152 | 16 384 | 16 384 (`G3H=1`) |
| VGPRs | 64 (wave32, ROI #17a record) | ~unchanged | ~unchanged +3 (`jj`,`h`,`o` bookkeeping) |
| limiter | LDS 7 WGs/CU (audit) | LDS | wave slots / VGPR, **not LDS** |

The `hj` loop keeps **one** (M,L,A) triple live, so the interleaved 3-triple variant (+6 VGPRs, plus
the statically-indexed-array trap that `sc[KB]` taught) is explicitly **out of scope**. The 3× win
comes from the WG count and `C1`, not from intra-WG MLP.

Radical-NaN note: the fixture's NaN partial is at chunk 5 (`selftest.rs:6419`); `C1` reads only chunk
0, so payload propagation is not exercised. Do not weaken that by moving the NaN to chunk 0 without
re-deriving the `wg_max` tree argument.

---

## 4. Interaction matrix

| pair | interaction |
|---|---|
| #2 × #3 grid | none: #2 changes `nch`, #3's grid is `(n, 8\|24, 1)` |
| #2 × `C1` | #2 is what makes `nch == 1` reachable at n=2048; without it `C1` only fires at `maxkeys <= 512` (decode) or shallow prefill. **Land #2 first**, then #3 — or land both and A/B with `CHERRY_PF_CHUNK_BUDGET` |
| #2 × `attn_pf` | removes the empty-partial stores (unchanged shader); `pbase` stride follows `nch` from the tick |
| #2 × replay key | `pfz` contains `pf_chunks`, which changes with the budget ⇒ a toggled binary cannot replay a CB recorded with the other setting. Where both settings give `nch = 1` the CBs are identical, so sharing is correct |
| #3 `C1` × replay key | gated on `pfz != 0` (§3.4) — the only sound way to bake a chunk-count constant |
| #3 × ROI #17b | `H[128]` is staged per head, quantized by 16 lanes, `blk = h*4 + blk_loc`, region `Q4_PF_MAX + n*o_blocks*40` unchanged; the between-head barrier is the only addition |
| #3 × ROI #17a | arithmetic order per head untouched; `cm`/`ce` walks preserved verbatim in the `C1=0` variant |
| #3 × `CHERRY_ATTN_MERGE_W64` | pipe_w32 path takes the same spec vec; both variants must be exercised in the fixture |

---

## 5. Verification gates (each is a gate, not a check)

### 5.1 Static

```bash
glslc -O --target-env=vulkan1.3 -Iengine/shaders engine/shaders/attn_merge.comp -o /tmp/am.spv
spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/am.spv
cargo build --release -p cherry-inkling2-vulkan          # 0 warnings
cargo test  -p bespoke-cherry-inkling2                   # existing 28/28
```

`RADV_DEBUG=shaderstats` on both variants (one 1-token boot each):

| variant | required |
|---|---|
| `spec=[0,0]` | VGPR ≤ 72 (was 64 wave32), **spills == 0**, LDS printed ≈ 9 KiB |
| `spec=[1,1]` | VGPR ≤ 72, **spills == 0**, LDS **≤ 1 KiB** (this line is the only proof that `C1` really drops `cm`/`ce`; if LDS stays 9 KiB, the constant did not fold — stop and report) |

A tile/knob adopted on timing alone is how the gemm2 tx-64 NaN got in (`deadends` 2026-11-25).

### 5.2 `selftest --filter attn_merge` (extend `attn_merge_check`, selftest.rs:6404-6565)

Keep the existing matrix — `chunks ∈ {0,1,3,4,5,7,16,128,129,512,1024,1200}`, `n ∈ {1,4}`,
`rot ∈ {0,4}`, `bg ∈ {0,1}`, both wave pipelines, tie + NaN partials — and add the candidate axis:

| new cases | assert |
|---|---|
| `spec=[0,0]`, grid `(n,24,1)` | **bit-identical** to `attn_merge_ref` on all 48 existing cases (regression lock; today the fixture picks wave32/wave64 by `(ci+rot)%2`, so also run both pipelines per case) |
| `spec=[1,0]`, grid `(n,8,1)` | **bit-identical** to `attn_merge_ref` on the same 48 × both pipelines = 96 runs (the 3-head consolidation is exact) |
| `spec=[0,1]` and `[1,1]` only where `nch == 1 && bg == 0 && ck != 0` | **bit-identical** to ref. This covers the existing `chunks == 1` cases (`ck = 1`) *and* two new ticks `{ck = 4096, nch = 1, pos = r}` and `{ck = 256, nch = 1, pos = r}` (the `ck > nk` form ROI #2 produces) |
| `C1` + `xq_o` (`p.xq_o != 0`), `G3H ∈ {0,1}`, `rot = 4` | Q8_1 region byte-identical to `x_quant.comp` on the ref f32, and identical on a replay after poisoning the region (existing check, extend to the `hj` loop) |
| `C1=1` with `n = 4` and `tick_n = 2` (early-return rows) | unchanged: rows ≥ `tick_n` write nothing |

Add one Rust unit test for the pure functions: `attn_chunk` returns the legacy pair for
`n ∈ 1..=16 × maxkeys ∈ {0,1,255,256,512,1024,2048,8192,131072} × min ∈ {128,256,512}`
(decode lock), and I1/I2/I3 hold for `n ∈ {128,256,512,1024,2048,4096} × maxkeys ∈
{128,1024,2048,4096,16384,32768,131072}` with the budget on.

### 5.3 GPU A/B (owner-run; these decide adoption)

```bash
BIN=target/release/cherry-inkling2-vulkan
MODEL=/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf

# attribution first, then wall
AUX_PROF=1 $BIN --model $MODEL --device 03:00.0 forward … --chunk 2048     # depth 0, then 8k/16k/32k
# labels to watch: attn_pf, attn_merge, and a check that qkvr/kvq/qsa_k/conv/"rel" do NOT move
# (the usual way a "win" is an attribution shift)
```

Expected at n=2048, depth 0 **[estimate from exact byte counts + audit ms]**:

| step | attn_merge | attn_pf | wall |
|---|---|---|---|
| baseline | 39.2 ms | 103.0 ms | 1182 ms |
| #2 only (`CHERRY_PF_CHUNK_BUDGET=1`, `CHERRY_ATTN_MERGE_3H=0`, `C1` off via `CHERRY_ATTN_MERGE_C1=0`) | ~20 ms | ~96 ms | −23 ms |
| #2 + #3 | **~8 ms** | ~96 ms | −38 ms (−3.2 %) |
| at 16k per chunk | ~98 → ~20 ms | — | ≈ −8 % |
| at 32k per chunk | ~98 → ~20 ms | — | ≈ −10 % |

Acceptance: `attn_merge` label ≤ 25 % of baseline at n=2048/depth 0 and no other label grows > 1 %.
Below those thresholds, revert per ground rule 4 rather than keep a "free" knob.

### 5.4 Losslessness / decode / depth gates

| gate | command | pass |
|---|---|---|
| decode regression | `bench-ram 32768 --steps 96` at n=1/4/8, paired, plus `spec-check --draft-max 7 --prompt 300 --gen 128` | **bit-identical streams**, ms/step within noise (decode takes the unchanged path by construction; this proves it) |
| `spec-check 0,1,3,7` | same binary, `CHERRY_ATTN_MERGE_3H` unset | PASS (0 mismatching positions) |
| prefill KL | the 4-case suite, KL gate 2.9e-4, top-1 == 1 | PASS; with #2 record the KL delta (band, not equality) |
| 32k forward | L-020a/L-022 acceptance band | record the KL delta and max abs Δlogit; **not** bit-equality |
| TDR | only if `PF_ROWKEY_BUDGET` changes: 131k probe | no ring timeout |
| rollback | `CHERRY_PF_CHUNK_BUDGET=0`, `CHERRY_ATTN_MERGE_3H=0`, `CHERRY_ATTN_MERGE_C1=0` | each restores the pre-change timing within noise |

### 5.5 Kernel-KB records (ground rule 0)

* `records/2026-12-0X_pf-roi2-rowkey-budget_attempt01.md` — task/platform/stage/state/action/compiled/
  correct/tolerance/latency_ms/speedup_vs_baseline/verifier/verdict, with the `nch` table and the
  per-depth KL deltas.
* `records/2026-12-0X_pf-roi3-merge-3head-c1_attempt01.md` — the spec-constant ABI, the shaderstats
  VGPR/LDS lines, the fixture matrix, the decode-paired numbers.
* `deadends.md` entry if decode regresses with `G3H=1` at `n ≤ 8` (8 WGs/row underfills 80 CUs):
  record it so nobody re-proposes "just always consolidate".
* `index.md`: one row per record.

---

## 6. Landing order and deletion criteria

1. **#2 alone** (`CHERRY_PF_CHUNK_BUDGET` default 1 after the GPU gate). It is 6 lines + the §2.4
   helper and carries ~60 % of the win. Verify §5.3 row 2 and §5.4.
2. **#3 `C1`** with `G3H=0` (grid unchanged, pure fast path). Verify §5.2 `spec=[0,1]` + shaderstats.
3. **#3 `G3H=1`** for `k.pf()` only. Verify §5.2 `spec=[1,*]` + the decode bench.
4. Delete the loser: if `G3H=1` is within noise of `G3H=0` at prefill and decode is neutral, drop the
   constant and the grid branch rather than ship a knob nobody uses. Keep `CHERRY_PF_CHUNK_BUDGET`
   only until the 32k KL band is recorded, then delete it too (ground rule 4: the ledger keeps the
   measured effect, the code keeps the winner).

Non-goals: no interleaved 3-triple variant; no `KB`/`RT` changes in `attn_pf`; no `attn_qsa_merge`
edits; no change to `attn3`'s KMAX; no change to `PART_BYTES`.
