# L-024c — D-UNION implementation spec (line-exact, byte-verified, GPUVM-fault-proof)

Hand-off target: `omp-beam-worker`. Read-only design session 2026-11-28; HEAD `031f512`.
No GPU, no cargo, no repo edits were performed in this session. Every claim below is either
(a) a direct source citation with file:line, or (b) arithmetic reproducible from those citations
(shown inline). Paths are relative to `bespoke-infer/cores/cherry-inkling2-vulkan/`.

This spec supersedes `scratch/plan-qsa-union-gather-and-det-sel.md` Part 2 wherever they disagree.
The differences are enumerated in §0.2 — they are the traps that killed the previous attempt.

---

## 0. Evidence base and delta from the old blueprint

### 0.1 Verified source facts

| fact | citation |
|---|---|
| `Push` is little-endian scalar layout: `p()` aligns to 8, `u()`/`f()` align to 4, no implicit truncation | `engine/src/gpu.rs:636-664` |
| Every pipeline exposes a 256-byte push range (`push_bytes = 256`), so any block <= 256 B is legal | `gpu.rs:398-424` (esp. 407) |
| Required subgroup size 64 when `wave64`; 256-thread WG = 4 subgroups | `gpu.rs:414-419` |
| `Gpu::buffer_usage()` already contains `VK_BUFFER_USAGE_INDIRECT_BUFFER` **and** `SHADER_DEVICE_ADDRESS`: `STORAGE_BUFFER \| SHADER_DEVICE_ADDRESS \| TRANSFER_SRC \| TRANSFER_DST \| INDIRECT_BUFFER` | `gpu.rs:297-303` |
| `Arena::new_chunk` creates every arena buffer with exactly that mask; `warena = Arena::new(Place::Device, 0)` | `gpu.rs:456-466`; `engine/src/qsa.rs:107` |
| `Arena::alloc` rounds sizes to `ALIGN = 256` and advances `used` by that rounded size ⇒ every `Slice.off` (hence every `cmd_dispatch_indirect` offset) is a multiple of 256 | `gpu.rs:116`, `gpu.rs:478-495`, `gpu.rs:834-844` |
| `Rec::dispatch` emits a barrier after the dispatch **only when `!grouped`**; `group_end` emits it when grouped | `gpu.rs:787-808`, `gpu.rs:701-706` |
| `Rec::dispatch_indirect` calls `sync(Next::Indirect)` *before* binding, and its `sync` barrier includes `dst_access = … \| INDIRECT_COMMAND_READ`; it always barriers after | `gpu.rs:834-848`, `gpu.rs:750-776` |
| `part` = `64 << 20` bytes (64 MiB); partial = 392 floats = 1568 B | `engine.rs:147`, `engine.rs:34`, `attn_qsa.comp:79` |
| `sel` layout `sel[(r*8+slot)*K + i]`, K = `cfg.kblk`; allocated `8*8*K*4` B in `warena` | `qsa_sel.comp:46`, `qsa.rs:127` |
| `uhead` allocated `(8 + 4*(4*kblk+64))*4` B in `warena`; `qargs` 12 B in `warena` | `qsa.rs:132-134`, `qsa.rs:70-73` |
| `qsa_union.comp` exists but is a serial sel→bitmap→ascending-emit scan; it does **not** consume a `ubit` from `qsa_sel` | `shaders/qsa_union.comp:1-81` |
| `attn_qsa_u.comp` at HEAD is a byte-for-byte copy of `attn_qsa.comp` plus one unused `uhead` pointer; grid is `(nch,8,rows)` and each row re-reads host RAM | `shaders/attn_qsa_u.comp:1-324` vs `shaders/attn_qsa.comp:1-324` |
| `attn_qsa` current push = 11 u64 + 11 u32 + 1 f32 = 136 B, emitted at `engine.rs:2105-2128` in exactly the shader declaration order | `attn_qsa.comp:25-30` |
| `attn_qsa_merge` current push = 4 u64 + 3 u32 = 44 B, emitted at `engine.rs:2153` | `attn_qsa_merge.comp:9`, `engine.rs:2153` |
| Current merge is dispatched with `nch = qattn`, `which`, `rot` only (no pointer that could be `0xFFFFFFFF`) | `engine.rs:2149-2154` |
| Per-row QSA select chain is `qsa_q → qsa_score → qsa_sel` at `engine.rs:2007-2015`, outside `group_begin_t("L1152")` at 2055 ⇒ those dispatches already get per-dispatch barriers | `engine.rs:2007-2015`, `engine.rs:2055`, `gpu.rs:802-804` |
| `group_end(g)` closing `L1152` is at `engine.rs:2148`, before the merge | `engine.rs:2148` |
| Selftest patterns/tolerances: `qsa_case` at `selftest.rs:1317-1520` (m/l rel 1e-3, accrel 2e-3); `qsa_sel_case` at `1525-1562`; dispatch sites at `2075`, `2083` | `selftest.rs` |

### 0.2 Corrections to the old blueprint (these ARE the traps)

1. **Old §2.1 proposed a `ubit` bitmap written by `qsa_sel`.** HEAD already has `qsa_union.comp`
   which derives the bitmap from `sel` itself (`qsa_union.comp:32-43`). Keep that. No `qsa_sel`
   change, no `ubit` buffer, no extra push field in `qsa_sel`.
2. **Old §2.4 `UMAX = 4*kblk + 288` and old §2.5 `NCH_TOT = ceil(4*UMAX/U_C)+3 = 76`.**
   Rejected. Uhead holds *block entries* only (U <= 4*kblk), the window is addressed by *chunk
   index* `nu`, so the correct `nch_cap = ceil(max_entries/U_C) + 3` with
   `max_entries = 4*kblk + 64`. At kblk=512, U_C=32 ⇒ `nch_cap = 66+3 = 69`, not 76.
3. **Old §2.4/§2.5 said the window writes at `uhead[0] + c` (`U`, a block count) and merge folds
   `uhead[0] + nch`.** That is a category error: `U` counts blocks, partials are indexed by
   *chunks*. Use `uhead[1] = nu = ceil(U/U_C)` everywhere: window writes at `nu + cw` (cw=0..2),
   merge folds `c = 0 .. nu+2`. This is the single most important stride fix.
4. **Old §2.2 `U_C = 128` with `S[4][3][128]`** cannot hold one score per key (there are
   `4*U_C = 512` keys per chunk). Fixed: `U_C = 32`, `NK = 4*U_C = 128` key slots.
   Measured LDS below = 28.19 KiB (< 32 KiB ⇒ 2 WG/CU).
5. **Old blueprint did not gate on "all rows share one sequence".** If rows came from different
   `res`, an identical block id addresses *different tokens / different page tables*, so a shared
   K/V read would be wrong. Explicit host gate in §8.1.
6. **`attn_qsa_u.comp` at HEAD is NOT a union kernel.** It must be fully replaced (§5), not patched.

---

## 1. Constants and invariants (single source of truth)

```
U_C     = 32u                 // uhead entries per attn_qsa_u workgroup (spec constant id 4)
NK      = 4u * U_C = 128u     // union key slots per workgroup
NROWMAX = 4u
QW      = 1024u               // SP_WRECENT, unchanged from attn_qsa.comp:35
WINDOW_CHUNKS = 3u            // ceil(1056/512), unchanged grid for the window pass
max_entries   = 4u*kblk + 64u // == qsa.rs:132; also the uhead emit bound
U             = uhead[0]      // number of union block entries (<= 4*kblk <= max_entries)
nu            = uhead[1]      // = ceil(U/U_C) = indirect grid.x
nch_cap       = ceil(max_entries/U_C) + 3   // FIXED per-(r,g) partial stride in union mode
```

Invariants to be asserted on the host before arming (all cheap, all `u32`/`usize`):

```
2 <= k.n <= 4                         // union arms only for verify rows
k.qsa_chain && !pf && qsa_full.is_some()
all rows have the same res (sequence)  // §8.1 — required for shared K/V addressing
qs.cfg.kblk <= 1024
max_entries <= uhead_bytes/4 - 8       // qsa.rs:133 makes this an equality
nch_cap*392*4*8*k.n <= PART_BYTES      // 69*392*4*8*4 = 3,462,144 <= 67,108,864 @kblk512
ceil(4*max_entries/U_C) is not used; use the formula above verbatim
```

Runtime invariants enforced in shaders (§4, §5, §6, §7):

```
nrow in [2,4]        (qsa_union gate, attn_qsa_u gate)
b = entry & 0xFFFF < nblk
rowmask = entry >> 16 in [1, 1<<nrow)
key = 4*b + kk, 0 <= kk < 4;  key < kme_r  ⇒  key <= pos_r  (no unsigned underflow)
idx = r0 + (key - base) < nmax for batch sources
VSC == 0xFFFFFFFFu ⇒ no V read, no NaN
c < p.nch and (window) c + nu < p.nch;  merge nc = min(nu+3, p.nch)
U < max_entries before every uhead write
```

---

## 2. Trap triage — explicit resolutions

| # | trap from the task | resolution (section) |
|---|---|---|
| 1 | true 1-read-per-key union gather, NO outer `for(r)` around host RAM | §5 phase 1 (one thread per key decodes K **once**, dots all active rows) + §5 phase 3 (16 threads per key decode V **once** into `VT`, then serial per-row accumulate from LDS). QS staged once (§5.1). LDS 28.19 KiB proof §9. |
| 2 | exact push byte layouts; n=1 must never pass `0xFFFFFFFF` as uhead | §3 tables; §6/§7 patches; §8.2 merge push uses `if qunion { qs.uhead.addr } else { 0u64 }`. |
| 3 | one stride in all three shaders | Fixed `p.nch = nch_cap` in `attn_qsa_u`, window `attn_qsa`, and `attn_qsa_merge`; runtime chunk offset/fold count from `uhead[1] = nu`; host assert `nu+3 <= nch_cap` (§1, §8). |
| 4 | barrier before indirect arg read; qargs usage bit | §10: `gpu.rs:297-303` **already** has `INDIRECT_BUFFER` — **no gpu.rs change**. Explicit `rec.barrier(g)` after `qsa_union` and before `dispatch_indirect` (§8.3). |
| 5 | mathematical bounds | §11 proof with per-address arguments; selftest §12. |

---

## 3. Exact push-constant byte layouts (byte-verified against `Push::align`)

`Push::p` = 8-byte aligned u64 LE; `Push::u`/`Push::f` = 4-byte aligned LE (`gpu.rs:644-663`).
`scalar` GLSL layout uses the same alignment. Offsets below were computed with that rule and
are also the exact offsets the patched GLSL structs must declare.

### 3.1 `qsa_union.comp` — 48 B (no current Rust caller; §8.3 defines it)

| off | type | field | Rust |
|---:|---|---|---|
| 0 | u64 | `sel` | `.p(qs.sel.addr)` |
| 8 | u64 | `uhead` | `.p(qs.uhead.addr)` |
| 16 | u64 | `qargs` | `.p(qs.qargs.addr)` |
| 24 | u64 | `tick` | `.p(k.tick)` |
| 32 | u32 | `nblk` | `.u(qs.nblk)` |
| 36 | u32 | `k` | `.u(qs.cfg.kblk)` |
| 40 | u32 | `slot` | `.u(i as u32)` |
| 44 | u32 | `nrow` | `.u(k.n as u32)` |

### 3.2 `attn_qsa_u.comp` — 152 B (new pipeline)

| off | type | field | Rust |
|---:|---|---|---|
| 0,8,…,80 | u64 ×11 | `q,tab,bkv,base,part,tick,tail,page_bytes,slot_off,sealed,sel` | exactly the 11 `.p()` of `engine.rs:2106-2116` |
| 88 | u64 | `uhead` | `.p(qs.uhead.addr)` |
| 96 | u32 | `nmax` | `.u(NMAX as u32)` |
| 100 | u32 | `slot` | `.u(slot)` |
| 104 | u32 | `nsw` | `.u(40)` |
| 108 | u32 | `ring` | `.u(RING as u32)` |
| 112 | u32 | `nblk` | `.u(qs.nblk)` |
| 116 | u32 | `kstride` | `.u(0)` (unused in union mode; pinned for layout stability) |
| 120 | u32 | `nch` | `.u(nch_cap)` — **the stride** |
| 124 | u32 | `extent` | `.u(hp.extent as u32)` |
| 128 | u32 | `tail_cap` | `.u(c.tail_cap as u32)` |
| 132 | u32 | `tslot` | `.u(if ts==usize::MAX {0} else {ts as u32})` |
| 136 | u32 | `tres` | `.u((c.kvf.ntslots()*2*c.tail_cap*2048) as u32)` |
| 140 | u32 | `nrow` | `.u(k.n as u32)` |
| 148 | f32 | `scale` | `.f(1.0/(hp.hd as f32).sqrt())` |

Note: 11 u32 precede `nrow` (96..139), then `nrow` at 140 and `scale` at 148:
96+11*4 = 140, 140+4 = 144, 144+4 = 148, total **152**. Do not copy the 11-u32 count
from `attn_qsa` and stop there — this struct has one extra u32 (`nrow`).

### 3.3 `attn_qsa.comp` — 144 B after patch (both per-row and window dispatches)

Prefix is byte-identical to today: 11 u64 at 0..87, 11 u32 at 88..131, `f32 scale` at 132..135
(`attn_qsa.comp:25-30`, `engine.rs:2105-2128`). Append one u64:

| off | type | field | Rust |
|---:|---|---|---|
| 136 | u64 | `uhead` | `.p(0u64)` for the untouched per-row path; `.p(qs.uhead.addr)` for the window-only pass |

136 is 8-byte aligned already (no padding). Total 144 <= 256.

### 3.4 `attn_qsa_merge.comp` — 52 B after patch

`uhead` is inserted **after `gate`**, not appended after `rot` (appending would force 4 bytes of
padding to 48 before a u64 and change `nch`'s offset from 40 to 48).

| off | type | field | Rust |
|---:|---|---|---|
| 0 | u64 | `part` | `.p(b.part.addr)` |
| 8 | u64 | `dst` | `.p(b.att.addr)` |
| 16 | u64 | `tick` | `.p(k.tick)` |
| 24 | u64 | `gate` | `.p(b.gte.addr)` |
| 32 | u64 | `uhead` | `.p(if qunion { qs.uhead.addr } else { 0u64 })` — **never `0xFFFFFFFFu`** |
| 40 | u32 | `nch` | `.u(if qunion { nch_cap } else { qattn })` |
| 44 | u32 | `which` | `.u(which)` |
| 48 | u32 | `rot` | `.u(rot)` |

---

## 4. `shaders/qsa_union.comp` — full replacement

Keep the existing push block (§3.1). Replace lines 15-81 with the following. The only semantic
changes vs HEAD are: (a) `UC = 32` instead of the hardcoded 128 in `nu`; (b) rowmask encoded in
bits 16..19 (`<< 16`) instead of 24; (c) the emit bound is `U < max_entries` instead of the
HEAD bug `pos + 8 < 8 + 4*max_entries` (which permitted 4× overshoot and a GPUVM fault at
`qsa_union.comp:68-70`); (d) explicit gates for `k`, `slot`, `words`, `rowmask`.

```glsl
#version 460
#include "common.glsl"
layout(local_size_x = 256) in;
layout(push_constant, scalar) uniform P {
    uint64_t sel;
    uint64_t uhead;
    uint64_t qargs;
    uint64_t tick;
    uint nblk;
    uint k;
    uint slot;
    uint nrow;
} p;
#define UC 32u
shared uint bm[4][2048];                 // 32 KiB LDS, one WG only

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint max_entries = 4u * p.k + 64u;
    if (p.nrow < 2u || p.nrow > 4u || p.nblk == 0u || p.nblk > 65536u ||
        p.k == 0u || p.k > 65536u || p.slot >= 8u) {
        if (tid == 0u) {
            U32(p.uhead).v[0] = 0u; U32(p.uhead).v[1] = 0u;
            U32(p.qargs).v[0] = 0u; U32(p.qargs).v[1] = 8u; U32(p.qargs).v[2] = 1u;
        }
        return;
    }
    for (uint i = tid; i < 4u * 2048u; i += 256u)
        bm[i >> 11u][i & 2047u] = 0u;
    barrier();
    if (tid == 0u) {
        for (uint r = 0u; r < p.nrow; ++r) {
            const uint64_t selb = p.sel + (uint64_t(r) * 8u + p.slot) * uint64_t(p.k) * 4ul;
            for (uint i = 0u; i < p.k; ++i) {
                const int b = I32(selb).v[i];
                if (b < 0 || uint(b) >= p.nblk) continue;
                bm[r][uint(b) >> 5u] |= 1u << (uint(b) & 31u);
            }
        }
    }
    barrier();
    if (tid == 0u) {
        const uint words = (p.nblk + 31u) >> 5u;   // <= 2048 by the nblk gate
        uint U = 0u;
        for (uint w = 0u; w < words; ++w) {
            uint all = 0u;
            for (uint r = 0u; r < p.nrow; ++r) all |= bm[r][w];
            U += bitCount(all);
        }
        if (U > max_entries) U = max_entries;
        uint pos = 0u;
        for (uint w = 0u; w < words; ++w) {
            uint all = 0u;
            for (uint r = 0u; r < p.nrow; ++r) all |= bm[r][w];
            for (uint bit = 0u; bit < 32u; ++bit) {
                if (((all >> bit) & 1u) == 0u) continue;
                const uint block = w * 32u + bit;
                if (block >= p.nblk) continue;
                uint rowmask = 0u;
                for (uint r = 0u; r < p.nrow; ++r)
                    if (((bm[r][w] >> bit) & 1u) != 0u) rowmask |= 1u << r;
                if (rowmask == 0u) continue;
                if (pos < max_entries && 8u + pos < (8u + max_entries))
                    U32(p.uhead).v[8u + pos] = (rowmask << 16u) | block; // block < 65536 fits 16 bits
                ++pos;
            }
        }
        if (pos < U) U = pos;
        const uint nu = (U + UC - 1u) / UC;
        U32(p.uhead).v[0] = U;
        U32(p.uhead).v[1] = nu;
        U32(p.qargs).v[0] = nu; U32(p.qargs).v[1] = 8u; U32(p.qargs).v[2] = 1u;
    }
}
```

Host-side capacity arithmetic (kblk=512): `max_entries = 2112`,
`uhead` allocation `8 + 4*2112 = 8456` u32 (`qsa.rs:133`), so `8+pos < 8456` and
`pos < 2112` are equivalent; both are kept so the proof does not depend on allocation rounding.
`U <= 4*kblk = 2048 <= 2112`, so no entry is dropped in the configured geometry.

---

## 5. `shaders/attn_qsa_u.comp` — full replacement (the actual union gather)

This file currently duplicates `attn_qsa.comp`; replace it wholesale. Do **not** add an outer
`for (r)` around any host-RAM read: the K decode is one thread per key and the V decode is 16
threads per key, both independent of `r`; only the *dots* and *accumulations* loop over rows.

### 5.1 Declaration and LDS layout (exact sizes, see §9)

```glsl
#version 460
#include "kv.glsl"
#extension GL_EXT_control_flow_attributes : require
layout(local_size_x = 256) in;
layout(push_constant, scalar) uniform P {
    uint64_t q, tab, bkv, base, part, tick, tail, page_bytes, slot_off, sealed, sel, uhead;
    uint nmax, slot, nsw, ring, nblk, kstride, nch, extent, tail_cap, tslot, tres;
    uint nrow;
    float scale;
} p;
layout(constant_id = 4) const uint UC = 32u;   // spec[4]
layout(constant_id = 5) const uint NSUB = 4u;  // spec[5]
#define QW 1024u
#define NK (4u * UC)

shared vec4  QS[4][3][32];        // 6144 B
shared float S[4][3][NK];         // 6144 B
shared float VT[16][128];         // 8192 B  (decoded V row, one key per 16 lanes)
shared float acc2[NSUB][16][24];  // 6144 B
shared float red[12][4];          //  192 B  (12 = nrowmax*3)
shared uint  AM[NK];              //  512 B  (active-row mask per key slot)
shared uint64_t VAD[NK];          // 1024 B
shared uint  VSC[NK];             //  512 B
```

`QW`, `NSUB`, `tail_row()`, the K decoders, the V decoders and the bias fetch are copied verbatim
from `attn_qsa.comp:35-53`, `107-204`, `241-298`; only the row dimension of the *arithmetic* is
new. Pipeline key: `g.pipe("attn_qsa_u", &[sp[0],sp[1],sp[2],sp[3], 32, 4])`.

### 5.2 Prologue / empty chunk

```glsl
uint c = gl_WorkGroupID.x, g = gl_WorkGroupID.y;
uint t = gl_LocalInvocationID.x;
uint nrow = min(min(p.nrow, tick_n(p.tick)), 4u);
uint nu = U32(p.uhead).v[1];
if (c >= nu || c >= p.nch || nrow < 2u) {
    // exact indirect dispatch should prevent this; write sentinels so merge stays finite
    for (uint r = 0u; r < nrow; ++r) {
        uint64_t dst = p.part + (((uint64_t(r)*8u + g)*p.nch + c)*392u)*4u;
        if (t < 6u) F32(dst).v[t] = t < 3u ? -1e30 : 0.0;
        for (uint i = t; i < 384u; i += 256u) F32(dst + 32ul).v[i] = 0.0;
        barrier();
    }
    return;
}
// QS: 4 rows x 3 heads x 32 vec4, staged ONCE per workgroup
for (uint i = t; i < 384u; i += 256u) {
    uint rr = i / 96u, hh = (i / 32u) % 3u, qi = i & 31u;
    QS[rr][hh][qi] = V4(p.q + (uint64_t(rr)*3072u + (uint64_t(g)*3u + hh)*128u)*4u).v[qi];
}
for (uint j = t; j < NK; j += 256u) {
    AM[j] = 0u; VAD[j] = 0ul; VSC[j] = 0xFFFFFFFFu;
    for (uint rr = 0u; rr < 4u; ++rr)
        for (uint hh = 0u; hh < 3u; ++hh) S[rr][hh][j] = -1e30;
}
barrier();
```

### 5.3 Phase 1 — K decoded ONCE per union key, dots against all active rows

Threads `t < NK` (128 of 256) own one key slot `j`; threads 128..255 only participate in
reductions. There is **no** `for (r)` around the address computation or the dequantizer.

```glsl
if (t < NK) {
    const uint j = t;
    const uint ent = U32(p.uhead).v[8u + (j >> 2u)];   // u < UC, 8+u < 8+UC
    const uint b   = ent & 0xFFFFu;
    const uint rmask = (ent >> 16u) & 0xFu;
    const uint key = 4u*b + (j & 3u);
    uint amask = 0u;
    if (rmask != 0u && b < p.nblk) {
        for (uint r = 0u; r < nrow; ++r) {
            if (((rmask >> r) & 1u) == 0u) continue;
            uint pos_r = row_pos(p.tick, r);
            uint kme_r = pos_r + 1u > QW ? (pos_r + 1u - QW) & ~31u : 0u;
            if (key < kme_r) amask |= 1u << r;            // ⇒ key <= pos_r
        }
    }
    if (amask != 0u) {
        uint ra = 0u; while (((amask >> ra) & 1u) == 0u) ++ra;  // reference row = first active
        uint pos_a = row_pos(p.tick, ra), base_a = row_base(p.tick, ra), r0_a = row_r0(p.tick, ra);
        uint64_t pt = row_pt(p.tick, ra);
        uint rs = row_ring(p.tick, ra);
        Cache cc = Cache(p.base, p.page_bytes, p.slot_off, 0u, p.slot, p.nsw, p.ring);
        uint sealed = kvn_fmt(KQ) ? U32(p.sealed).v[row_seq(p.tick, ra)*8u + p.slot] : base_a;
        float d[4][3];
        for (uint r = 0u; r < 4u; ++r) for (uint h = 0u; h < 3u; ++h) d[r][h] = 0.0;
        bool ok = true;
        if (key < sealed && kvn_fmt(KQ)) {
            uint64_t tl = kvn_tile(cc, pt, 0u, key, g);
            uint crow = key & 127u;
            for (uint l = 0u; l < 16u; ++l) {
                float v[8]; kvn_row8(KQ, tl, crow, l, true, v);   // ONE read of the K row
                vec4 a = vec4(v[0],v[1],v[2],v[3]), bb = vec4(v[4],v[5],v[6],v[7]);
                for (uint r = 0u; r < nrow; ++r) if (((amask >> r) & 1u) != 0u) {
                    d[r][0] += dot(a, QS[r][0][2u*l]) + dot(bb, QS[r][0][2u*l+1u]);
                    d[r][1] += dot(a, QS[r][1][2u*l]) + dot(bb, QS[r][1][2u*l+1u]);
                    d[r][2] += dot(a, QS[r][2][2u*l]) + dot(bb, QS[r][2][2u*l+1u]);
                }
            }
        } else if (key >= sealed && key < base_a) {
            uint64_t tr = tail_row(row_seq(p.tick, ra), 0u, g, key);
            for (uint l = 0u; l < 16u; ++l) {
                float v[8]; tail_row8(tr, l, v);                  // ONE read
                vec4 a = vec4(v[0],v[1],v[2],v[3]), bb = vec4(v[4],v[5],v[6],v[7]);
                for (uint r = 0u; r < nrow; ++r) if (((amask >> r) & 1u) != 0u) {
                    d[r][0] += dot(a, QS[r][0][2u*l]) + dot(bb, QS[r][0][2u*l+1u]);
                    d[r][1] += dot(a, QS[r][1][2u*l]) + dot(bb, QS[r][1][2u*l+1u]);
                    d[r][2] += dot(a, QS[r][2][2u*l]) + dot(bb, QS[r][2][2u*l+1u]);
                }
            }
        } else {
            uint64_t kpl; uint cap, idx;
            if (key < base_a) { cache_loc(cc, pt, rs, 0u, key, kpl, cap, idx); }
            else { kpl = batch_plane(p.bkv, p.nmax, 0u); cap = p.nmax; idx = r0_a + (key - base_a); }
            ok = idx < cap;
            if (ok) {
                uint64_t kd = bat_data(kpl, cap, 0u, g, idx);
                uvec2 ksc = U2(bat_scale(kpl, cap, 0u, g, idx)).v[0];
                vec4 ks = vec4(unpackHalf2x16(ksc.x), unpackHalf2x16(ksc.y));
                // The three ladder branches are copied from attn_qsa.comp:148-197 with one
                // change only: each `d0/d1/d2 += term` becomes the same term inside a loop
                // over active r. The dequant float and the ascending l/i/b32 order are unchanged.
                if (KQ == 1u) {
                    for (uint i = 0u; i < 8u; ++i) {
                        uvec4 w = U4(kd).v[i];
                        for (uint e = 0u; e < 4u; ++e) {
                            uint word = w[e];
                            vec4 kv4 = vec4(float(bitfieldExtract(int(word), 0, 8)),
                                            float(bitfieldExtract(int(word), 8, 8)),
                                            float(bitfieldExtract(int(word), 16, 8)),
                                            float(bitfieldExtract(int(word), 24, 8))) * ks[i >> 1u];
                            uint qi = i * 4u + e;
                            for (uint r = 0u; r < nrow; ++r) if (((amask >> r) & 1u) != 0u) {
                                d[r][0] += dot(kv4, QS[r][0][qi]);
                                d[r][1] += dot(kv4, QS[r][1][qi]);
                                d[r][2] += dot(kv4, QS[r][2][qi]);
                            }
                        }
                    }
                } else if (KQ == 2u) {
                    uvec4 hw[2];
                    hw[0] = U4(kd + 64u).v[0]; hw[1] = U4(kd + 64u).v[1];
                    for (uint i = 0u; i < 4u; ++i) {
                        uvec4 lw = U4(kd).v[i];
                        for (uint e = 0u; e < 4u; ++e) {
                            uint l = i * 4u + e;
                            uint lo4 = lw[e];
                            uint hwd = hw[l >> 3u][(l >> 1u) & 3u];
                            uint hi = (hwd >> (16u * (l & 1u))) & 0xFFFFu;
                            float sc = ks[l >> 2u];
                            vec4 a = vec4(float(int(((lo4) & 15u) | ((hi & 3u) << 4)) - 32),
                                          float(int(((lo4 >> 4) & 15u) | (((hi >> 2) & 3u) << 4)) - 32),
                                          float(int(((lo4 >> 8) & 15u) | (((hi >> 4) & 3u) << 4)) - 32),
                                          float(int(((lo4 >> 12) & 15u) | (((hi >> 6) & 3u) << 4)) - 32)) * sc;
                            vec4 bb = vec4(float(int(((lo4 >> 16) & 15u) | (((hi >> 8) & 3u) << 4)) - 32),
                                           float(int(((lo4 >> 20) & 15u) | (((hi >> 10) & 3u) << 4)) - 32),
                                           float(int(((lo4 >> 24) & 15u) | (((hi >> 12) & 3u) << 4)) - 32),
                                           float(int(((lo4 >> 28) & 15u) | (((hi >> 14) & 3u) << 4)) - 32)) * sc;
                            for (uint r = 0u; r < nrow; ++r) if (((amask >> r) & 1u) != 0u) {
                                d[r][0] += dot(a, QS[r][0][2u*l]) + dot(bb, QS[r][0][2u*l+1u]);
                                d[r][1] += dot(a, QS[r][1][2u*l]) + dot(bb, QS[r][1][2u*l+1u]);
                                d[r][2] += dot(a, QS[r][2][2u*l]) + dot(bb, QS[r][2][2u*l+1u]);
                            }
                        }
                    }
                } else {
                    uint64_t ksc64 = bat_scale(kpl, cap, 0u, g, idx);
                    uint kfmt = key < base_a ? KQ : kv_fmt_bb(0u);
                    for (uint b32 = 0u; b32 < 4u; ++b32) {
                        float vw[32];
                        kv_row32(kfmt, kd, ksc64, b32, vw);
                        for (uint j2 = 0u; j2 < 4u; ++j2) {
                            uint l = 4u*b32 + j2;
                            vec4 a = vec4(vw[8u*j2], vw[8u*j2+1u], vw[8u*j2+2u], vw[8u*j2+3u]),
                                 bb = vec4(vw[8u*j2+4u], vw[8u*j2+5u], vw[8u*j2+6u], vw[8u*j2+7u]);
                            for (uint r = 0u; r < nrow; ++r) if (((amask >> r) & 1u) != 0u) {
                                d[r][0] += dot(a, QS[r][0][2u*l]) + dot(bb, QS[r][0][2u*l+1u]);
                                d[r][1] += dot(a, QS[r][1][2u*l]) + dot(bb, QS[r][1][2u*l+1u]);
                                d[r][2] += dot(a, QS[r][2][2u*l]) + dot(bb, QS[r][2][2u*l+1u]);
                            }
                        }
                    }
                }
            }
        }
        if (!ok) amask = 0u;
        // V address staged ONCE per key (no host V read here)
        if (amask != 0u) {
            if (key < sealed && kvn_fmt(VQ)) {
                VAD[j] = kvn_tile(cc, pt, 1u, key, g); VSC[j] = 2u << 30;
            } else if (key < base_a && p.tail_cap != 0u) {
                VAD[j] = tail_row(row_seq(p.tick, ra), 1u, g, key); VSC[j] = 1u << 30;
            } else {
                uint64_t kp = batch_plane(p.bkv, p.nmax, 1u);
                uint idx = r0_a + (key - base_a);
                if (idx < p.nmax) {
                    uint64_t dva = bat_data_f(kp, p.nmax, kv_fmt_bb(1u), g, idx);
                    uint scoff = uint(bat_scale_f(kp, p.nmax, kv_fmt_bb(1u), g, idx) - dva);
                    if (scoff < (1u << 30)) { VAD[j] = dva; VSC[j] = (3u << 30) | scoff; }
                }
            }
            for (uint r = 0u; r < nrow; ++r) if (((amask >> r) & 1u) != 0u) {
                uint pos_r = row_pos(p.tick, r);
                uint dist = min(pos_r - key, p.extent);            // key <= pos_r proven above
                uint64_t tabr = (uint64_t(r)*24u + g*3u)*(p.extent + 1u) + dist;
                S[0][j] = d[r][0]*p.scale + ldf(p.tab, tabr);
                S[1][j] = d[r][1]*p.scale + ldf(p.tab, tabr + (p.extent + 1u));
                S[2][j] = d[r][2]*p.scale + ldf(p.tab, tabr + 2u*(p.extent + 1u));
            }
        }
        AM[j] = amask;                       // single authoritative validity byte per row
    }
}
barrier();   // AM / S / VAD / VSC visible to every thread
```

Exactness note: each `d[r][h]` is accumulated in the same ascending `l`/`i`/`b32`/`j` order and
with the same dequantized `vec4` values as `attn_qsa.comp` would use for row `r`. Therefore
every dot product and every bias add is bit-identical to the per-row kernel; only later
reductions re-associate (§2.1 of the old blueprint).

### 5.4 Phase 2 — per-row max / exp / sum over the chunk's 128 key slots

```glsl
float mloc[12]; for (uint i=0u;i<12u;++i) mloc[i] = -1e30;
for (uint j = t; j < NK; j += 256u)
    for (uint r = 0u; r < nrow; ++r) for (uint h = 0u; h < 3u; ++h)
        mloc[r*3u+h] = max(mloc[r*3u+h], S[r][h][j]);
for (uint i = 0u; i < 12u; ++i) {
    float mx = subgroupMax(mloc[i]);
    if (subgroupElect()) red[i][gl_SubgroupID] = mx;
}
barrier();
float mm[12];
for (uint i=0u;i<12u;++i) mm[i] = max(max(red[i][0],red[i][1]), max(red[i][2],red[i][3]));
barrier();
float esum[12]; for (uint i=0u;i<12u;++i) esum[i] = 0.0;
for (uint j = t; j < NK; j += 256u)
    for (uint r = 0u; r < nrow; ++r) for (uint h = 0u; h < 3u; ++h) {
        float w = (mm[r*3u+h] > -1e29 && S[r][h][j] > -1e29)
                ? exp(S[r][h][j] - mm[r*3u+h]) : 0.0;     // L-021c guard
        S[r][h][j] = w; esum[r*3u+h] += w;
    }
for (uint i = 0u; i < 12u; ++i) {
    float sm = subgroupAdd(esum[i]);
    if (subgroupElect()) red[i][gl_SubgroupID] = sm;
}
barrier();
float ls[12];
for (uint i=0u;i<12u;++i) ls[i] = (red[i][0]+red[i][1]) + (red[i][2]+red[i][3]);
for (uint r = 0u; r < nrow; ++r) {                 // m/lsum slot of the 392-float partial
    uint64_t dst = p.part + (((uint64_t(r)*8u + g)*p.nch + c)*392u)*4u;
    if (t < 6u) F32(dst).v[t] = t < 3u ? mm[r*3u+t] : ls[r*3u+(t-3u)];
}
barrier();
```

### 5.5 Phase 3 — V decoded ONCE per union key, then per-row accumulation from LDS

16 lanes per key decode the 16 eight-dim slices into `VT`. The `VSC == 0xFFFFFFFFu` sentinel is
the only branch that may skip a V read; it writes zeros so `0*0 = 0` cannot become NaN.

```glsl
uint grp = t >> 4u, l = t & 15u;
for (uint sub = 0u; sub < NK/16u; ++sub) {
    uint jj = sub*16u + grp;                     // key slot owned by this lane group
    if (VSC[jj] == 0xFFFFFFFFu) {
        for (uint e=0u;e<8u;++e) VT[jj][8u*l+e] = 0.0;
    } else {
        float vf[8]; uint64_t vd = VAD[jj]; uint mode = VSC[jj] >> 30u;
        if (mode == 0u) kv_row8(VQ, vd, vd + (VSC[jj] & 0x3FFFFFFFu), l, vf);
        else if (mode == 1u) tail_row8(vd, l, vf);
        else if (mode == 2u) {
            uint b2 = U32(p.uhead).v[8u + (jj >> 2u)] & 0xFFFFu;
            uint crow = (4u*b2 + (jj & 3u)) & 127u;
            kvn_row8(VQ, vd, crow, l, false, vf);
        } else kv_row8(kv_fmt_bb(1u), vd, vd + (VSC[jj] & 0x3FFFFFFFu), l, vf);
        for (uint e=0u;e<8u;++e) VT[jj][8u*l+e] = vf[e];
    }
    barrier();                                   // VT ready for all rows
    for (uint r = 0u; r < nrow; ++r) {
        float a[3][8];
        for (uint h=0u;h<3u;++h) for (uint e=0u;e<8u;++e)
            a[h][e] = ((AM[jj] >> r) & 1u) != 0u ? S[h][jj] * VT[jj][8u*l+e] : 0.0;
        for (uint h=0u;h<3u;++h) for (uint e=0u;e<8u;++e) {
            float x = a[h][e];
            x += subgroupShuffleXor(x, 16u);
            if (gl_SubgroupSize >= 64u) x += subgroupShuffleXor(x, 32u);
            a[h][e] = x;
        }
        if ((t & 16u) == 0u && (gl_SubgroupSize < 64u || (t & 32u) == 0u))
            for (uint h=0u;h<3u;++h) for (uint e=0u;e<8u;++e)
                acc2[gl_SubgroupID][l][h*8u+e] = a[h][e];
        barrier();
        if (t < 48u) {
            uint h2 = t >> 4u, l2 = t & 15u;
            uint64_t dst = p.part + (((uint64_t(r)*8u + g)*p.nch + c)*392u)*4u;
            for (uint e=0u;e<8u;++e) {
                float o = 0.0;
                for (uint w=0u; w<gl_NumSubgroups; ++w) o += acc2[w][l2][h2*8u+e];
                F32(dst).v[8u + h2*128u + l2*8u + e] = o;
            }
        }
        barrier();                               // acc2 may be overwritten for the next row
    }
}
```

The `(t&16)==0 && (t&32)==0` LDS write predicate and the `subgroupShuffleXor(16/32)` ladder are
identical to `attn_qsa.comp:299-319`; with the forced wave64 (`gpu.rs:414`) 4 subgroups sum the
16 `grp` lanes exactly once. Per-row V accumulation order is ascending key within a sub-chunk;
cross-sub-chunk folding happens in merge — the accepted re-association boundary (§0.2 trap 4 of
the old blueprint).

---

## 6. `shaders/attn_qsa.comp` — minimal patch (window-only mode)

1. Push struct (`attn_qsa.comp:25-30`): append `uint64_t uhead;` **after** `float scale;`.
   Total 144 B (§3.3). All existing offsets unchanged.
2. Replace line 79 with:

```glsl
    // window-only mode: kstride == 0 and uhead != 0 ⇒ partial chunks are nu .. nu+2
    uint wbase = (p.kstride == 0u && p.uhead != 0u) ? U32(p.uhead).v[1] : 0u;
    if (c + wbase >= p.nch) {                      // mathematical stride guard
        if (t < 6u) F32(p.part + (((uint64_t(r)*8u+g)*p.nch + c)*392u)*4u).v[t] = t < 3u ? -1e30 : 0.0;
        return;
    }
    uint64_t dst = p.part + (((uint64_t(r)*8u + g)*p.nch + c + wbase)*392u)*4u;
```

3. No other change. When `wbase == 0` the per-row path is byte-for-byte today's arithmetic.
   Line 60 (`if (r >= tick_n(p.tick)) return;`) stays; window grid is `(3,8,k.n)` host-constant.

---

## 7. `shaders/attn_qsa_merge.comp` — minimal patch

1. Push struct (`attn_qsa_merge.comp:9`) becomes
   `uniform P { uint64_t part, dst, tick, gate, uhead; uint nch, which, rot; } p;` (52 B, §3.4).
2. At line 17, keep `uint64_t b = (uint64_t(r)*8u + g)*p.nch;` — **`p.nch` is the stride in both
   modes.** Add after it:

```glsl
    uint nc = p.nch;                       // non-union (n=1): uhead == 0 ⇒ qattn unchanged
    if (p.uhead != 0u) {
        nc = U32(p.uhead).v[1] + 3u;       // nu union chunks + 3 window chunks
        if (nc > p.nch) nc = p.nch;        // belt-and-braces; host assert in §8.1
    }
```

3. Replace `c < p.nch` at lines 20, 28 and 36 with `c < nc`. Nothing else changes.
   The three loops stay in ascending `c` order; sentinels beyond `nc` are never read.

**Critical n=1 rule:** `engine.rs` passes `uhead = 0u64` whenever `qunion == false`. It must never
pass `0xFFFFFFFFu`, `u64::MAX`, or a dangling address — doing so makes the merge read garbage and
fault. With `uhead == 0`, `nc = p.nch = qattn` exactly as HEAD.

---

## 8. `engine/src/engine.rs` — exact plumbing

### 8.1 Arm gate and constants (insert after `engine.rs:2003`)

```rust
let mut qunion = false;
let mut nch_cap = 0u32;
if let (Some(_i), Some(qs)) = (qsa_full, c.qsa.as_ref()) {
    let same_seq = b.rows[..k.n].windows(2).all(|w| w[0].0 == w[1].0);
    let uc = 32usize;
    let max_entries = 4 * qs.cfg.kblk + 64;
    let cap = (max_entries + uc - 1) / uc + 3;
    if k.qsa_chain && !pf && (2..=4).contains(&k.n) && same_seq
        && qs.cfg.kblk <= 1024
        && cap * 392 * 4 * 8 * k.n <= PART_BYTES
        && std::env::var("CHERRY_QSA_UNION").map_or(true, |v| v != "0") {
        qunion = true;
        nch_cap = cap as u32;
    }
}
```

`b.rows` is the `Vec<(res,pos)>` whose `res` is written into tick at `engine.rs:1670`; verifying
`windows(2)` equality enforces the §0.2(5) shared-addressing invariant. `PART_BYTES` is
`engine.rs:147`; at kblk=512 the product is 3,462,144 B. The `cap` formula is the §1 invariant;
`nu <= ceil(max_entries/UC)` because `qsa_union.comp` clamps `U <= max_entries`, so
`nu + 3 <= nch_cap` is proved, not assumed.

Add `qunion` to the recorded-command-buffer key (`qsa_on`/microbatch shape key near
`engine.rs:1127` / the replay keying site) so a replay never mixes armed and unarmed recordings.

### 8.2 Split-count field (edit `engine.rs:2019`)

```rust
qattn = if qunion {
    nch_cap                                  // stride + "this visit is QSA" marker
} else {
    (4 * qs.cfg.kblk.min(qs.nblk) + 1056 + 511) / 512
};
```
`qattn != 0` therefore still selects the QSA branch at `engine.rs:2097` and the merge at 2149.

### 8.3 Dispatch chain (insert immediately after `engine.rs:2015`, while `grouped == false`)

```rust
if qunion {
    let i = qsa_full.unwrap();
    // 1) qsa_union: sel -> uhead[0]=U, uhead[1]=nu, qargs=(nu,8,1)
    let pu = g.pipe("qsa_union", &[])?;
    let pushu = Push::new()
        .p(qs.sel.addr).p(qs.uhead.addr).p(qs.qargs.addr).p(k.tick)
        .u(qs.nblk).u(qs.cfg.kblk).u(i as u32).u(k.n as u32);   // 48 B, §3.1
    rec.dispatch(g, &pu, &pushu, (1, 1, 1));
    // 2) MANDATORY barrier: qargs is read as indirect args by the NEXT command.
    //    rec.dispatch already barriered (grouped==false); be explicit so a future
    //    group wrapping cannot remove the INDIRECT_COMMAND_READ ordering.
    rec.barrier(g);
    // 3) true union gather, grid read from qargs
    let pua = g.pipe("attn_qsa_u", &[sp[0], sp[1], sp[2], sp[3], 32, 4])?;
    let pusha = Push::new()
        .p(b.q.addr).p(b.tab.addr).p(b.bkv.addr).p(base).p(b.part.addr)
        .p(k.tick).p(c.tail.addr).p(c.page_bytes as u64).p(so)
        .p(c.sealed.addr).p(qsel).p(qs.uhead.addr)
        .u(NMAX as u32).u(slot).u(40).u(RING as u32).u(qs.nblk).u(0).u(nch_cap)
        .u(hp.extent as u32).u(c.tail_cap as u32)
        .u(if ts == usize::MAX { 0 } else { ts as u32 })
        .u((c.kvf.ntslots() * 2 * c.tail_cap * 2048) as u32)
        .u(k.n as u32).f(1.0 / (hp.hd as f32).sqrt());          // 152 B, §3.2
    rec.dispatch_indirect(g, &pua, &pusha, &qs.qargs);
}
```

`qs.qargs` is a `Slice` from `warena`; its buffer already has `INDIRECT_BUFFER` (§0.1) and
`off` is 256-aligned (`gpu.rs:116/478-495`) — **no `gpu.rs` change is needed**.

### 8.4 Window pass (edit the `else if qattn != 0` branch at `engine.rs:2097-2129`)

Keep the existing per-row dispatch untouched for `!qunion`. For `qunion`, dispatch instead:

```rust
if qunion {
    // kstride = 0 ⇒ n_sel = 0 ⇒ key list is exactly [kme, pos]; uhead pushed so the
    // shader can read nu = uhead[1] as its chunk offset (§6).
    let pw = g.pipe("attn_qsa", &[sp[0], sp[1], sp[2], sp[3], 512, 4])?;
    let pushw = Push::new()
        /* identical 11 .p() as engine.rs:2106-2116 */
        .p(qs.uhead.addr)                                   // +8 B at offset 136, total 144
        /* identical 11 .u() as engine.rs:2117-2127, with:
           kstride field = 0,  nch field = nch_cap,  extent/tail_cap/ts/tres unchanged */
        .f(1.0 / (hp.hd as f32).sqrt());
    rec.dispatch(g, &pw, &pushw, (3, 8, k.n as u32));
} else {
    // current per-row attn_qsa, with one extra `.p(0u64)` after the scale for the new layout:
    // … .f(1.0/(hp.hd as f32).sqrt()).p(0u64);
    rec.dispatch(g, &pq, &pushq, (qattn, 8, k.n as u32));
}
```

### 8.5 Merge (edit `engine.rs:2149-2154`)

```rust
let pm = g.pipe("attn_qsa_merge", &[])?;
let pushm = Push::new()
    .p(b.part.addr).p(b.att.addr).p(k.tick).p(b.gte.addr)
    .p(if qunion { qs.uhead.addr } else { 0u64 })   // NEVER 0xFFFFFFFFu
    .u(if qunion { nch_cap } else { qattn })
    .u(which).u(rot);                              // 52 B, §3.4
rec.dispatch(g, &pm, &pushm, (k.n as u32, 24, 1));
```
Hoist `let qs_uhead = c.qsa.as_ref().map_or(0u64, |q| q.uhead.addr);` outside the `if let` at
2001 if the borrow scope requires it; use that variable in the ternary.

### 8.6 Buffers

`qsa.rs:132-134` already allocates `uhead` and `qargs` with the right sizes. No new buffer, no
`qsa.rs` edit, no `cache_bytes` edit. Add a debug assert in `Qsa::new`:
`debug_assert!((8 + 4*max_entries)*4 >= (8 + 4*((max_entries + 31)/32) + 3)*392*4);` — optional;
the real bound is §8.1.

---

## 9. LDS budget (exact, byte-verified)

`attn_qsa_u.comp` shared totals:

| array | elements | bytes |
|---|---:|---:|
| `QS[4][3][32]` vec4 | 384 vec4 | 6,144 |
| `S[4][3][NK]` f32 | 1536 | 6,144 |
| `VT[16][128]` f32 | 2048 | 8,192 |
| `acc2[4][16][24]` f32 | 1536 | 6,144 |
| `red[12][4]` f32 | 48 | 192 |
| `AM[128]` u32 | 128 | 512 |
| `VAD[128]` u64 | 128 | 1,024 |
| `VSC[128]` u32 | 128 | 512 |
| **total** | | **28,864 B = 28.1875 KiB** |

28.19 KiB <= 32 KiB ⇒ **2 WG/CU** on gfx1030 (64 KiB LDS/CU). `qsa_union.comp` uses
`bm[4][2048]` = 32 KiB with one WG. VGPR estimate ~110-140 (12 accumulators in phase 1,
24 in phase 3, small address temps); 2 WG/CU plausible but the kernel is PCIe-latency-bound.

Tuning knob: `UC = 64` would make `S[4][3][256]` = 12,288 B and total 35,008 B = 34.19 KiB
(<= 64 KiB ⇒ 1 WG/CU). Ship `UC = 32` first; only retune after AUX_PROF shows occupancy-bound.

---

## 10. Barriers and indirect-buffer usage — proof

1. `qsa_union` writes `uhead[0]`, `uhead[1]`, `uhead[8+pos]` and `qargs[0..2]`.
2. `rec.dispatch` at §8.3 is issued while `grouped == false` (the `L1152` group only begins at
   `engine.rs:2055`), so `gpu.rs:802-804` sets `pending = true` after it. Explicit `rec.barrier(g)`
   in §8.3 sets it again — idempotent.
3. `dispatch_indirect` calls `sync(Next::Indirect)` first (`gpu.rs:835`); `sync` emits one full
   `cmd_pipeline_barrier` with `src = SHADER_WRITE|TRANSFER_WRITE`,
   `dst = … | INDIRECT_COMMAND_READ`, `srcStages = COMPUTE_SHADER|TRANSFER`,
   `dstStages = COMPUTE_SHADER|TRANSFER|DRAW_INDIRECT` (`gpu.rs:750-776`). That orders both the
   indirect-arg read and the later `uhead[1]` reads in `attn_qsa` window / merge.
4. `dispatch_indirect` ends with `self.barrier(g)` (`gpu.rs:845`), so the window pass and merge
   are ordered as well; `group_end(g)` at `engine.rs:2148` adds a final barrier before merge.
5. `qs.qargs` buffer usage: `Gpu::buffer_usage()` at `gpu.rs:297-303` includes
   `INDIRECT_BUFFER`; `Arena::new_chunk` applies it to every chunk (`gpu.rs:458`), including
   `warena` (`qsa.rs:107`). **Verdict: already correct; zero `gpu.rs` edits.** Do not add a
   second usage flag or move `qargs` to another arena.
6. `cmd_dispatch_indirect(cb, args.buf, args.off)` offset: `args.off` is 256-aligned by
   `Arena::alloc` (`gpu.rs:116/478-495`), satisfying Vulkan's 4-byte alignment for the indirect
   offset. No `Slice::sub` needed.
7. `push_bytes = 256` (`gpu.rs:407`); largest push here is 152 B. `Rec::dispatch`/`dispatch_indirect`
   pad the vector to 256 with zeros (`gpu.rs:797-799`, `840-842`). Padded tail bytes are never
   read by the shaders.

---

## 11. Mathematical GPUVM-fault proof

Every host-RAM/VRAM address used by the new kernel is derived from a guarded integer:

1. **`uhead` entry**: `u = j>>2 < UC = 32`; `8+u <= 39`; allocation has `8+4*max_entries >= 8456`
   u32 for kblk=512. `qsa_union` clamps `U <= max_entries` and writes only when
   `pos < max_entries`, so no write outside `[8, 8+max_entries)`. `nu = ceil(U/UC) <= 66`, and
   `nu + 3 <= nch_cap = 69`.
2. **block id**: `b = ent & 0xFFFF < p.nblk <= 65536` (gate); `qsa_sel` only emits `b < nblk_g <=
   nblk` or `-1` (`qsa_sel.comp:44-49`, `129-153`), and `qsa_union` rechecks `b < nblk`.
3. **key**: `key = 4*b + kk <= 4*65535+3 = 262143`; per active row, `key < kme_r <= pos_r+1`
   ⇒ `key <= pos_r`; therefore `pos_r - key` cannot underflow (`attn_qsa_u` line with `min`).
4. **pool page table**: `cache_loc`/`kvn_tile` read `U32(pt).v[pos>>8]`. `pt` is the row's page
   table sized `MAXPAGES*4` (`engine.rs:1712`). `pos <= maxkeys_full`, host-enforced.
5. **tail ring**: `tail_row` uses `key % tail_cap` and `kvh < 8`; `key < base` and
   `base - sealed <= tail_cap` by the seal discipline (`kv.glsl:17-18`, `engine.rs:3493-3501`).
   Branch is inert when `tail_cap == 0` (`sealed == base` for block formats).
6. **batch planes**: `idx = r0 + (key - base)`; `key <= pos_r` and all rows share `res` ⇒
   `idx <= r0 + (pos_r - base) < nseq <= NMAX = p.nmax`; explicit `idx < cap` guard sets
   `amask = 0` / leaves `VSC = 0xFFFFFFFFu` on violation, so no scale/data read can occur.
7. **VSC sentinel**: initialized to `0xFFFFFFFFu` for every slot; only replaced by
   `mode<<30 | offset` with `offset < 2^30` (checked for mode 3; modes 1/2 use exact constants).
   Phase 3 checks `VSC[jj] == 0xFFFFFFFFu` **before** any V read and zeros `VT` instead.
   Hence no `0 * NaN` and no read through a zero/garbage `VAD`.
8. **bias table**: `dist = min(pos_r-key, extent)` <= `extent`; `tabr` index max
   `(r*24+g*3)*(extent+1) + 2*(extent+1) + extent < 24*(extent+1)`, matching the 24× table
   (`selftest.rs:1328` allocates `24*17*4` for extent=16).
9. **partial buffer**: `((r*8+g)*p.nch + c)*392*4` with `r<8`, `g<8`, `c<p.nch = nch_cap`,
   `nrow<=4`; host asserts `nch_cap*392*4*8*4 <= PART_BYTES` (3.38 MiB of 64 MiB).
10. **QS**: `q + (r*3072 + (g*3+h)*128)*4 + qi*16`, `r<4`, `g<8`, `h<3`, `qi<32`; maximum
    byte offset `3*3072*4 + 23*128*4 + 31*16 < 3072*4*8` (the q-buffer holds >= 8 rows).
11. **merge**: `nc = min(uhead[1]+3, p.nch)`; `c < nc <= p.nch`; stride `p.nch` matches the
    writer; no read beyond the written chunks. With `uhead == 0` (n=1), `nc = p.nch = qattn`
    exactly as HEAD — the forbidden `0xFFFFFFFFu` never enters a push.

---

## 12. Selftest parity case (implement in `selftest.rs` next to `qsa_case` / `qsa_sel_case`)

Reuse the `Fix` fixture machinery of `qsa_case` (`selftest.rs:1317-1520`) but build **four**
tick rows of the same `res` with consecutive `pos = pos0 + r` (the invariant of §8.1), sharing
`pt`, `base`, `r0`, `sealed`. Reuse the 7-format × {VRAM, host} matrix.

1. **uhead scan case** — write four `sel[]` rows with engineered overlap (e.g. row0 {3,7,11},
   row1 {3,8,11}, row2 {3,7,12}, row3 {8,11,12}) plus `-1` pad. Dispatch `qsa_union`, read back
   `uhead`: assert `U = distinct count`, entries strictly ascending `block`, `rowmask` exactly the
   OR of owning rows, `nu = ceil(U/32)`, `qargs = (nu,8,1)`, and bitmap re-zero irrelevant (it is
   rebuilt from `sel`). Run twice; assert byte-identical `uhead` and `qargs`.
2. **partial parity case** — for each fixture:
   - run the *baseline*: 4 separate `attn_qsa` dispatches (kstride = kblk, `wbase=0`) + merge,
     capture `part` bytes for all `(r,g,c)`;
   - run the *union chain*: `qsa_union` → indirect `attn_qsa_u` → window-only `attn_qsa`
     (kstride=0, uhead pushed, grid `(3,8,4)`) → merge with `nch_cap`, uhead pushed;
   - **key-set oracle**: from `uhead` reconstruct the block list and compare, per row, the union
     keys below `kme_r` plus `[kme_r,pos_r]` to the baseline key list; must be identical sets.
   - per row/`g`/head compare merged outputs: `m` and `l` rel error <= **1e-6**, acc rel <=
     **1e-6** normalized as `qsa_case:1501-1510` does (this catches any address/key/weight bug,
     while allowing the declared re-association noise). Also compare against the CPU `kref/vref`
     reference at the existing 1e-3 / 2e-3 tolerances.
   - run the union chain twice; assert the two `part` buffers are **byte-identical** (determinism).
3. **negative cases** (GPUVM guards): push `nrow=1` and `nrow=5` into `qsa_union` and assert the
   fail-closed `uhead[0]=uhead[1]=0`, `qargs=(0,8,1)`; push a `sel` row containing `b >= nblk` and
   assert it is dropped; ensure `VSC == 0xFFFFFFFFu` slots produce zero contribution and no NaN.
4. **n=1 non-regression**: dispatch merge with `uhead = 0`, `nch = qattn` and assert byte-identical
   output to HEAD's `attn_qsa_merge`; this is the explicit guard against the `0xFFFFFFFFu` trap.

Gates to run by the worker (GPU/cargo allowed there): `selftest --device 03:00.0` 0 FAIL;
`spec-check ref/long --prompt 2040,2060 --steps 64 --widths 0,3` 0 mismatches, 0 non-finite,
max|dlogit| <= 1e-4 and two identical repeats; `--prompt 300` still 0.00e0; `park-check ref/long`
with `CHERRY_QSA` set 12/12 bit-identical; `spec-mt g2/deep131072 --steps 64 --width 3` 6/6;
`AUX_PROF=1` 32k W=3 `attn_qsa_u` + window + chain <= 2.0 ms (anchor 4.49 ms per-row).

---

## 13. Rollback and kernel-kb

`CHERRY_QSA_UNION=0` keeps every existing dispatch byte-identical **provided**:
- `attn_qsa.comp` gains a push field that is pushed as `0u64` on the old path (§8.4),
- `attn_qsa_merge.comp` gains a pointer pushed as `0u64` on the old path (§8.5),
- no `qsa_union`/`attn_qsa_u` dispatch is issued.

Record `kernel-kb/records/2026-11-28_l024c-dunion_attempt01.md` with the verifier cells above,
add a `LOG.md` entry, flip the ledger toggle, regenerate the affected bundles. Sequence D-DET
first if cross-run determinism at tied scores is required: `qsa_sel.comp` atomic emission can pick
a different tie subset run-to-run (`engine/LOG.md:1993-2001`), and the union bitmap is
order-invariant only with respect to a *fixed selected set*.
