# DFly2-KV fast attention design (`dfly2kv_attn`, `dfly2kv_merge`, `dfly2kv_corr` MODE 2)

Read-only design. No repo files edited. Target: gfx1030 (RX 6900 XT, 80 CU, wave64 under
RADV/Mesa), Vulkan 1.3, 256-thread workgroups. Sources inspected:
`engine/shaders/dfly2kv_attn.comp`, `dfly2kv_merge.comp`, `dfly2kv_corr.comp`,
`dfly2kv.glsl`, `kv.glsl`, `common.glsl`, `dspark_attn.comp`, `attn3.comp`, `attn_qsa.comp`,
`engine/src/dspark.rs`, `engine/src/engine.rs` (`write_draft_ctl`), and
`kernel-kb/hardware/gfx1030/{subgroups,occupancy}.md`.

**Bit-identity contract used throughout:** the kernel must produce byte-identical
`part[]`/`d.ctx[]` floats for the same inputs. Any re-association of a floating-point sum is
rejected, even if the token stream usually survives it. All claimed wins below either
(a) remove redundant *address* arithmetic / loads, (b) change the *grid partition* while keeping
each pair/dim's ascending-key accumulation inside one thread, or (c) skip provably-empty chunks
whose fold is the exact identity.

---

## 0. Facts that drive the design

| Fact | Value / consequence |
|---|---|
| Workgroup | 256 threads = 4 wave64 subgroups on gfx1030; all reductions must stay `gl_SubgroupSize`-derived (already true). |
| LDS allocation granularity | 1 KiB blocks; per-workgroup Vulkan cap 65,536 B (`hardware/gfx1030/occupancy.md`). |
| Current `dfly2kv_attn` LDS | `QS 24*32*16 = 12,288` + `S 24*256*4 = 24,576` + `RED 24*8*4 = 768` + `VO 24*128*4 = 12,288` = **49,920 B** → allocated 50,176 B → **1 WG/CU**. |
| Current attn live floats | phase 1 `dv[24]` + `mloc[24]` = 48 scalars/thread; phase 3 `a[24]`; all fully unrolled into VGPRs. |
| Current attn dispatch | indirect `grid.x = NCTX+1` **fixed at boot** (`dt[8]=nch_qsa+1`, `dt[12]=DFLY2KV_NCTX_SWA+1=5`). QSA default `kblk=1024, qw=1024` → 21 chunks; SWA 5 chunks, at every `p0`. |
| Current `dfly2kv_corr` MODE 2 | direct grid `(24,1,1)`; one WG per query head; phase 3 is 128 threads × `nc` (≤1023) iterations of `ring_vdim` = 2 `cache_loc` + `kv_row8` per dim per key. |
| f16 ring geometry | `KVB=VVB=7`: cell = 256 B, no scale region. `plane = rings + (res*NSW + slot)*bat_pair_bytes(RING)`; `data = plane + (g*RING + idx)*256`, `idx = key % RING`, `RING=2080`. |
| `RING=2080 > nc_max(1023)` | per-window wrap needs at most one conditional subtract; no 64-bit modulo needed in loops. |

Two latent dependencies surfaced while wiring the dynamic grid (must be fixed with it):

1. **`dfly2kv_nctx_qsa` is 31 keys short.** `dfly2kv_attn.comp:196` aligns the window start down:
   `kme = (p0-QW) & ~31`, so the window is `QW + (0..31)` keys and
   `total_max = 4*kblk + qw + 31`. The helper (`dspark.rs:40`) and the shader's `NCTX` use
   `(4*kblk + qw + 255)/256`. For `kblk=512, qw=1024` that is 12 instead of 13. Fix the helper
   to `(4*kblk + qw + 31 + 255)/256` (unit test `dfly2kv_nctx_qsa(512,1024) == 12` → `13`).
   Without it the dynamic grid could legitimately ask for `NCTX+1` chunks and the clamp would
   silently drop the newest window keys.
2. **`dfly2kv_merge` interprets `dt[8]`/`dt[12]` as "context chunk count", but the host writes
   `grid.x = nch+1`.** Today the static clamp `min(word, NCTX)` hides the off-by-one. A dynamic
   word exposes it: merge must read `nch = word - 1`.

---

## 1. `dfly2kv_attn`: dynamic chunk grid

### 1.1 Host: exact per-tick `nch` (no device readback)

Add to `dspark.rs`:

```rust
pub const DFLY2KV_WIN: usize = 1024;   // dfly2kv.glsl DF_WIN
pub const DFLY2KV_RWG_SWA: usize = 1;  // rows per WG, SWA pipeline  (grid.z = 8)
pub const DFLY2KV_RWG_QSA: usize = 4;  // rows per WG, QSA pipeline  (grid.z = 2)

pub fn dfly2kv_nctx_qsa(kblk: usize, qw: usize) -> usize {
    (4 * kblk + qw + 31 + 255) / 256          // C14 fix: window alignment slack
}

/// Context chunks (intra chunk excluded) needed at this p0.
pub fn dfly2kv_nch_swa(pos0: usize) -> usize {
    let lo = pos0.saturating_sub(DFLY2KV_WIN - 1);   // shader: p0-(DF_WIN-1)
    (pos0 - lo + 255) / 256
}

pub fn dfly2kv_nch_qsa(pos0: usize, kblk: usize, qw: usize, exqw: bool) -> usize {
    let kme = if pos0 > qw { (pos0 - qw) & !31 } else { 0 };
    // qsa_sel emits at most min(kblk, ncand) blocks. EXQW: candidates are blocks below kme
    // (<= kme/4). Legacy EXQW=0: all blocks of the row are candidates (<= nblk_g = pos0/4).
    let ncand = if exqw { (kme / 4).min(kblk) } else { (pos0 / 4).min(kblk) };
    (4 * ncand + (pos0 - kme) + 255) / 256
}
```

In `engine.rs::write_draft_ctl`, for `dfly2kv` (replacing the current `nch_qsa`/`dt` block):

```rust
let q  = self.card.qsa.as_ref().unwrap();
let qw = q.cfg.qw as usize;
let kblk = q.cfg.kblk as usize;
let nch_qsa = crate::dspark::dfly2kv_nch_qsa(pos0, kblk, qw, crate::qsa::exclude_qw());
let nch_swa = crate::dspark::dfly2kv_nch_swa(pos0);
// ctl words 5/6 are otherwise unused on the dfly2kv path; they become the shader's nctx.
d.ctl.write(0, &[anchor, frow as u32, pos0 as u32, rewind as u32, keep as u32,
                 nch_qsa as u32, nch_swa as u32, res, 0,0,0,0,0,0,0,0]);
dt[2]  = DBLOCK as u32;
dt[8]  = (nch_qsa + 1) as u32; dt[9]  = 8; dt[10] = (DBLOCK / DFLY2KV_RWG_QSA) as u32;
dt[12] = (nch_swa + 1) as u32; dt[13] = 8; dt[14] = (DBLOCK / DFLY2KV_RWG_SWA) as u32;
```

Why this is exact:

- `qsa_sel.comp` emits block ids only below `kme` under `EXQW` (default ON) and pads `-1`;
  `nsel_actual ≤ min(kblk, kme/4)`. Shader slots are `4*nsel_actual` (invalid entries included,
  even when `key ≥ kme`) plus the exact window `p0-kme`. The bound above therefore covers every
  slot; `EXQW=0` uses `nsel ≤ min(kblk, p0/4)` (the whole row's block count).
- SWA: the shader's key range is exactly `[key0, p0)`, `key0 = max(0, p0-1023)`.
- `p0 = 300`: `kme = 0`, `ncand = 0` → `nch_qsa = ceil(300/256) = 2`; `nch_swa = 2`.
  Grid becomes `3×8×2` (QSA, RWG=4) or `3×8×8` (SWA, RWG=1) instead of 21×8 and 5×8.
- Full depth: `dt[8]=NCTX+1` as before; `dt[12]=5` as before when `p0 ≥ 1024`.

The `part` allocation already uses `(nctx+1)*8*24*130`; the helper fix adds one chunk at the
kblk/qw boundary (`~97.5 KiB`), no layout change.

### 1.2 Shader: `c == nctx` is the intra chunk

`dfly2kv_attn.comp`:

```glsl
layout(constant_id = 19) const uint RWG = 1u;   // 1 (SWA) or 4 (QSA); grid.z = DF_BS/RWG

uint nctx = min(GU32(p.ctl).v[MODE == 0u ? 6u : 5u], NCTX);
if (g >= DF_KVH || c > nctx) return;
bool intra = c == nctx;
```

Everything else keyed by `c` already uses `c*KMAX` and `intra`; only the two literals
`c > NCTX` / `c == NCTX` change. Remove the header claim "grid.x is always NCTX+1".

### 1.3 `dfly2kv_merge.comp`: one-line semantic fix

```glsl
uint nch = GU32(p.dtick).v[MODE == 0u ? DF_DT_SWA : DF_DT_FULL];   // == grid.x
nch = nch > 0u ? min(nch - 1u, NCTX) : 0u;                          // context chunks
for (uint c = 0u; c <= nch; ++c) { ... }                            // 0..nch-1 ctx, nch intra
```

Bit-identity proof: the chunks removed from the fold were written by `nk = 0` workgroups,
i.e. `m=-1e30, l=0, acc=0`. The merge fold with `m=-1e30` gives `e2 = 0`, so
`acc = acc*e1 + 0*0`, `L = L*e1`; with `M` finite `e1 = exp(0) = 1` exactly, and at the start
both are 0. `M`/`L`/`acc` are unchanged bit-for-bit. The intra partial moves from index `NCTX`
to `nch`, but is folded after the same non-empty context chunks in the same order.

### 1.4 Grid split: 3 accumulators per WG, not 24

`NP = 3*RWG` query pairs per WG. Grid `(nch+1, 8 kvh, 8/RWG rows)`. Workgroup
`(c, g, rq)` owns draft rows `row0 = rq*RWG .. row0+RWG-1` and writes exactly the same
`part[((c*8+g)*24 + pp)*130]` slots as today.

Changes:

```glsl
shared vec4  QS[3u*RWG][32];
shared float S [3u*RWG][256];
shared float RED[3u*RWG][8];
shared float VO[3u*RWG][DF_DH];
shared uint  NSEL;

// Q staging: 3*RWG*32 vec4s (96*RWG), one strided pass
for (uint u = t; u < 3u*RWG*32u; u += 256u) {
    uint pp = u >> 5u, qi = u & 31u;
    uint row = row0 + pp / 3u, jh = pp % 3u;
    QS[pp][qi] = V4(p.q + (uint64_t(row)*DF_QH + 3u*g + jh)*DF_DH*4ul
                          + uint64_t(qi)*16ul).v[0];
}
```

- ROT/QWHT loop bound `3*RWG`; same per-pair code, same lane partition.
- phase 1: `float dv[3*RWG], mloc[3*RWG]`; the K row is decoded once per key per WG and dotted
  with this WG's `3*RWG` pairs. Score/visibility/bias code unchanged with `row = row0 + pp/3`.
- phase 2: `for (pp = sg; pp < 3*RWG; pp += nsg)`; `RED` fold over `gl_NumSubgroups`.
- phase 3: `float a[3*RWG]`; V row still read once per key per WG, used for `3*RWG` pairs; per-dim
  `u` order unchanged. Intra path and ROT/WHT path unchanged except array bounds and
  `dst = part + ((c*8+g)*24 + row0*3)*130*4`.
- `sealed` (QSA) hoisted out of the key loop: `GU32(p.sealed).v[res*8+LAYER_IDX]`.

Bit-identity: each `pp` pair's score and V accumulation executes the identical statement
sequence over the identical key order; WGs only partition the disjoint `pp` set. No cross-WG
reduction exists.

Cost/occupancy (static estimate; `[INFERENCE]` until `RADV_DEBUG=shaderstats`):

| mode | RWG | LDS true | allocated | WG/CU | live acc | K/V re-read |
|---|---:|---:|---:|---:|---:|---|
| SWA | 1 | 6,240 B | 7,168 B | 4 (wave-slot cap) | 3 | K 8×, V 8× (the 8.1 MiB ring cell pair fits in 128 MB Infinity Cache) |
| QSA | 4 | 24,960 B | 25,600 B | 2 | 12 | K decode 2× (KVarN tiles), V 2× |

SWA K/V are f16 (256 B per head per plane = 4 KiB/key across 8 kv heads); the 8× re-read is L2 traffic, not DRAM. QSA KVarN decoding is
the expensive part, hence RWG=4 there: 2× decode instead of 8×, still 2 WGs/CU. Both pipelines
already have separate pipes in `record_dfly2kv` (`attn_spec(0,…)` / `attn_spec(1,…)`), so this is
a per-pipe specialization, not a runtime branch.

At `p0=300` the dispatch becomes `3×8×8 = 192` WGs (SWA) and `3×8×2 = 48` (QSA). QSA at very
small `p0` remains underfilled; the work is also tiny there, and `p0 > QW` immediately gives
`nch ≥ 5`.

### 1.5 Exact micro-opts inside the new WGs

1. **SWA ring geometry hoisted** (MODE 0). Replace `swa_data`/`swa_scale` (which build a `Cache`
   and call `cache_loc` twice per `kv_row8`):

   ```glsl
   uint64_t pair  = p.rings + (uint64_t(res)*NSW + LAYER_IDX)*bat_pair_bytes(RING);
   uint64_t kpl   = pair;
   uint64_t vpl   = pair + bat_plane_bytes(RING, 0u);
   uint idx0      = key0 % RING;              // once per WG
   // per key: idx = idx0 + local_slot; if (idx >= RING) idx -= RING;  (nk <= 256 < RING)
   uint64_t krow  = kpl + (uint64_t(g)*RING + idx)*uint64_t(kv_cell(KVB));
   uint64_t ksc   = kpl + uint64_t(RING)*8u*kv_cell(KVB) + (uint64_t(g)*RING + idx)*uint64_t(kv_sb(KVB));
   ```

   `kv_row8(KVB,krow,ksc,l,v)` is then the same load/dequant as before (same address, same
   formula). For `KVB==7` the compiler dead-strips the scale load and the whole body is one
   `U4(krow + l*16)` + `f16_unpack8`, identical to `kv_row8`'s fmt-7 arm.

2. **Phase-3 V read** for MODE 0: `f16_at(vpl + (g*RING+idx)*256 + 2*d)` when `VVB==7`.
   Identical bytes to `swa_vdim`'s `kv_row8(VVB,…)[d&7]`, one 2-B load instead of a 16-B load +
   8-element unpack, and no `cache_loc`. Generic formats keep `kv_row8` with the hoisted
   `krow/ksc`.

3. Do **not** stage `S` in f16 and do **not** use `kv_row32` to change the dot grouping: both
   alter the score bits. The 256-key `S[·][256]` array is the price of bit-identity.

### 1.6 `attn_spec` / asserts

`attn_spec` grows from 19 to 20 entries (`[19] = RWG`): SWA passes `RWG_SWA`, QSA `RWG_QSA`.
Push layout unchanged (ctl already carries `nctx`). `NCTX` stays the per-pipe maximum for the
`part` bounds; the live `nctx` comes from ctl.

---

## 2. `dfly2kv_corr.comp` MODE 2

### 2.1 What is and is not bit-identical

- **Rejected: key-split / 4-subgroup parallel reduction over `nc`.** The per-dim result is
  `((p0*v0 + p1*v1) + p2*v2) + …` with `p_u = PR[u]/z` and `d.ctx` is fed straight to
  `corr.attn_o`; splitting `nc` into contiguous ranges and adding partials changes the
  association. `wg_sum` over 4 subgroup partials has the same problem. This buys occupancy
  (96 WGs) but breaks the stream contract; keep it only behind an explicit
  `CHERRY_DFLY2KV_ULP=1` experiment, never as the default.
- **Accepted: split by output dim.** Each output dim is an independent ascending-`u` sum.
  Four WGs per head, each owning 32 dims, reproduce the exact per-dim result. Scores/softmax
  are recomputed redundantly (bit-identical) but duplicated 4×; this is the *only* way to reach
  96 WGs in one dispatch while staying bit-exact.

### 2.2 Primary changes (do these first; they are the actual win)

Add `layout(constant_id = 7) const uint DSPLIT = 1u;` (1 or 4). `cspec` grows to 11 words with
`s[7] = DSPLIT`. Grid: `DSPLIT==1 → (24,1,1)`, `DSPLIT==4 → (4,24,1)`.

```glsl
uint h  = DSPLIT == 1u ? gl_WorkGroupID.x : gl_WorkGroupID.y;
uint dq = DSPLIT == 1u ? 0u : gl_WorkGroupID.x;
if (h >= DF_QH) return;
const uint DW  = DF_DH / DSPLIT;      // 128 or 32
const uint DLO = dq * DW, DHI = DLO + DW;
uint g = h / 3u;
```

**(a) Hoist ring geometry once per WG** (replaces 2 `cache_loc` per `ring_k8`/`ring_vdim`):

```glsl
uint64_t pair = ad(A_RINGS) + (uint64_t(res)*NSW + LAYER_IDX)*bat_pair_bytes(RING);
uint64_t kpl  = pair;
uint64_t vpl  = pair + bat_plane_bytes(RING, 0u);
uint idx0     = cstart % RING;
```

**(b) f16 fast path (`KVB==7` / `VVB==7` are spec constants, so each branch dead-strips).**

Score loop (lines 201-218) becomes, per key `u < nc`, with
`idx = idx0+u; if (idx >= RING) idx -= RING;`:

```glsl
if (KVB == 7u) {
    uint64_t kc = kpl + (uint64_t(g)*RING + idx)*256ul;
    [[unroll]] for (uint l = 0u; l < 16u; ++l) {
        float vv[8];
        f16_unpack8(U4(kc + uint64_t(l)*16ul).v[0], vv);
        /* identical two vec4 dots as today */
    }
} else {
    uint64_t kd = bat_data (kpl, RING, 0u, g, idx);
    uint64_t ks = bat_scale(kpl, RING, 0u, g, idx);
    [[unroll]] for (uint l = 0u; l < 16u; ++l) { float vv[8]; kv_row8(KVB,kd,ks,l,vv); /* same dots */ }
}
```

This is the same `data + l*16` load and the same `f16_unpack8`/`kv_row8` body as
`ring_k8`; only the repeated `Cache`/`cache_loc` computation disappears.

**(c) Hoist `PR[u]/z` out of the per-dim loop.** After `z = wg_sum(es); barrier();`:

```glsl
for (uint u = t; u < nc; u += 256u) PR[u] = z > 0.0 ? PR[u] / z : 0.0;
barrier();
```

Then phase 3 uses `PR[u] * vv`. The division is the identical f32 operation, stored/reloaded as
f32 once instead of recomputed by 128 threads per head. (`1/z` would change rounding — do not.)

**(d) Phase 3, f16 path, 2-B loads, order-preserving prefetch.** Replace lines 230-238 with:

```glsl
for (uint d = DLO + t; d < DHI; d += 256u) {
    float acc = 0.0;
    if (VVB == 7u) {
        uint64_t vb = vpl + uint64_t(g)*RING*256ul + 2ul*uint64_t(d);
        uint idx = idx0;
        for (uint u = 0u; u < nc; ++u) {
            float vv = f16_at(vb + uint64_t(idx)*256ul);
            acc += PR[u] * vv;
            idx = (idx + 1u == RING) ? 0u : idx + 1u;
        }
    } else {
        uint l = d >> 3u, e = d & 7u;
        uint idx = idx0;
        for (uint u = 0u; u < nc; ++u) {
            float vv[8];
            kv_row8(VVB, bat_data(vpl,RING,1u,g,idx), bat_scale(vpl,RING,1u,g,idx), l, vv);
            acc += PR[u] * vv[e];
            idx = (idx + 1u == RING) ? 0u : idx + 1u;
        }
    }
    stf(ad(A_CTX), uint64_t(h)*DF_DH + d, acc);
}
```

`f16_at(vpl + cell + 2*d)` is byte-identical to `kv_row8(VVB,…,d>>3,…)[d&7]` for fmt 7
(`f16_unpack8` element `e` lives at `data + e*2`). Manual unroll by 4 keys is safe if the
statements stay in `u, u+1, u+2, u+3` order: all four `U16` loads can issue first, then the four
`acc +=` statements execute in the original order.

Memory effect: today each key's 256-B V row is read as 128 × 16 B = 2 KiB (8× over-read) plus
256 `cache_loc` calls; the new path reads exactly 128 × 2 B = 256 B with one index increment.
The per-dim accumulator remains a single scalar chain, so the result is bit-identical.

**(e) Stage the clipped R in LDS instead of global round-trip.** `PR` is used for `rel_row`;
add `shared float RR[DF_DR]`:

```glsl
if (t < DF_DR) RR[t] = rv * rf;      // replaces stf(rbase, t, rv*rf)
barrier();
...
for (uint e = 0u; e < DF_DR; ++e) rr += RR[e] * F32(...);
```

The global `stf(rbase,…)` and the `stf(qbase,…)` at lines 178/184 have **no reader inside this
kernel and no later consumer**: `A_Q`/`A_R` are `d.qraw`/`d.rraw`, which the next slot's
`corr.attn_q_in`/`corr.attn_r_in` mmv overwrites before the next MODE 2
(`dspark.rs:1424-1425`); stage B reads `d.q`/`d.r`, not the raw buffers. The `r` store is only
used as the staging array for `rel_row`, which `RR` replaces. Remove both stores (or guard them
with `if (DSPLIT == 1u)`); re-run `rg 'qraw|rraw'` at implementation time because the stage-B
output wiring is being edited concurrently. This also removes the only cross-WG write conflict
in the DSPLIT=4 variant.

**(f) Phase-A rel row (optional, only if ACO proves identical codegen):** replace 4 independent
scalar dots with `precise vec4 acc; for e: acc += RR[e] * V4(relproj + e*DF_RE + d)`.
Each component still accumulates `e` ascending, but `precise` + FMA contraction must be checked
against the scalar body on the GPU; skip it if the bit-compare fails.

### 2.3 `DSPLIT=4`: 96 WGs without changing a single sum

- Grid `(4,24,1)`; WG `(dq,h)` owns dims `[32*dq, 32*dq+32)`.
- Q clip, rel row, scores, softmax `m/z`, block logits/gate recomputed identically in all four
  WGs (same 256-thread layout → same reduction order).
- Phase 3: `d = DLO + t`, only lanes `t < 32` iterate; each writes only its dims.
- Block read final store: `if (t >= DLO && t < DHI) stf(ctx, h*DH+t, ldf(ctx,…)+acc*ggate)`.
  (`prod`/`wg_sum` already run on all 256 lanes, so the uniform-barrier requirement is kept.)
- LDS ≈ `QS 512 + PR 4096 + RR 64 + wg_red 128 = 4.8 KiB` (5,120 B allocated) → 4 WGs/CU by
  wave slots. 96 WGs spread over 80 CUs (1.2 WGs/CU average), so every CU has work. The V phase
  now has 96×32 = 3072 active threads instead of 24×128.
- Cost: 4× the score/rel/softmax work. Based on the instruction counts after (b)/(c)/(d)
  (`[INFERENCE]`: V ≈ 3-4k cycles/head, score ≈ 0.8k), expected net ≈ 2× lower kernel latency;
  measure both `DSPLIT=1` and `DSPLIT=4` per machine. The CB is boot-stable either way.

If even more occupancy is ever wanted, only `DSPLIT=8` remains (192 WGs, 16 dims, 8× score) —
not recommended; the score duplication dominates.

### 2.4 What the 24-WG version costs today (for the LOG entry)

Per head, `nc≈1023`: 128 dim-threads × 1023 keys × (2 `cache_loc` + `kv_row8`) plus the same
number of `PR[u]/z` divisions. The f16 path reduces each iteration to one 2-B load, one
multiply-add and one index bump; the division moves to `nc` per head.

---

## 3. Exact edit map

| File | Symbol / line | Change |
|---|---|---|
| `engine/shaders/dfly2kv_attn.comp` | header, `main` 146-155 | `RWG` spec const; `nctx` from ctl word 5/6 clamped to `NCTX`; `intra = c==nctx`; grid.z row-quad |
| `dfly2kv_attn.comp` | 157-163 | Q staging `3*RWG*32` strided |
| `dfly2kv_attn.comp` | 165-187 | ROT loop bound `3*RWG` |
| `dfly2kv_attn.comp` | 213-256 | `mloc/dv` size `3*RWG`; hoist `sealed`; SWA ring planes + direct f16 K; `qsa_kdot(..., inout float dv[3*RWG])` and its inner `pp` loops |
| `dfly2kv_attn.comp` | 296-360 | `mm/a/VO` size `3*RWG`; part offset `row0*3`; direct f16 V |
| `dfly2kv_attn.comp` | shared decls | `QS/S/RED/VO` first dim `3u*RWG` |
| `dfly2kv_merge.comp` | 25-29 | `nch = word-1`, then `c <= nch` |
| `dfly2kv.glsl` | — | optional `ring_plane()` helper; `DFLY2KV_WIN` stays 1024 |
| `engine/src/dspark.rs` | 27-40 | `DFLY2KV_WIN`, `RWG_*`, `nch_*` helpers, `+31` in `dfly2kv_nctx_qsa` |
| `dspark.rs` | 1296-1314 | `attn_spec` word 19 = RWG; push length assert stays 104 |
| `dspark.rs` | 1602-1620 | update `nctx_qsa(512,1024)==13`; add `nch` cases |
| `engine/src/engine.rs` | 8066-8112 | exact `nch_qsa`/`nch_swa`, ctl[5]/[6], `dt[8..10]`/`dt[12..14]` incl. `grid.z=8/RWG` |
| `engine/shaders/dfly2kv_corr.comp` | 159-165 | `DSPLIT` const, `h/dq/DLO/DHI`, `g=h/3` |
| `dfly2kv_corr.comp` | 169-195 | drop q/r global stores; `RR` staging; rel loop reads `RR` |
| `dfly2kv_corr.comp` | 197-238 | hoist `kpl/vpl/idx0`; f16/generic K path; PW pass; f16 V path |
| `dfly2kv_corr.comp` | 254-261 | dim range `DLO..DHI` |
| `engine/src/dspark.rs` | 1428-1431 | `C. DFLY2KV_CORR_DSPLIT` (1 or 4) → `cspec[7]`, grid `(DSPLIT, 24, 1)` when 4 |

`cspec` currently zero-initialises 11 words; set `s[7]` and keep the `8-byte` push (no change).

---

## 4. Verification (must pass before the LOG entry claims anything)

1. **Compile/validate**: `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val` on
   the three shaders; `cargo test --release -p bespoke-cherry-inkling2 --lib`.
2. **Numeric oracle**: the existing `spec-check --widths 0,1,2,3,4,7` must remain bit-identical
   (not just same acceptance) at `p0 ∈ {0,1,255,256,300,1000,1024,1025,2048,8192}`.
   `p0 ∈ {1024,1025}` exercises `kme=0` vs `kme=(p0-QW)&~31` and the `+31` helper edge.
3. **QSA slack regression**: a config with `(4*kblk+qw) % 256 > 225` (e.g. `kblk=512,qw=1024`
   gives `3072 % 256 = 0`; pick `qw=1055` in a unit/CPU fixture) must still produce 13 chunks
   and read the newest window key; compare `part` against a scalar reference.
4. **EXQW=0**: `CHERRY_QSA_EXCLUDE_QW=0` must use the `4*kblk` bound (no shortcut) and still
   match the stream.
5. **Grid audit**: temporary debug-buffer write of `(nctx_qsa,nctx_swa,grid.z)` per round;
   assert `grid.x == nctx+1` and `grid.z == 8/RWG` for both modes.
6. **A/B**: paired decode `ms/step` and draft-only time for `DSPLIT ∈ {1,4}` and
   `RWG ∈ {1,4}` per mode. Report medians, warm-up, and CU occupancy from
   `RADV_DEBUG=shaderstats` (VGPR + LDS), not just wall time.
7. **Bit-compare device buffers**: dump `part` and `d.ctx` before/after the change for one
   fixed `(p0, model, prompt)` and `cmp` the raw bytes. This is the strongest check for the
   "same sum order" claims (especially the f16 2-B V path and the PW precompute).

---

## 5. Risks / non-goals

- **K re-read on the row split.** SWA: 8× f16 K bytes (L2-resident). QSA: 2× KVarN tile decode
  (ALU). If profiling shows QSA decode dominates even at RWG=4, the fallback is RWG=8 with
  `grid.z=1` (same as today's sharing) but with the 50-K B LDS footprint — accept 1 WG/CU. Do
  not try to recover it by sharing K through global/LDS across WGs; there is no cross-WG
  synchronisation in a single dispatch.
- **Do not** move intra to a fixed `NCTX` while shrinking the grid; merge would then have to
  read a chunk the dispatch never wrote.
- **Do not** compute `1/z` once, store scores in f16, or use `kv_row32` with a different dot
  grouping. Each changes the bits.
- **Do not** use key-split for corr under the bit-identity contract. If the owner ever relaxes
  it to stream-level acceptance, the 4-subgroup pattern from `attn3.comp` phase 3 (16 key
  groups × 8 dims, shuffle `16/32` + `acc2` LDS fold) is the reference implementation; it needs
  a new partial/reduction stage and an acceptance A/B, not a drop-in.
- The QSA `nctx` shortcut assumes the target's `sel[]` row is the one written at `pos = p0-1`
  and `EXQW`'s `ncand`; both are already load-bearing invariants of the current shader
  (`kme`, `key < kme` filter). Document this next to `dfly2kv_nch_qsa`.
