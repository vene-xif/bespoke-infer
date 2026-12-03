# Stage 20a4 — Block-32 integer KV decode hoist + KVarN gather in `attn_qsa`

Scope: `bespoke-infer/cores/cherry-inkling2-vulkan` only. Owner executes after `L-020a3` lands. This plan was
written read-only; no GPU, `cargo`, `git`, or repository writes were used to produce it.

Absolute paths below are relative to the repo root unless stated otherwise. Line numbers refer to the files as
audited on 2026-11-28 (`kv.glsl` 256 lines, `attn3.comp` 515, `attn_qsa.comp` 243, `engine.rs` 3809,
`selftest.rs` 1911); re-read the anchors before editing because `L-020a3` may shift them.

---

## 0. Audit findings that constrain the implementation (read before coding)

1. **`kv_dot` / `kv_axpy` do not exist.** `kv.glsl` contains only `bf_unpack8`, `kv_row8`, the KVarN helpers
   (`kvn_kaxes8`, `kvn_codes8`, `kvn_codes_q`, `kvn_unpack8`, `kvn_row8`) and `tail_row8`. The dot/axpy work is
   inlined at the `attn3.comp` / `attn_qsa.comp` call sites (`d0/d1/d2 += dot(a, QS[h][...])`). Part A therefore
   adds the hoisted primitive and rewrites those call sites; there is no existing helper to rename.
2. **`kv_row8` already loads `d` once per call, but its callers call it 16× per row.** Every 8-dim call reloads
   `f16_at(sc + (l>>2)*2)` (`kv.glsl:104,111,116,121,125,130`) even though only four distinct scales exist per
   128-dim row. The 4× win is **16 → 4 scale loads per row/key**. The per-element `x * d` multiply cannot be
   hoisted without changing rounding (`dot(codes, d*Q)` is a different FP order); keep it and describe the
   speedup as scale-load/scale-broadcast reduction, not a 4× reduction of all multiplies.
3. **`attn3.comp`'s no-tail fast paths are already hoisted** (`attn3.comp:218-219` loads `uvec2 ksc` → `vec4 ks`
   once per key; `KQ==1` applies `ks[i>>1]` over two 16-dim loads at 221-230, `KQ==2` applies `ks[l>>2]` at
   242-246). Do **not** restructure those paths in 20a4 — they are the fastest measured path. The hoist applies
   to the 16-iteration `kv_row8` loops at `attn3.comp:255-262`, `295-301`, `317-323` and their `attn_qsa.comp`
   twins at `132-142`.
4. **Alignment:** `kv_cell(1)=136`, `kv_cell(2)=104`, `kv_cell(3)=88`, `kv_cell(4/6)=72` — all are 8-byte, not
   16-byte, aligned. `U4` is declared `buffer_reference_align = 16` (`kv.glsl:26`), so use `U2` pairs (8 B) for
   batch/ring cells; keep `U4` only where the address is provably 16 B aligned (pool cells, `slot_off` 16 B).
5. **KVarN is already fully implemented in `attn3.comp`**: `sealed` from `U32(p.sealed)[seq*8+slot]`
   (`attn3.comp:115`), `VAD/VSC` mode 2 = KVarN tile (`stage_v`, `82-105`), K-side per-tile `QAK/QBS/QBSF` axis
   hoist (`164-201`, `267-289`), V-side `Cv/Av/Bv` algebraic hoist with `cvc/tacc/twb` (`427-488`), and the
   `kv_tail` bf16 fallback for `[sealed, base)` (`303-311`). Copy the *mechanics*, not the tile-index assumption
   (see §B.2).
6. **`attn_qsa.comp` cannot currently see KVarN at all.** `engine.rs:1794-1801` gates the QSA indexer append
   with `Kind::Full(i) if c.tail_cap == 0 && c.kvf.spec(v.kind)[0] < 12`; `engine.rs:1921` reuses `qsa_full` for
   the `attn_qsa` dispatch, so `qattn` stays 0 and the visit runs dense `attn3`. The shader header claim
   ("engine gates tail_cap == 0 and spec < 12") is accurate, but `run_cb`'s arming check (`engine.rs:2671-2700`)
   does **not** apply that gate: on a KVarN slot it still sets `qsa = true` and advances `qsa_frontier`
   (`2719-2730`) without ever appending indexer keys. With `--ram-kv`, `segment_cb` then allows a dense host-pool
   read (`engine.rs:2343-2345` checks only the `qsa` bool), i.e. O(depth²) PCIe traffic plus KVarN codes read as
   block format. **Fixing this arming/gating mismatch is part of 20a4; it is not optional.**
7. `attn_qsa.comp` `VSC` modes are only 0 (pool) and 3 (batch) (`178-195`, `206-210`); mode 1 (tail) and mode 2
   (KVarN) would be silently mis-decoded. `QS`/`S`/`VAD`/`VSC` arrays are 512 slots; `PART_BYTES = 64 MiB`
   (`engine.rs:118`), so `qattn = 7` for K=512 is far below `nch_max = 64MiB/(8*8*392*4) ≈ 669` — no partial
   overflow from the added tail keys.

---

## Part A — Block-32 integer KV decode hoist

### A.1 `kv.glsl`: split scale load from dequant, add `kv_row32`

Add after `kv_row8` (`kv.glsl:100-134`), and refactor `kv_row8` into a thin wrapper. Keep every arithmetic
expression byte-for-byte identical to the current body (`bitfieldExtract`, `int(...) - 32/-15/-7`, `IQ4NL`,
`* d`, `* d + mn`, `bf_unpack8`).

```glsl
// 16 B of low codes for dims 32b..32b+31; two 8-B loads keep every cell stride legal (see audit 4)
uvec4 kv_low4(uint64_t data, uint b) {
    uvec2 a = U2(data + 16ul * b).v[0];
    uvec2 c = U2(data + 16ul * b + 8ul).v[0];
    return uvec4(a, c);
}
// one 8-dim dequant; d (and mn for q4_1) supplied by the caller so it can be loaded once per 32 dims
// q8_0 additionally uses one aligned uvec2 load per 8 dims instead of two scalar U32 loads.
void kv_deq8(uint f, uint64_t data, uint l, uvec4 lo, uint hib, float d, float mn, out float v[8]) {
    // f==0: bf_unpack8(U4(data + l*16u).v[0], U4(data + l*16u + 8u).v[0], v); (d/mn unused)
    // f==1: uvec2 w = U2(data + l*8u).v[0]; v[e]=bfe(w.x,8e)*d; v[4+e]=bfe(w.y,8e)*d
    // f==2: low nibble from lo[l&3u]; high 2 bits from ((hib >> (16u*(l&1u))) & 0xFFFFu)
    // f==3: low nibble from lo[l&3u]; hb = hib >> (8u*(l&3u))   [hib = U32(data+64+4*b)]
    // f==4: low nibble from lo[l&3u]
    // f==5: low nibble from lo[l&3u]; * d + mn
    // f==6: IQ4NL[(lo[l&3u] >> (4u*e)) & 15u] * d
}
void kv_row8(uint f, uint64_t data, uint64_t sc, uint l, out float v[8]) {  // unchanged signature/callers
    uint b = l >> 2u;
    float d  = f == 0u ? 0.0 : f16_at(sc + 2ul * b);
    float mn = f == 5u ? f16_at(sc + 8ul + 2ul * b) : 0.0;
    uvec4 lo = f >= 2u && f <= 6u ? kv_low4(data, b) : uvec4(0u);
    uint hib = f == 2u ? uint(U16(data + 64ul + 2ul * l).v[0])
             : f == 3u ? U32(data + 64ul + 4ul * b).v[0] : 0u;
    kv_deq8(f, data, l, lo, hib, d, mn, v);
}
void kv_row32(uint f, uint64_t data, uint64_t sc, uint b, out float v[32]) {
    if (f == 0u) { for (uint j=0u;j<4u;++j) bf_unpack8(U4(data+(4u*b+j)*16u).v[0], U4(data+(4u*b+j)*16u+8u).v[0], /*v[8j..]*/); return; }
    float d  = f16_at(sc + 2ul * b);                 // ONE load per 32 dims
    float mn = f == 5u ? f16_at(sc + 8ul + 2ul * b) : 0.0;
    uvec4 lo = kv_low4(data, b);                     // ONE 16-B aggregate per 32 dims
    uint hib = f == 2u ? U32(data + 64ul + 8ul * b).v[0]
             : f == 3u ? U32(data + 64ul + 4ul * b).v[0] : 0u;
    for (uint j = 0u; j < 4u; ++j) {
        float t[8];
        kv_deq8(f, data, 4u * b + j, lo, hib, d, mn, t);
        for (uint e = 0u; e < 8u; ++e) v[8u * j + e] = t[e];
    }
}
```

For `f==2` keep the current two-level extraction exactly: `((lo4 & 15) | ((hi & 3) << 4)) - 32` for dims
`8l+0..3` and `((lo4 >> 16 ...) | ((hi >> 8 ...) & 3) << 4) - 32` for `8l+4..7`; derive `hi` from the
preloaded `uvec2` half at `hib` using `16u*(l&1u)`. For `f==1` do not use `kv_low4`: the 32 int8 codes are at
`data + 32*b`, i.e. four `uvec2` loads at `data + 8u*l` (8 B aligned in pool **and** batch cells). Do not widen
those to `U4` on batch cells.

### A.2 `attn3.comp`: replace the three 16-iteration generic loops

At `attn3.comp:255-262` (no-tail generic), `295-301` (tail/pool generic), `317-323` (batch generic), replace

```glsl
for (uint l = 0u; l < 16u; ++l) { float v[8]; kv_row8(KQ or KVB, kd, ksc, l, v); ... }
```

with

```glsl
for (uint b = 0u; b < 4u; ++b) {
    float v[32];
    kv_row32(fmt, kd, ksc, b, v);
    for (uint j = 0u; j < 4u; ++j) {
        uint l = 4u * b + j;
        vec4 a = vec4(v[8u*j], v[8u*j+1u], v[8u*j+2u], v[8u*j+3u]);
        vec4 c = vec4(v[8u*j+4u], v[8u*j+5u], v[8u*j+6u], v[8u*j+7u]);
        d0 += dot(a, QS[0][2u*l]) + dot(c, QS[0][2u*l+1u]);
        d1 += dot(a, QS[1][2u*l]) + dot(c, QS[1][2u*l+1u]);
        d2 += dot(a, QS[2][2u*l]) + dot(c, QS[2][2u*l+1u]);
    }
}
```

`fmt` is `KQ` at 255/295 and `KVB` at 317. Accumulation order is unchanged (increasing `l`, same two
`dot(vec4)` terms), so results are bit-identical. Leave `attn3.comp:220-251` (`KQ==1/2` fast paths) untouched.

**Do not apply the 32-dim hoist to phase 3 (V) or the `nk <= 64` short chunk.** The V thread owns dims `8l..8l+7`
for every key (`attn3.comp:374`, `423`); giving it 32 dims would cut the group from 16 threads to 4 and lose more
occupancy than the scale loads save. `kv_row8` stays as the V-side wrapper.

### A.3 Bit-exact gate ( selftest )

`selftest.rs` already has the CPU oracle (`quant_cell`/`dequant_cell`, `kv_check` at `1649-1774`, `attn_case`
fixtures with `attn2`/`attn3`/`attn_pf` per format and `tail_cap 0/512`). Add before the `kv_check` loop:

- a small `kv_deq_test.comp` debug pipeline: for each `f in 1..6`, 3 rows × 8 kvh, thread `(l)` writes both
  `kv_row8(f,kd,ksc,l,v)` (16 calls) and `kv_row32(f,kd,ksc,l>>2,v32)` slices into two f32 buffers;
  assert `to_bits()` equality of all 128 floats per row. This tests the wrapper and the hoist on identical bytes,
  including the `q4_1` min scale and `q6_0` split high-bit planes.
- keep `selftest --filter kv` at 0 FAIL (`kvq` bytes, `attn2`/`attn3` at both `tail_cap`, `attn_pf`,
  `kv_commit`, `kvarn` 12/14/15/16/18, verify-shape). Report `maxabs` and bit-mismatch counts, not just "ok".

Acceptance: 0 bit mismatches for all six block formats; `maxabs 0.0`; existing `kv_check` 0 FAIL.

---

## Part B — KVarN gather in `attn_qsa.comp`, `--qsa --ram-kv` compatibility

### B.1 Engine gating/arming (do this first; otherwise the shader change is unreachable)

`engine.rs:1794-1801` — replace the gate with a shared predicate (add next to `kvarn_pool()` at `3275-3278`):

```rust
pub fn qsa_slot_ok(&self, res: usize) -> bool {
    let c = &self.card;
    let f = c.kvf.spec(bespoke_cherry_inkling2::kv::Kind::Full(res))[0];
    f < 12 || c.kvf.kvarn()          // block formats only with no bf16 tail; KVarN always has one
}
```

- `qsa_full`: `Kind::Full(i) if self.qsa_slot_ok(i) => Some(i)` (keep `!pf` gate at the `attn_qsa` dispatch;
  prefill stays dense and keeps the existing `attn_pf` KVarN chunk split at `engine.rs:2005-2015`).
- `run_cb` arming (`2671-2700`): require `self.qsa_slot_ok(res)` for every run in addition to the current
  frontier/contiguity checks. This removes the "frontier advances with no indexer append" hole (audit 6).
- Add a boot guard in `Card::new` next to `engine.rs:986`:
  `ensure!(!ram_kv || !c.kvf.kvarn() || <this stage's KVarN-QSA support is compiled in>, "CHERRY_RAM_KV with a KVarN recipe needs the 20a4 attn_qsa KVarN path")`.
  Implement it as a check of the new capability (e.g. a `const QSA_KVN: bool = true` in `engine.rs`), so a
  partial backport cannot silently fall back to dense PCIe reads after `segment_cb`'s `!qsa` bail was bypassed.
- `qsa_k/qsa_score/qsa_sel` need no change: they read `nrm[1]` and the indexer's own `kc/w` in VRAM, never the
  KV pool; appending across a KVarN slot is safe. Keep `CHERRY_QSA_KB` semantics.

### B.2 `attn_qsa.comp` push constants and helpers

Replace the `P` block (`attn_qsa.comp:21-26`) with the attn3-compatible layout (order matters — update
`engine.rs:2021-2039` in the same edit):

```glsl
layout(push_constant, scalar) uniform P {
    uint64_t q, tab, bkv, base, part, tick, tail, page_bytes, slot_off, sealed, sel;
    uint nmax, slot, nsw, ring, nblk, kstride, nch;
    uint extent, tail_cap, tslot, tres;
    float scale;
} p;
```

Engine push (`engine.rs:2021-2039`), matching `attn2`/`attn3` (`engine.rs:1952-1967`):

```rust
.p(b.q.addr).p(b.tab.addr).p(b.bkv.addr).p(base).p(b.part.addr).p(k.tick)
.p(c.tail.addr).p(c.page_bytes as u64).p(so).p(c.sealed.addr).p(qsel)
.u(NMAX as u32).u(slot).u(40).u(RING as u32)
.u(qcap.0).u(qcap.1).u(qattn).u(hp.extent as u32)
.u(c.tail_cap as u32)
.u(if ts == usize::MAX { 0 } else { ts as u32 })
.u((c.kvf.ntslots() * 2 * c.tail_cap * 2048) as u32)
.f(1.0 / (hp.hd as f32).sqrt());
```

Add to the shader (copy from `attn3.comp:77-80`, `kv.glsl:82-87`):

```glsl
uint64_t tail_row(uint res, uint kv, uint kvh, uint key) { /* identical to attn3.comp:79 */ }
uint64_t qsa_key(uint gs, uint n_sel, uint kme, uint64_t selb) { // single source of truth for both phases
    return gs < 4u * n_sel ? 4u * uint(I32(selb + uint64_t(gs >> 2u) * 4ul).v[0]) + (gs & 3u)
                           : kme + (gs - 4u * n_sel);
}
```

Compute once in `main()`: `uint seq = row_seq(p.tick, r);` and
`uint sealed = kvn_fmt(KQ) ? U32(p.sealed).v[seq * 8u + p.slot] : base;` (identical to `attn3.comp:115`).
Use `qsa_key(gs, n_sel, kme, selb)` at `attn_qsa.comp:80` and `:181` — this is the only change to the
selection algorithm; the `valid = key < kme` de-dup at `:81` stays correct because the exact window covers every
key at/past `kme`, including any unsealed tail rows (the seal frontier is held back by `seal_lag`, but the window
is `QW = 1024` and the tail hold-back is clamped to `tail_cap - 640`, so no selected sealed key is lost).

### B.3 Phase 1 (K/read + scores): source routing

In the `if (valid)` score block (`attn_qsa.comp:87-149`), replace the single `key < base` split with an
attn3-style three-way split:

- `key < sealed && kvn_fmt(KQ)`: `uint64_t tl = kvn_tile(cc, pt, 0u, key, g); uint crow = key & 127u;`
  For each `l = 0..15`, call `kvn_row8(KQ, tl, crow, l, true, v)` (portable per-key loader from `kv.glsl:233`),
  then the same three `dot(vec4, QS[h][2*l]) + dot(vec4, QS[h][2*l+1])` accumulation. `kvn_row8` loads the
  tile's `Ak/Bk/Ck` once per 8-dim group and reuses it across the three query heads — that is the hoist QSA can
  use. **Do not copy attn3's `QAK/QBS` per-tile LDS staging**: it indexes tiles by `k0 + 256u*u + 128u*h`,
  which is meaningless for a scattered `sel[]` gather; a tile cache would need a different (direct-mapped) design
  and is deferred until measured.
- `key < sealed` and block format: unchanged (`cache_loc`, `kv_row8`/fast paths at `97-143`).
- `sealed <= key < base`: `tail_row8(tail_row(seq, 0u, g, key), l, v)` for all `l`, then the same dots
  (bf16 exact, matches `attn3.comp:303-311`).
- `key >= base`: unchanged batch-plane path (`kv_fmt_bb(0u)`).

### B.4 V staging + phase 3

At `attn_qsa.comp:178-195`, replace the `VSC` staging with four modes (mirror `attn3.comp:82-105`), using
`qsa_key(gs, n_sel, kme, selb)`:

```glsl
if (key < sealed) {
    if (kvn_fmt(VQ)) { VAD[j] = kvn_tile(cc, pt, 1u, key, g); VSC[j] = 2u << 30; }
    else { uint64_t d = bat_data_f(vpl, cap, VQ, g, idx); VAD[j] = d;
           VSC[j] = uint(bat_scale_f(vpl, cap, VQ, g, idx) - d); }   // mode 0
} else if (key < base) {
    VAD[j] = tail_row(seq, 1u, g, key); VSC[j] = 1u << 30;
} else {
    ... VSC[j] = 3u << 30 | <scale delta>;                            // unchanged
}
```

In the phase-3 loop (`attn_qsa.comp:202-217`), recompute `key = qsa_key(j, n_sel, kme, selb)` and decode:

```glsl
if (mode == 0u)      kv_row8(VQ, vd, vd + (VSC[j] & 0x3FFFFFFFu), l, vf);
else if (mode == 1u) tail_row8(vd, l, vf);
else if (mode == 2u) kvn_row8(VQ, vd, key & 127u, l, false, vf);
else                 kv_row8(kv_fmt_bb(1u), vd, vd + (VSC[j] & 0x3FFFFFFFu), l, vf);
```

`attn_qsa_merge` and the 392-float partial layout are unchanged. `QW = 1024`, `KMAX = 512`, `qattn` formula
(`engine.rs:1939`) and the split count stay unchanged; the tail keys live inside the existing 1056-key window
term, and `PART_BYTES` has >90× headroom (audit 7).

**Host RAM mode:** `Cache.base` is a plain UVA host address (`engine.rs:985-997`, `pool_base()` at `1028-1037`);
no extra addressing code is needed. Keep all pool/KVarN loads at 8-B granularity (`U2`/`U32`) on the host pool;
the tail ring and batch planes remain in VRAM. Do not add a second cache path for `ram_kv` — that was L-017b's
original gather plan and is superseded by direct masked reads.

### B.5 New verification gates

1. **selftest (new, since `selftest.rs` has zero QSA cases today):** add a `qsa_case` fixture alongside `attn_case`
   (`selftest.rs:1079-1250`): `mk_fix(kf,vf,0,0,slot,seed)` for `(1,1),(2,2),(3,3),(4,4),(14,14),(16,16)` with
   `tail_cap ∈ {0,512}`, a deterministic `sel[]` covering all blocks plus a sparse subset, dispatch
   `attn_qsa` + `attn_qsa_merge` with the new push layout, and compare all partials and final logits to the CPU
   reference on the same bytes. Require 0 mismatches and `maxabs <= 1e-6` for the block/KVarN/tail/batch mixed
   sources. For the host-path shape, place the pool slice with `Place::Host` and run the same fixture (address
   translation only; bytes and reference unchanged).
2. **`sparse-probe` parity:** `CHERRY_KV=<recipe> $BIN --qsa $QSA sparse-probe <TOKENS> --prompt <p> --steps 16
   --modes dense,qsa --out /tmp/qsa20a4` and compare `<out>.dense.logits.f32` / `.qsa.logits.f32` bit-for-bit
   with `CHERRY_QSA_K >= nblk` (all-selected ⇒ must be identical), then report KL/top-1 for the trained K=512.
3. **`bench-ram`:** add the `bench-depth`-style KVarN pre-seal (`main.rs:296-303`) to `Cmd::BenchRam`
   (`main.rs:895-915`): after `qsa_ram_evict(0, pages)` and `qsa_advance(0, depth)`, set
   `c.sealed` for slot 0 to `((depth - seal_lag)/128*128)` via a new `Engine::preseal_for_bench(res, depth)`
   helper; otherwise `--ram-kv` KVarN reads zeros and never exercises the seal frontier.
4. **Speed table:** fill with paired medians (16 decode steps, `--steps 16` / bench-ram `--steps 24 --warm 4`),
   recording ms/step, aggregate tok/s, KV pages and KL/top-1 vs bf16. VRAM rows use `bench-depth --depths
   32768,131072 --seqs 1`; host rows use `bench-ram 32768` / `bench-ram 131072` with `--qsa ... --ram-kv`.

   | recipe (KV pool) | 32k ms/step | 131k ms/step | pages | KL / top-1 | Δ vs q8_0 @131k |
   |---|---:|---:|---:|---:|---:|
   | `q8_0` (VRAM) | | | | | baseline |
   | `q6_0` (VRAM) | | | | | |
   | `balanced` (VRAM) | | | | | |
   | `kvarn4` (VRAM) | | | | | |
   | `kvarn5` (VRAM) | | | | | |
   | `kvarn6` (VRAM) | | | | | |
   | `kvarn8` (VRAM) | | | | | |
   | `kvarn4` + `--qsa --ram-kv` | | | | | |
   | `kvarn6` + `--qsa --ram-kv` | | | | | |

   Accept: all KVarN rows within 10 % of their L-020a3 VRAM numbers, host rows within 15 % of the L-017b QSA
   host row, no device loss, no `segfault`, selftest 0 FAIL. Record the filled table and the arming fix in
   `engine/LOG.md` under `L-020a4`.

### B.6 Risks / explicit non-goals

- QSA indexer stream arming is sticky-disarmed on cold attach/fork/unpark (`engine.rs:2684-2695`, plan
  `inkling2-qsa-ram-kv.md:137-152`). In `--ram-kv` a disarmed batch becomes dense and `segment_cb` refuses it;
  Stage 21 must treat e2e fork/concurrency checks as a gate on this behavior (see that plan).
- Speculation stays refused on KVarN pools (`serve.rs:233-235`); do not lift that guard here.
- No per-tile LDS `QAK/QBS` gather cache, no rewrite of `qsa_sel`, no change to `attn_qsa_merge`, no new CLI flag.
- No kernel work outside `kv.glsl`, `attn3.comp`, `attn_qsa.comp`, `engine.rs`, `main.rs` (`bench-ram` pre-seal),
  `selftest.rs`, and the LOG.

---

## Execution order (owner)

1. Part A.1 → A.2 → A.3; run `selftest --filter kv` (GPU) before touching Part B.
2. Part B.1 (gating/arming/boot guard) — verify a KVarN + `--ram-kv` boot cannot reach dense host reads.
3. Part B.2 → B.3 → B.4 → B.5.
4. Fill the speed table, update `engine/LOG.md` and `docs/WORKPLAN.md` LOG row, no other docs.
