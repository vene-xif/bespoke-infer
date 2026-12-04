# Cherry Inkling2 QSA — Deep-Context Quality Levers (Engineering & A/B Plan)

*2026-11-30 · Core `bespoke-infer/cores/cherry-inkling2-vulkan` · QSAT v3t artifact
(`inkling2-qsa-indexer-v3t.bin`, sha256 `07decb26…`) · Baseline: current HEAD + `bespoke-infer/cores/cherry-inkling2-vulkan/plans/cherry-inkling2-qsa-workplan.md` (post-`9b8e84e`)*

Read-only plan. Nothing here is landed; every patch site is exact and unit-testable.

---

## 0. Ground truth (verified against the tree, not inferred)

| Fact | Evidence |
|---|---|
| `sel` is one flat buffer, stride `cfg.kblk`, rows `[row][slot]` | `qsa.rs:131`; `engine.rs:3170,5282` |
| `attn_qsa` uses **one** push field (`kstride`) as *both* row stride and selection cap | `attn_qsa.comp:76,78,101`; `engine.rs:3293-3319` |
| `qsa_sel` uses `p.k` as *both* stride and budget; it pads `-1` only up to `K` | `qsa_sel.comp:29,59-63,215` |
| `qsa_union` uses `p.k` as *both* stride and gather count | `qsa_union.comp:39-42`; `engine.rs:3183` |
| QW is a preprocessor `#define 1024u` in 4 shaders, no spec constant | `qsa_score.comp:36`, `qsa_sel.comp:35`, `attn_qsa.comp:36`, `attn_qsa_u.comp:17` |
| `attn_qsa_merge` has no QW constant, but it **hard-codes the window chunk count** as `uhead.nu + 3` | `attn_qsa_merge.comp:20` |
| Union window = fixed **3** chunks ("+3") | `engine.rs:468-470`, `engine.rs:3324-3326` |
| Union path disabled above K=1024 | `engine.rs:4585` |
| `attn_qsa_merge` LDS cap = 1024 split columns | `attn_qsa_merge.comp:11-12,18-22` |
| `qsa_union` LDS bitmap = 4×2048 words = 65,536 blocks (= 262,144 tok); that is `QSA_MAX_CTX` | `qsa_union.comp:18,25,50`; `engine.rs:455-456` |
| Union entry cap = `4*k+64` | `qsa.rs:136`; `qsa_union.comp:24,85,91` |
| Decode baseline @131k, K=512, QW=1024: QSA 13.57 vs dense 13.91 ms/step; host pool +0.8 ms (was +2.3 pre-roofline) | `inkling2-qsa-ram-kv.md:1844, §3, §3.2` |
| `cache_bytes` over-counts `uhead` by 8× (line 151 vs alloc at 137) | `qsa.rs:137,151` |

Implication: **no** kernel accepts a per-layer budget or a runtime window. `qsa_score`, `qsa_sel`,
`attn_qsa`, `attn_qsa_u` each need a QW spec constant; `attn_qsa_merge` needs no QW but **does** need
the window chunk count as a push word — its `uhead.nu + 3` is the second hard-coded copy of "3"
(`qsa_union_cap` is the first). Missing it silently drops the newest window chunks. The edits below
are the minimum.

### 0.1 Reference quality (what the levers buy)

`rem@K` = fraction of remote teacher mass recovered by the indexer, validation 8×16K, sink+local
excluded (model-card table; `inkling2-qsa-ram-kv.md:21-22` only carries the 61.9–84.3 range, the
exact per-slot rows are in the card, which is the same artifact):

| KV slot | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vl | 5 | 11 | 17 | 23 | 29 | 35 | 41 | 47 |
| `rem@128` | 38.18 | 61.89 | 55.75 | 64.07 | 55.95 | 64.66 | 55.49 | 43.90 |
| `rem@256` | 50.27 | 74.00 | 67.72 | 75.69 | 68.11 | 76.00 | 67.86 | 57.00 |
| `rem@444` | **61.89** | 83.06 | 77.46 | **84.21** | 77.86 | **84.30** | 77.85 | **68.70** |

Deficit `84.30 − rem@444` = `[22.41, 1.24, 6.84, 0.09, 6.44, 0.00, 6.45, 15.60]`.

---

## 1. Lever 1 — per-layer K budget (`CHERRY_QSA_K_PER_LAYER`)

### 1.1 Design decision

Spend selection slots where the distilled indexer is weakest (slots 0 → 61.9 %, 7 → 68.7 %) and
shrink where it is saturated (slots 3/5 → 84.2/84.3 %). Keep the **sel row stride uniform at
`Kmax = max(k_i)`** so buffers are one allocation and `attn_qsa` keeps a power-of-two-free walk;
per-layer budget is a second push word. The alternative (per-layer buffer offsets) is rejected:
it needs a stride table everywhere and buys nothing.

### 1.2 Profiles (blocks; sink+local are **inside** k_i; EXQW on ⇒ local=0, sink=4)

| Profile | k0 | k1 | k2 | k3 | k4 | k5 | k6 | k7 | Σ | avg | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0** current default | 512 | 512 | 512 | 512 | 512 | 512 | 512 | 512 | 4096 | 512 | 512 |
| **P1** low-latency weighted | 576 | 288 | 360 | 288 | 360 | 288 | 360 | 552 | 3072 | 384 | 576 |
| **P2** iso-budget weighted | 768 | 384 | 480 | 384 | 480 | 384 | 480 | 736 | 4096 | 512 | 768 |
| **P3** headroom | 1024 | 640 | 768 | 640 | 768 | 640 | 768 | 896 | 6144 | 768 | 1024 |

Monotone in deficit, capped at 1024 so the union path stays legal (`engine.rs:4585`). P2 is the
primary candidate: same total selection work as today, reallocated. P3 needs the QW/union math
from §2/§3 and is the "quality-first" arm. `Kmax` per profile is the sel stride.

Env form: `CHERRY_QSA_K_PER_LAYER='768,384,480,384,480,384,480,736'` (8 comma values, slot order =
vl 5,11,17,23,29,35,41,47).

### 1.3 Exact edits

**(a) `engine/src/qsa.rs`**

- `QsaCfg` (46-53): add `pub k: [u32; QSA_NFULL]`; keep `kblk` as *max* (sizing + all existing
  gates read it).
- `from_env` (170-183): after parsing `CHERRY_QSA_K` into `kdef`:
  ```
  let mut k = [kdef; QSA_NFULL];
  if let Ok(v) = std::env::var("CHERRY_QSA_K_PER_LAYER") {
      let xs: Vec<u32> = v.split(',').filter_map(|s| s.trim().parse::<u32>().ok()).collect();
      ensure!(xs.len() == QSA_NFULL, "CHERRY_QSA_K_PER_LAYER needs 8 comma integers, got {}: {v:?}", xs.len());
      k.copy_from_slice(&xs);
  }
  let kblk = *k.iter().max().unwrap();
  ```
  Validate per layer after `QsaCfg` is built: `ensure!((64..=2048).contains(&ki))` and
  `ensure!(ki > cfg.sink + cfg.local)` (union policy cap 2048; the non-union path is merge-safe to
  8,152 but is not exposed). Keep the existing `ensure!` on the resulting max.
- Boot log (`engine.rs:1557-1559`): print `k={:?}` and `kblk`.
- `Qsa::new` (105-140) unchanged *except* the `kblk > local+sink` check must become per-layer.
- `cache_bytes` (143-154): unchanged formula (sized by max). Optionally fix line 151 to
  `+ (8 + 4 * (4 * cfg.kblk as usize + 64)) * 4` (matches the real alloc at 137; today it
  over-counts 236 KiB at K=512).
- `qsa_sel_read` (`engine.rs:5282`) already uses `cfg.kblk` = stride: correct, no change.

**(b) `engine/src/engine.rs` (visit loop, one slot per dispatch so `k_i` is a local)**

At 3151-3160 compute `let ki = qs.cfg.k[ i as usize ];` (i = full-attention slot).

- 3170: `.u(qs.cfg.kblk)` → `.u(ki).u(qs.cfg.kblk)` (new push order: `nblk, k, kstride, slot, ncap`).
- 3174: `qcap = (qs.nblk, qs.cfg.kblk)` → `(qs.nblk, ki)`; add `let qstride = qs.cfg.kblk;`.
- 3177: `qsa_union_cap(qs.cfg.kblk)` → `qsa_union_cap(ki, qw)`.
- 3183: push `.u(qs.nblk).u(qs.cfg.kblk)` → `.u(qs.nblk).u(qs.cfg.kblk).u(ki)` (order: `nblk, kstride, nsel, slot, nrow`).
- 3199: `qattn = nch_cap;` unchanged.
- 3201: `(4 * qs.cfg.kblk.min(qs.nblk) + 1056 + 511) / 512` → `(4 * ki.min(qs.nblk) + qw + 31 + 511) / 512`.
- `qsa_push` (3293-3319): signature `(kstride, nsel, nch, uhead)`, insert `.u(nsel)` after
  `.u(kstride)`; `assert_eq!(push.0.len(), 152)`.
- 3325 (union window): `qsa_push(0, 0, qattn, qs_uhead)`.
- 3328 (per-row): `qsa_push(qstride, ki, qattn, 0u64)`.
- 3326: grid `(3, 8, k.n)` → `(wch, 8, k.n)` with `wch = (qw + 31).div_ceil(512)`.
- 4584-4586: `qsa_union_cap(qs.cfg.kblk)` → `qsa_union_cap(qs.cfg.kblk, qw)`; keep the
  `PART_BYTES` guard.
- 468-470: `fn qsa_union_cap(kblk: u32, qw: u32) -> usize { (4*kblk as usize + 64).div_ceil(QSA_UNION_UC) + (qw as usize + 31).div_ceil(512) }`.

**(c) `shaders/qsa_sel.comp`**

- Push struct (24-32): `uint nblk, k, kstride, slot, ncap;`.
- 59-60: `const uint K = p.k;` stays; `selb = p.sel + (…)*uint64_t(p.kstride)*4ul;`.
- 61-63 (all-candidates path): `for (k = t; k < p.kstride; k += 256) sel = (k < ncand && k < K) ? int(k) : -1;`
- 215 (pad): `for (k = s_pre + t; k < p.kstride; k += 256) I32(selb).v[k] = -1;`

**(d) `shaders/qsa_union.comp`**

- Push struct (4-13): `uint nblk, k, nsel, slot, nrow;`.
- 39-42: `total = p.nrow * p.nsel;` `r = i / p.nsel, j = i - r*p.nsel;`
  `selb = p.sel + (r*8 + p.slot) * uint64_t(p.k) * 4ul` (stride stays `p.k`).
- Push length assert 48 → 52 B; add `p.nsel == 0u` to the fail-closed guard at 25-26 (the gather
  divides by `p.nsel`).

**(e) `shaders/attn_qsa.comp`**

- Push struct (26-31): `uint nmax, slot, nsw, ring, nblk, kstride, nsel, nch;` (scale now at 136,
  `uhead` at 144, total 152).
- 76: `uint n_sel = min(nblk_g, p.nsel);`
- 101: `selb = p.sel + (r*8+slot) * uint64_t(p.kstride) * 4ul;`

**(f) `shaders/attn_qsa_u.comp`** — no change (reads `uhead`, not `sel`).

### 1.4 Invariants

- **I1** for every (row, slot i): `sel[0..k_i)` = defined ids or `-1` *inside* the first `k_i`;
  `sel[k_i..Kmax)` = `-1`. Violation = `qsa_union` unions stale blocks.
- **I2** `k_i ≥ sink + local + 1` and `k_i ≥ 64`.
- **I3** `n_sel = min(nblk_g, k_i)` and gather cover `4·n_sel + QW + 31 ≤ 512·qattn`.
- **I4** `sel` stride is `Kmax` in `qsa_sel`, `qsa_union`, `attn_qsa` — all three must be the
  same word (`qs.cfg.kblk`). A mismatch is silent garbage, so assert it in the engine debug path.

---

## 2. Lever 2 — configurable exact window `CHERRY_QSA_QW`

### 2.1 Current arithmetic

`kme = (pos + 1 − QW) & ~31` ⇒ window keys = `QW + ((pos+1−QW) & 31) ∈ [QW, QW+31]`.
`attn_qsa` walks `total = 4·n_sel + (pos+1−kme)`.

- non-union splits: `qattn = ceil((4·min(k_i, nblk) + QW + 31)/512)`; engine 3201 already does
  this with `1056 = 1024 + 32`.
- union path: `nch_cap = ceil((4k+64)/32) + 3`, where `3 = ceil((1024+31)/512)`. The window
  dispatch is hard-wired `(3, 8, rows)` (3326). For QW=2048 it becomes 5.

The +3 exists in **two** places, not one: `engine.rs:469` (`qsa_union_cap`) and
`attn_qsa_merge.comp:20` (`nc = uhead.nu + 3u`). Fixing only the former would silently drop the two
new tail window chunks from the softmax fold. `attn_qsa_merge` therefore needs a `wch` push word;
it needs no QW *constant*. Its other limit is `cm/ce[1024]` (see §3).

### 2.2 Exact edits

- `qsa_score.comp:36`, `qsa_sel.comp:35`: `#define QW 1024u` →
  `layout(constant_id = 2) const uint QW = 1024u;` (ids 0/1 are `QLAYER` / `EXQW`).
- `attn_qsa.comp:36`, `attn_qsa_u.comp:17`: → `layout(constant_id = 6) const uint QW = 1024u;`
  (ids 0..5 are `KQ,VQ,KVB,VVB,KMAX,NSUB`).
- `engine.rs:3166,3169`: `pipe("qsa_score", &[i, exq, qw])`, `pipe("qsa_sel", &[i, exq, qw])`.
- `engine.rs:3322`: `pipe("attn_qsa", &[sp[0], sp[1], sp[2], sp[3], 512, 4, qw])`.
- `engine.rs:3187`: `pipe("attn_qsa_u", &[sp[0], sp[1], sp[2], sp[3], 32, 4, qw])`.
- `attn_qsa_merge.comp:9`: push `{ uint64_t part, dst, tick, gate, uhead; uint nch, which, rot, wch; }`
  (52 → 56 B); line 20: `nc = GU32(p.uhead).v[1] + p.wch;`.
- `engine.rs:3354-3357`: append `.u(wch)` to the merge push (`assert 52 → 56`).
- `qw = qsa_qw()` in `qsa.rs`: `CHERRY_QSA_QW` parsed once, clamped `[512, 2048]`, default 1024;
  `ensure!(qw + 32 <= RING as u32)` (RING=2080) with a comment that RING is the SWA ring, not this
  window — the assert only keeps the two constants from drifting apart silently.
- Update the stale header comments (`qsa_score.comp:7-10`, `qsa_sel.comp:8-13,57`,
  `attn_qsa.comp:73-74,80` "nu..nu+2", `engine.rs:3143-3145`) to the parameterized form.

### 2.3 Chunk-count table (exact)

`WCH = ceil((QW+31)/512)`; `nu = ceil(U/32)`, `U ≤ 4k+64`.

| QW | WCH | union `nch_cap` @k=512 | agg `qattn` @k=512 | union @k=1024 | agg @k=1024 |
|---:|---:|---:|---:|---:|---:|
| 1024 | 3 | 69 | 7 | 133 | 11 |
| 2048 | 5 | 71 | 9 | 135 | 13 |

(`nch_cap = ceil((4k+64)/32)+WCH`; `qattn = ceil((4k+QW+31)/512)`.)

### 2.4 RAM-KV bandwidth cost (the reason QW is not free)

Phase-B host KV is **bf16 linear**: one key = 8 KV heads × 128 dims × 2 B for K **and** the same
for V = **4,096 B/key** (plan §2.1: 8 KiB per 4-key block per tensor). Keys read per step =
`4·k_i + (QW + ~15.5)`.

| config | keys/step | MB/step | ms @5.5 GB/s (old scatter) | ms @15.8 GB/s (L-017b effective) | ms @13 GB/s (staging) |
|---|---:|---:|---:|---:|---:|
| K=512, QW=1024 (today) | 3,088 | 12.65 | 2.30 (§3) | **0.80** (measured §3.2) | 0.97 |
| K=512, QW=2048 | 4,112 | 16.84 | 3.06 | 1.07 | 1.30 |
| K=1024, QW=1024 | 5,136 | 21.04 | 3.83 | 1.33 | 1.62 |
| K=1024, QW=2048 | 6,160 | 25.23 | 4.59 | 1.60 | 1.94 |
| K=2048, QW=2048 | 10,256 | 42.01 | 7.64 | 2.66 | 3.23 |

Both observed rates are quoted because the 2026-11-27 `+2.3 ms` and the 2026-11-27b `+0.8 ms` at
131k differ only in the chain version: same 12.65 MB, so 5.5 → 15.8 GB/s. Use the 15.8 column for
planning and the 5.5 column as the worst case.

Rule of thumb: **+1,024 window keys = +4.19 MB = +0.27 ms @15.8 GB/s (+0.76 ms worst case).**
QW=2048 costs exactly one extra (K=512) selection's worth of PCIe traffic. On the VRAM pool the
same key count costs a fraction of that (measured QSA < dense at 131k with 3,088 keys vs dense
131k keys).

`EXQW` already excludes window blocks from candidacy, so QW=2048 does **not** waste K slots — it
only increases exact reads and shrinks the candidate pool (`ncand = kme>>2`).

---

## 3. Lever 3 — K cap 1024 → 2048 (8,192 remote tokens)

### 3.1 Hard-limit audit (all checked, only two gates must move)

| Limit | Site | Value @k=2048 | Status |
|---|---|---|---|
| `sel` bytes | `qsa.rs:131` | `8·8·2048·4` = 512 KiB | fine |
| `uhead` entries | `qsa.rs:136`, `qsa_union.comp:24` | 8,256 | fine (`4k+64`) |
| `uhead` bytes | `qsa.rs:137` | 132,128 B | fine |
| union LDS bitmap | `qsa_union.comp:18` | 4×2048 words = 65,536 blocks ≥ 8,256 | fine |
| union bitmap vs ctx | `engine.rs:456` | 65,536 blocks = 262,144 tok | unchanged, fine |
| `nu` (indirect grid) | `qsa_union.comp:67,98` | 258 | fine |
| `attn_qsa_u` LDS | `attn_qsa_u.comp:20-27` | 28,928 B | fine (2 WG/CU) |
| `attn_qsa` LDS/`KMAX` | `attn_qsa.comp:33,38-43` | 512 keys/chunk, ~19 KiB | fine |
| merge `cm/ce` | `attn_qsa_merge.comp:11-12` | nch ≤ 263 (must include all WCH chunks) | fine; **hard cap nch=1024 ⇒ k ≤ 8,152 (union)** |
| `PART_BYTES` union | `engine.rs:4586` | 263·392·4·8·4 = 13.2 MB | fine |
| `PART_BYTES` agg (formula `engine.rs:3201`) | `b.part` 256 MiB | 21·392·4·8·8 = 2.1 MB | fine |
| union gate | `engine.rs:4585` | `kblk ≤ 1024` | **must become 2048** |
| `qsa_union_cap` | `engine.rs:468` | fixed `+3` | **must become `+WCH`** (§2) |
| `from_env` range | `qsa.rs:181` | 64..=65536 | keep; per-layer cap 2048 (§1) |

### 3.2 Edits

Only `engine.rs:4585` (`<= 1024` → `<= 2048`) plus the §2 `qsa_union_cap` signature. Everything
else is already sized by `cfg.kblk`/`max_entries`. Add a boot warning when `kblk > 1024`:
`qsa: K={k} blocks (8·k tokens) — union gather is ~4× the K=512 cost`.

### 3.3 Cost (must be in the A/B, not assumed free)

Union gather and per-row gather are linear in selected blocks. Measured 32k W=3 round: union chain
7.05 ms at K=512 with U≈4·512; K=2048 ⇒ ~4× the shared gather (`attn_qsa_u`) and ~4× `attn_qsa`.
n=1 decode is linear too: 3,088 → 10,256 keys = +3.3× the KV traffic of today's QSA.

Consequence, stated up front: **K=2048 is a quality arm, not a latency arm.** It cannot satisfy
`Δ ≤ +1.5 ms/step` on the host pool at 128k (table §2.4); it may still satisfy it on the VRAM pool
because dense at 128k reads 131k keys vs 10.3k. The A/B decides; do not pre-commit.

---

## 4. Lever 4 — sink tuning (`CHERRY_QSA_SINK`)

Sink blocks are forced `1e6` in `qsa_score.comp:138` and are **inside** `k_i`, so sink competes
with remote blocks 1:1. Distilled geometry = 4 blocks (16 tokens); Qwen's reference QSA has none.
Raising sink is a runtime prior, not trained behaviour, so it must earn its slots.

For a 21k agentic/Hermes prompt the first tokens are BOS + system header + the `tool_declare` JSON
prefix. Two distinct needs are conflated:

1. attention-sink mass (first ~16–64 tokens) → `sink ∈ {4, 32, 64}`;
2. system-prompt **content** recall (thousands of tokens of tool schema) → must be won by the
   indexer, not by sink; `sink=128` (512 tokens) is the largest defensible pin and only tests
   whether the schema head is under-scored.

Matrix on the 21k prompt only: `sink ∈ {4, 32, 64, 128}` at `k ∈ {512, 1024}`, `QW ∈ {1024, 2048}`.
Accept a sink change only if it buys ≥1 pp top-1 **or** ≥10 % KL mean at ≤ +0.2 ms/step; otherwise
keep 4. Never raise sink without raising `k` (each sink block is one fewer remote block).

---

## 5. VRAM / scratch budget (exact)

Per resident context slot (`nres` sequences), `nblk = ctx/4`:

| Buffer | Formula | @ctx=131072, nres=2 | @ctx=262144, nres=2 |
|---|---|---:|---:|
| indexers | `8·2,950,160` | 22.51 MiB | 22.51 MiB |
| `kc` | `nres·8·nblk·256` | 128.0 MiB | 256.0 MiB |
| `kt` | `nres·8·16·2304·4` | 2.25 MiB | 2.25 MiB |
| `kps` | `nres·8·64·8·128·4` | 4.00 MiB | 4.00 MiB |
| `qi` | `8·8·512·4` | 0.125 MiB | 0.125 MiB |
| `score` | `8·8·nblk·4` | 8.0 MiB | 16.0 MiB |
| `sel` | `8·8·Kmax·4` | 0.125 / 0.25 / 0.5 MiB (K=512/1024/2048) | same |
| `uhead` | `4·(8+4·(4·Kmax+64))` | 33.0 / 65.0 / 129.0 KiB | same |
| `qargs` | 12 B | — | — |

Delta from today (K=512): `Kmax=1024` = +128 KiB sel +32 KiB uhead; `Kmax=2048` = +384 KiB
+96 KiB. **≈0.5 MiB total** — irrelevant against the 256 MiB block cache. QW costs **zero** VRAM;
it only moves `nch` (partial buffer, ≤ 14 MB of the 256 MiB `PART_BYTES` arena).

Two housekeeping notes to fix while in the file: `cache_bytes:151` over-counts `uhead` 8× (make it
equal to the `alloc` at 137), and the boot line should print `Kmax`, per-layer vector, QW and
`qsa_union_cap` so the A/B logs are self-describing.

---

## 6. Global invariants (assert where cheap, document where not)

1. **Default byte-parity.** With `CHERRY_QSA_K_PER_LAYER` and `CHERRY_QSA_QW` unset, every changed
   kernel must produce the *same* token stream as HEAD: `nsel == kstride == cfg.kblk`, `QW == 1024`,
   `qsa_union_cap == (4k+64)/32+3`. Gate: `spec-check ref/long --prompt 300 --steps 64 --widths 0,1,3`
   → 0 mismatches, and one 64k `sparse-probe` C0 row equal to the pre-change binary.
2. **The window boundary is one arithmetic identity in six places**: 4 shaders (`kme`), merge's
   fold count (`nu + WCH`), and the engine chunk formula. If they disagree, selection and attention
   disagree silently — the merge case drops the newest window chunks. Keep `& ~31` everywhere and
   derive `qattn`, `nch_cap` and the merge fold from `QW+31`, never from a literal `3` or `1056`.
3. **sel padding** (I1). `qsa_union` and `attn_qsa` never bound-check ids beyond `b < p.nblk`; a
   stale id is a valid block id and would be attended.
4. **Union ⇔ per-row equivalence.** For a fixed config, `CHERRY_QSA_UNION=1` and `=0` must produce
   identical greedy streams (L-024e proved this). Re-prove at 64k after each lever.
5. **Dense path untouched.** No change may alter `qsa`-off behaviour; `QSA_MAX_CTX`, pool sizing and
   the fit arithmetic stay keyed on `cache_bytes` (max K).
6. **Single sink/local source of truth**: engine push → `qsa_score` only; `qsa_sel` never re-applies
   them (they arrive via `1e6` scores).

---

## 7. GPU A/B matrix

### 7.1 Corpora

- 64k: `head -c 262144 /mnt/dura/models/inkling2/g2/deep131072.tokens > g2/deep65536.tokens`
  (65,536 u32; the doc's deep corpora are tiles of `ref/deep.tokens`).
- 128k: `g2/deep131072.tokens` (`--prompt 130992 --steps 64`).
- 21k Hermes: render the agent request via the running serve (`POST /apply-template` with the
  system prompt + the 40-tool schema list, then `POST /tokenize`), write u32 LE
  `g2/hermes21000.tokens`, 20,000 ≤ ntok ≤ 22,000, final user turn an agentic action request.
  Tokenizer: `/mnt/dura/models/inkling2/hf/{chat_template.jinja,tokenizer.json}`.

### 7.2 Configs (all: `--qsa v3t`, `CHERRY_QSA_EXCLUDE_QW=1` default, local=0)

| # | K | per-layer | QW | sink | Purpose |
|---|---|---|---:|---:|---|
| C0 | 512 uniform | – | 1024 | 4 | baseline (today) |
| C1 | 512 | – | **2048** | 4 | window only |
| C2 | **1024** uniform | – | 1024 | 4 | K only |
| C3 | 1024 uniform | – | 2048 | 4 | K+QW |
| C4 | Kmax 768 | **P2** | 2048 | 4 | per-layer |
| C5 | Kmax 1024 | **P3** | 2048 | 4 | quality-first |
| C6 | **2048** uniform | – | 2048 | 4 | cap lift (cost probe) |
| S1..S3 | best C | – | – | 32/64/128 | 21k Hermes only |

Run each config on 64k and 128k; C0/C2/C3 + S1..S3 on 21k.

### 7.3 Commands (service stopped, exclusive GPU)

```
export CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_RESERVE_MIB=768
BIN=target/release/cherry-inkling2-vulkan
QSA=/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin
M=/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf

# quality + ms/step (n=1, 64 teacher-forced steps, 8 warm), VRAM pool
$BIN --model $M --device 03:00.0 --qsa $QSA \
  sparse-probe g2/deep65536.tokens --prompt 64000 --steps 64 --warm 8 --chunk 512 \
  --modes dense,qsa --out /mnt/off/bespoke/g2/q64-C4
python3 tools/sparse_eval.py kl --ref /mnt/off/bespoke/g2/q64-C4.dense.logits.f32 \
  --cand /mnt/off/bespoke/g2/q64-C4.qsa.logits.f32 --json

# same cell, host-RAM pool (production depth config)
$BIN --model $M --device 03:00.0 --qsa $QSA --ram-kv \
  sparse-probe g2/deep131072.tokens --prompt 130992 --steps 64 --warm 8 --chunk 512 \
  --modes dense,qsa --ram-evict --out /mnt/off/bespoke/g2/q128-C4rk

# losslessness within a config (VRAM pool; --ram-kv has no spec-check arm)
$BIN --model $M --device 03:00.0 --qsa $QSA \
  spec-check g2/deep65536.tokens --prompt 64000 --steps 64 --widths 0,1,3 \
  --draft /mnt/dura/models/inkling2/dspark-Inkling-2-Mini-intuit-Q8_0.gguf
```

`--chunk 512` keeps every prefill dispatch far under the 10 s ring timeout (128k = 256 forwards;
the documented wedge starts at 160k, so 128k is inside the known-good band).

### 7.4 Acceptance (per cell, Pareto)

| Gate | Threshold |
|---|---|
| top-1 vs dense | **≥ 0.95** at 64k and 128k |
| KL mean | **< 0.03**; also report med/p90 (p90 < 0.15 as a soft gate) |
| non-finite | 0 |
| decode overhead (same pool, vs dense) | **≤ +1.5 ms/step** at 64k/128k on the VRAM pool |
| host-pool penalty (vs same-config VRAM) | ≤ +1.5 ms/step; absolute host-pool ms/step reported. @15.8 GB/s this holds through K=1024 and fails at K=2048 (2.66 ms); @5.5 GB/s it already fails at K=1024 — report both configs |
| spec W=0, W=1 | **0 mismatches** |
| spec W=3 | **0 mismatches** at 300/2040 (current deployed baseline, LOG L-027) and at 64k; 128k is a new cell — record the count, a nonzero count blocks promotion until bisected (the pre-L-027 W≥2 drift class is closed) |
| union on/off | identical stream for W=0 |
| default parity | C0 == pre-change HEAD stream |
| 21k Hermes behaviour | 3 fixed agentic prompts, 32 greedy tokens each: tool-call JSON identical to dense (or a documented, inspected difference) |

KL-mean honesty note: `inkling2-qsa-ram-kv.md §3` shows the mean is dominated by the early tail
steps (med 0.013 / p90 0.257 at 131k). If mean misses 0.03 while top-1 ≥ 0.95 and med < 0.02,
report mean/med/p90 and the task probe, and say the gate is missed — do not silently substitute
the median.

Pareto rule: a lever is kept only if it moves top-1 up ≥ 1 pp **or** KL mean down ≥ 15 % at
≤ +0.5 ms/step; otherwise it is rejected and deleted (no env default-off residue — repo rule 4).

Expected shape (from §2.4/§3.3): C1 and C2 are cheap; C3 is the sweet spot; C4 is neutral-latency
quality; C5/C6 are quality arms that likely fail the latency gate on the host pool and are judged
on the VRAM pool + the 21k cell.

---

## 8. Implementation order and gates

1. **Step 1 — per-layer K plumbing**, default uniform (`k = [kblk; 8]`), assert 152 / 52 / 44 B pushes
   (`attn_qsa` / `qsa_union` / `qsa_sel`).
   Gates: `glslc -O --target-env=vulkan1.3` + `spirv-val` (qsa_sel, qsa_union, attn_qsa),
   `cargo build --release -p cherry-inkling2-vulkan -p bespoke-shell`, `selftest --filter kv`,
   `spec-check ref/long` 300 and 2040 (0 mismatches), C0 == HEAD stream.
2. **Step 2 — QW spec constant** + `WCH` in `qsa_union_cap`, the merge push (`attn_qsa_merge.comp:20`)
   and per-layer `qattn`. Same gates; QW=1024 must be byte-identical.
3. **Step 3 — union gate 2048**, boot warning; `selftest --filter kv` union fixture extended for
   `nsel < kstride` and `K=2048` (max_entries 8,256, `nu=258`).
4. **Step 4 — sink matrix** (env-only; no code).
5. **A/B sweep** (§7) → pick the profile → only then wire defaults/bundle (separate deploy step).

Each step is one commit; step 1-3 keep current behaviour by default, so a failed A/B is a clean
config revert, not a code revert.

## 9. Open risks

- **Selection cost at depth** grows with `ncand = (pos+1−QW)/4` (`qsa_sel` 2 histogram passes +
  2 emission passes over the row). At 262k, `ncand ≈ 65k`; K does not change this, QW=2048 only
  reduces it. Measure `qsa_sel` ms/step at 128k; if it exceeds ~0.5 ms, that is a separate roofline
  item (not in this plan).
- **Per-layer K + union** makes the union of 4 verify rows different per slot; union already keys
  on one slot per dispatch, so no cross-slot mixing — but the `PART_BYTES` gate must use the
  per-layer `nch_cap`: the gate must call `qsa_union_cap(qs.cfg.kblk, qw)` (the max profile K),
  never a per-layer value.
- **Honest limit:** at 16k-token distillation, all profiles are extrapolations beyond the trained
  regime; the 21k Hermes cell and 64k/128k are the only evidence that counts.
- **`--ram-kv` + K≥1024** is bandwidth-bound (§2.4); do not report it as a latency win.
