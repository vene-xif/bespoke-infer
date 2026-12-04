# B3 — Dense global `L23` context read for DFly2-KV (design, pre-red-team)

Read-only design. No repo files touched, no GPU binaries run. Machine facts from
`kernel-kb/hardware/gfx1030/` (RX 6900 XT, gfx1030, 80 CU, wave64, RADV): DRAM spec
514.6 GB/s, measured streaming 501–507 GB/s (`membw_and_matvec_baseline.md`); PCIe host-pool
read ceiling ≈ 22 GB/s (`kernel-kb/records/2026-11-20_hy4-fetch-kernel_attempt02.md`).

Sources inspected: `engine/shaders/dfly2kv_attn.comp`, `dfly2kv_merge.comp`, `dfly2kv.glsl`,
`kv.glsl`, `dfly2kv_corr.comp`, `dfly2kv_mtp.comp`, `dspark_handoff.comp`; `engine/src/dspark.rs`
(`dfly2kv_nch_qsa`, `new_dfly2kv` part sizing, `record_dfly2kv` spec list); `engine/src/engine.rs`
(`write_draft_ctl`, `spec_draft_for`, `KvCfg::rot_mask/tslot/tail_cap`, `plan_batch`, L-017b /
L-039c ram-kv gates, `seal_plan`); `engine/src/qsa.rs` (sel layout, `from_env` defaults);
`engine/LOG.md` L-039 entries (WHT basis fix, dynamic grid, nsel=0 hack).

**Headline finding:** the KVarN read path in `dfly2kv_attn.comp` is already key-complete.
`qsa_kdot` / `qsa_vdim` resolve *any* key to pool tile vs f16 tail via `sealed`, with no length
assumption. Sparse-ness lives **only in the key-list construction** (sel[] walk + window).
Dense global is therefore a ~12-line shader diff plus a host chunk-count swap — not a new kernel.

---

## 1. Current mechanism (facts)

| Concern | Where | Fact |
|---|---|---|
| Grid | `dfly2kv_attn.comp:6` | `(nch+1, 8 kvh, 8/RWG)` indirect from `dtick[8]` (QSA, RWG=4) / `dtick[12]` (SWA, RWG=1); intra chunk `c == nctx`, `nctx = min(ctl[5], NCTX)` (:132). |
| Sparse key list (MODE 1) | :180–200 | `kme = p0 > QW ? (p0−QW) & ~31 : 0`; `nsel` = scan of `sel[frow]` row (≤ KBLK=512 i32 block ids, −1 pad, forced 0 when `kme==0`); `total = 4·nsel + (p0−kme)`; `nk = min(KMAX=256, total − c·KMAX)`. |
| Key decode | :54–96 (`qsa_kdot`), :98–124 (`qsa_vdim`) | `kvn_fmt(KQ) && key>=128 && key<sealed` → pool tile (kvn codes/axes); `else if (kvn_fmt(KQ) && TAIL_CAP!=0)` → f16 tail via `qsa_tail()` (tile 0 = keys [0,128) pinned, ring covers the rest); `else` → non-KVarN `cache_loc` path. Handles **any key < p0**. |
| `sealed` | :217–219 | `GU32(p.sealed).v[res*8 + LAYER_IDX]`, loaded only in MODE 1. Host advance: `sealed = (committed − seal_lag)/128*128`, `seal_lag=256` default (`engine.rs::seal_plan`, KvCfg::from_env). |
| `qsa_tail` | `dfly2kv_attn.comp:36–40`, `kv.glsl::tail_idx` | `tail + res·TRES + TSLOT·(2·tail_cap·2048) + kv·(tail_cap·2048) + tail_idx(key)·2048 + g·256`; f16 row = 256 B/head. |
| WHT (kvarn_hi) | :149–171 (Q-side FWHT), :380–397 (V-side) | `rot_mask(kvarn5,kvarn5)=7` for Full(3) (engine.rs:1541–1556): context WGs stage Q through the normalized 128-point FWHT, and transform the V partial back after the key loop. Intra chunk unrotated. Already gate-verified (LOG 3578–3588: 0 mismatches with WHT on). |
| Merge | `dfly2kv_merge.comp:26–42` | Folds `nch = min(dtick[8]−1, NCTX)` chunks in ascending c; unwritten chunk = fold identity `(-1e30,0,0)`. LSE → `sigmoid(lse−sink)` gate. |
| part | `dspark.rs:914–919` | `[nctx+1][8][24][130]` f32, 99,840 B/chunk; sized `max(cfg nch, nctx_qsa(2048,2048)=41, NCTX_SWA)` → **42 chunks = 4.0 MiB** today. |
| Sparse bound | `dspark.rs:63–69` | `dfly2kv_nch_qsa`: `ncand = min(kblk, exqw ? kme/4 : p0/4)`; v3t = `kblk=512, qw=1024` (QSA defaults, `qsa.rs::from_env`) → **≤ 4·512 + ~1024+31 ≈ 3072–3103 keys**, `nch` saturates at 12 (13 with the alignment slack) for every `p0 ≥ 4K`. |
| Host ctl | `engine.rs:8090–8160` | `ctl = [anchor, frow, pos0, rewind, keep, nch5, nch6, res, 0×8]`; `dtick[8]=nch5+1` drives the indirect grid; `ensure!(nch5 ≤ dfly2kv_nctx_qsa)`. Words 8..15 unused by every draft shader (verified: only DF_CTL 0,1,2,5,6,7 are read). |
| B1 | :139 + :189–195 + :233–237 + :354–357 | `selb = p.sel + (frow·8 + LAYER_IDX)·KBLK·4` deref'd in the nsel scan and both phases. `sel` is `[QSA_ROWS=32][8][kblk]` (qsa.rs:59–68, 242). `frow = last_rows−1` after a committed pass (engine.rs:7762, serve.rs:961/1192) is only guaranteed in-range for verify batches (≤32 rows); any round whose `frow ≥ 32` reads past the 512 KB sel buffer (up to (2047·8+3)·2048 ≈ 33.6 MB away — garbage, no fault inside the arena) and inflates/detunes `nsel`, which silently drops the newest keys when `total` exceeds the host grid. |

`dfly2_ops.cu` (training/production reference) is not in this repo; parity items inherited from
the existing path and assumed to match it: `key < p0` visibility (anchor not in `k_ctx`),
`rel` only for `dist = p0 + row − key < DF_RE=1024`, per-chunk flash partials with
`sigmoid(lse−sink)` and `sigmoid(gate)` in the merge. Dense changes **only the key set**; every
scoring/folding rule is byte-identical code.

---

## 2. Design

### 2.1 Policy: per-round host decision via ctl word 8

- `CHERRY_DFLY2KV_DENSE` = `0`/unset → current sparse behavior (default, boring).
- `1` → dense for every round with `p0 ≤ CHERRY_DFLY2KV_DENSE_MAX`, sparse above (per-round
  fallback, `eprintln!` warning once per depth transition).
- `CHERRY_DFLY2KV_DENSE_MAX` default **32768** tokens (clamp 4096..262144; part/scratch budget
  enforced at boot). Rationale: covers the whole test range (4K/12K/30K) at +8.2 MiB scratch;
  262144 would need a 102 MiB `part` and a 1025-chunk serial merge fold — rejected.

Runtime bit, not a spec constant: the recorded draft CB replays verbatim across rounds; the host
may flip dense/sparse per round without re-recording, and `write_draft_ctl` already rewrites all
16 ctl words every call (`engine.rs:8138`), so no stale-flag hazard (`dspark_handoff.comp` only
reads ctl; `spec_flush_rewind_for` writes word 3 only).

```rust
// dspark.rs
pub const DF_CTL_FLAGS: usize = 8;                 // bit0: MODE-1 dense global
pub fn dfly2kv_nch_dense(pos0: usize) -> usize { (pos0 + 255) / 256 }
```

```rust
// engine.rs::write_draft_ctl (dfly2kv arm)
let dense_round = dense_on && pos0 <= dense_max;
let nch5 = if dense_round { dfly2kv_nch_dense(pos0) } else { dfly2kv_nch_qsa(pos0, kblk, qw, exqw) };
// bound check becomes: ensure!(nch5 <= nctx_bound) with
//   nctx_bound = max(dfly2kv_nctx_qsa(kblk, qw), dense_max / 256)
// ctl words: [.., nch5, nch6, res, dense_round as u32, 0,0,0,0,0,0,0]
// dtick[8] = nch5 + 1  (unchanged writer, new value)
```

### 2.2 Shader diff (`dfly2kv_attn.comp`) — the whole change

```glsl
// in main(), after res/p0 loads:
uint flags = GU32(p.ctl).v[DF_CTL_FLAGS];                 // new word in dfly2kv.glsl
bool dense = MODE == 1u && (flags & 1u) != 0u;
...
} else if (dense) {                    // sibling of the existing `if (t == 0u)` scan block
    kme = 0u;                          // window = [0, p0)
    if (t == 0u) NSEL = 0u;            // NSEL must still be defined for the barrier below
} else {
    kme = p0 > QW ? ((p0 - QW) & ~31u) : 0u;
    ... existing nsel scan ...
}
```

Everything else falls out of `nsel == 0, kme == 0` with **zero further edits**:

- `total = 4·0 + (p0 − 0) = p0`; `nk = min(KMAX, p0 − c·KMAX)` — chunks walk `0..p0−1` linearly.
- Phase 1 (:233–237): `gs < 4·nsel` is false → `key = kme + (gs − 4·nsel) = c·KMAX + slot`. The
  `GI32(selb…)` loads and the `selb` pointer formation (:139) become unreachable — **no `sel[]`
  deref of any kind** (pointer arithmetic without deref is harmless).
- Phase 3 (:354–357): same — `key = gs`, then the existing `qsa_vdim` tile/tail split.
- Intra chunk, ROT/WHT blocks, `sealed` load, ring hoist (`MODE==0`-guarded), rel/ibias terms,
  softmax and `part` writes: untouched.

`KMAX` stays 256 (LDS `S[NP][256]` is structural; KMAX > 256 would overflow `shared float S`).
Dense depth is bought with chunk count, not per-chunk width.

### 2.3 Host bookkeeping

| Item | Change |
|---|---|
| `dfly2kv_attn` spec | `NCTX` (constant_id 17) = `max(dfly2kv_nctx_qsa(kblk,qw), dense_max/256)` = **129** at the 32768 cap (was 13 for v3t; `record_dfly2kv` already parameterizes it, `dspark.rs:1419`). |
| `dfly2kv_merge` spec | `merge_spec[17]` (NCTX) = same bound (was `nctx_qsa`); fold stays `min(dtick[8]−1, NCTX)` so sparse rounds fold 12 chunks as today. |
| `part` sizing (`dspark.rs:914–919`) | `nctx = max(cfg_or_default, nctx_qsa(2048,2048), dense_max/256)` → 129 chunks → **12.28 MiB** (+8.2 MiB vs today). Scratch is DeviceOnly VRAM; trivial against `CHERRY_RESERVE_MIB=384`. |
| Grid | `dtick[8] = nch5+1`: 17 / 49 / 121 at p0 = 4K / 12K / 30K (dense), 13 (sparse, unchanged). Dispatch-indirect x-limit 65536 — no issue. |
| `--qsa` requirement | Kept (boring): `write_draft_ctl` still errors without `--qsa` even though dense no longer needs `sel[]`; the sparse fallback and ram-kv L-017b gate still do. Relaxing it is a follow-up, not part of B3. |

### 2.4 Grid / part / workgroup counts

| p0 | sparse nch / grid.x | dense nch / grid.x | dense WGs (nch·8·2) | part used |
|---|---|---|---|---|
| 4096 | 12 / 13 | 16 / 17 | 256 (+16 intra) | 17 chunks (1.62 MiB) |
| 12288 | 12 / 13 | 48 / 49 | 768 | 49 chunks (4.66 MiB) |
| 30720 | 12 / 13 | 120 / 121 | 1920 | 121 chunks (11.5 MiB) |
| cap 32768 | — | 128 / 129 | 2048 | 129 chunks (12.28 MiB) |

80 CU × 2 WG/CU (LDS 24,960 B, LOG 3594) = 160 concurrent → dense 30K runs 12.1 waves vs
sparse's 1.3. Per-WG work is unchanged (KMAX=256 keys), so dense ≈ (nch_dense/13) × sparse cost.

### 2.5 KVarN read path, `sealed`, tail, WHT — all unchanged

- Key→source split for dense at any p0: `[0,128)` sink → pinned f16 tail tile 0; `[128, sealed)`
  → pool tiles; `[sealed, p0)` → cycling f16 tail (`seal_lag=256` ⇒ 256–383 recent keys). Full
  coverage, no gap: `sealed = (committed−256)/128·128 ≤ committed ≤ p0`.
- Formats: shipped `kvarn_hi` puts **kvarn5:kvarn5 (fmt 15, N=5) on Full(3)** (slot 3; slots 0–2
  kvarn6, 5–7 kvarn5/4). Per key per head: tile row 16·N+8 = **88 B** (K) + **88 B** (V); tail f16
  row **256 B** + **256 B**. Page (256 tok, all 8 slots) = 2,949,120 B; Full(3) pair = 360,448 B
  per page.
- `kvarn_hi` + WHT (`rot_mask = 7`): dense reads the same stored (H·k, H·v) tiles/tail cells the
  sparse path reads, so the existing Q-side FWHT (:149) and V-side back-transform (:380) apply
  verbatim. No new basis handling. (Under `CHERRY_KV_ROT=0` everything is unrotated — also fine.)
- `dfly2kv_corr` MODE 2 reads the L22 SWA ring only; `dfly2kv_mtp` reads taps only; `dfly2kv_prep`
  reads ctl[2] only. Dense touches exactly one consumer: MODE 1 of `dfly2kv_attn`.

### 2.6 `--ram-kv` — CRITICAL check (the answer)

**`--ram-kv` pins the ENTIRE KV pool — including Full(3)'s pages — in host RAM** (boot path
`engine.rs:2442–2466`: `Arena::new(Place::Host)`, `c.ram = pool.addr`, "ram-kv: KV pool pinned in
host RAM, VRAM freed"). The **f16 tail (`c.tail`) and `sel` stay in VRAM** (scratch/warena
allocs, `engine.rs:2260`, `qsa.rs:242`), and `sealed`/`pt` are BAR. So under `--ram-kv`:

- dense reads `ceil(p0/256)` × 360 KB of **kvarn5 tile bytes over PCIe per row-group**, plus
  VRAM tail reads. At the 22 GB/s measured PCIe ceiling:

| p0 | pool-tile MB/round (×2 row-groups, no L2 dedupe) | PCIe time | Δ vs sparse (7.4 MB → 336 µs, today's cost) |
|---|---|---|---|
| 4096 | 10.5 | ~0.48 ms | **+0.14 ms** |
| 12288 | 33.5 | ~1.52 ms | **+1.2 ms** |
| 30720 | 85.4 | ~3.88 ms | **+3.5 ms** |

- With L2 dedupe of the duplicated row-group (both WGs of a (c,g) pair are adjacent in dispatch
  order; page working set 360 KB ≪ 8 MB L2): 5.2 / 16.8 / 42.7 MB → +70 µs / +0.6 ms / +1.8 ms.
- This is exactly the regression class L-039c was built to avoid ("a 758-token image turn at
  ~3.3k depth crawled in dense host attention"). **Dense global on `--ram-kv` beyond ~8–12K is
  likely a net loss** (draft round ≈ 0.6–1.1 ms: full-head ~643 µs `output.weight` + 3 layers of
  GEMVs; shortlist head ~58.7 µs/call per README).
- **Recommendation:** run the dense A/B on a **VRAM-pool boot**: at `--ctx 32768` the pool is
  128 pages × 2.81 MiB = 360 MiB — trivially fits 16 GiB without `--ram-kv` (qsa cache shrinks
  proportionally, ~38 MiB). Deploy dense on `--ram-kv` only if the acceptance delta pays for the
  PCIe seconds, or cap dense at ~4–8K there.

### 2.7 Latency model, VRAM pool (gfx1030, kvarn5)

Exact byte model per draft round (row-group duplication factor 2 = worst case; L2 may halve it):

```
bytes(row-group) = (p0 − tail_keys)·(88+88)·8 heads + tail_keys·(256+256)·8
tail_keys ≈ 128 (pinned sink) + (p0 − sealed) ≈ 256..383  ⇒ ~448
```

| p0 | keys | DRAM MB/round (×2 / ×1) | DRAM @501 GB/s (×2 / ×1) | ALU est.* (×1) | wall est. |
|---|---|---|---|---|---|
| 4096 | 4096 | 13.6 / 6.8 | 27 / 13.6 µs | ~58 µs | **~60–90 µs** |
| 12288 | 12288 | 36.7 / 18.3 | 73 / 36.6 µs | ~174 µs | **~180–250 µs** |
| 30720 | 30720 | 88.6 / 44.3 | 177 / 88 µs | ~434 µs | **~440–610 µs** |
| sparse (any p0≥4K) | ~3072–3103 | 11.1 / 5.5 | 22 / 11 µs | ~47 µs | ~50–70 µs |

\* ALU model (unmeasured — the binding term): phase 1 ≈ 256 keys × ~3.0K lane-ops/thread
(16× `kvn_kaxes8` + `kvn_codes_row` + 16 l × 12 pp × 2 vec4-dots) ≈ 0.77M; phase 3 re-extracts
per (key, dim) (`qsa_vdim` → `kvn_codes_q_row` + dequant + 12 dots ≈ 55 ops × 128 dims × 256 keys
≈ 1.8M); ≈ 2.6M lane-ops/WG → 80 CU × 64 lanes × 2.25 GHz ≈ 11.5 T lane-ops/s. **Dense is
ALU-bound, not bandwidth-bound** (p0=30720: 434 µs ALU vs 88–177 µs DRAM). Measure first with
AUX_PROF Stage-B before trusting the wall column; the byte columns are arithmetic, not estimates.

Round-level effect: dense adds ~4–9% (4K), ~15–20% (12K), ~35–55% (30K) to a ~1.1 ms draft round
on a VRAM pool; per decode step (≈24 ms today) that is ≤ +2%. On `--ram-kv` add the §2.6 column.

Merge side grows with dense nch: the fold reads one 520 B entry per (chunk, head) →
nch·8·24·520 B = 12.9 MB at the cap → ~26 µs DRAM, and 24 × 129 ≈ 3.1K serial (h,c) steps
≈ 10–20 µs dependent-chain (vs ~1 µs at nch=12). Acceptable; splitting the chunk fold across WGs
would re-associate the fold and is out of scope (same rule that kept the current merge exact).

### 2.8 Numerics / bit-identity notes

- **p0 ≤ 4·kblk + qw + 31 (≈3103 with v3t, EXQW on): dense ≡ sparse bit-for-bit.** Sparse's
  `ncand = kme/4 ≤ kblk` selects *all* blocks below kme, so `total = kme + (p0−kme) = p0` and the
  chunk partition of the key list is identical. Quality A/B therefore only diverges beyond ~3.1K.
  With `CHERRY_QSA_EXCLUDE_QW=0` the sets still coincide below 4·kblk but chunk membership differs
  (sel-slot order) → mathematically equal, not bit-identical; fine, but don't claim bit-parity.
- Dense vs sparse beyond 3.1K: different key sets → different partials by design; the merge fold
  order (ascending chunk) and every per-key rule are unchanged, so the comparison against the
  training reference is the correct oracle (quality, not bit-parity).
- No stale-chunk hazard: the merge folds exactly chunks 0..nch, all written by this round's grid
  (`dtick[8] = nch+1`), and part is reused per draft layer strictly attn→merge adjacent.
- CB/replay: spec constants change only at boot (NCTX bump → new pipe spec, one re-record);
  per-round dense/sparse flips are BAR-word driven. Adaptive-W and per-w CB caches unaffected.
  `dfly2kv_zero_state()` contract untouched (no new persistent draft state).

---

## 3. Interaction with B1 (`sel[frow]` OOB)

- Mechanism (confirmed): `sel` is `[32][8][kblk]` = 512 KB; `selb = p.sel + (frow·8 + 3)·2048`
  with `frow = last_rows − 1` from the last committed pass (`engine.rs:7762`, serve.rs:961/1192).
  Any round with `frow ≥ 32` derefs OOB (nsel scan :189–195, phase 1 :234, phase 3 :355); garbage
  block ids poison `nsel`/`total`, and `total > ` the host grid bound silently drops the newest
  window keys — the same symptom class as the fixed L-039 shallow-grid bug. Rounds with
  `frow ≤ 31` from a *different* slot/row leak another sequence's selection (audit R3).
- **Dense mode removes the entire class for dense rounds**: no `GI32(selb…)` executes (branch on
  `nsel == 0`), the pointer formation is never dereferenced, and `NSEL` is explicitly zeroed
  (no reliance on `sel` contents being zero/negative). Bonus: dense also eliminates the
  short-dense-arm `nsel=0` hack's sensitivity and any sel-freshness dependency.
- **What dense does NOT fix:** (a) `dfly2kv_mtp.comp:25–26` still reads `tap3[frow]` — in-range
  (< NMAX) but can be the wrong slot's row (R3); (b) sparse fallback rounds (p0 > dense cap)
  still deref `sel[]`. The B1 fix (per-slot frow plumbing, serve.rs:927–943 `slot_frow`, plus a
  clamp/gate on the sparse scan) remains required. Red-team angle: B1 may currently pollute the
  sparse acceptance numbers after any >32-row committed microbatch (spec-check is
  engine-vs-engine, so it cannot see it) — the dense A/B is also the clean measurement.

---

## 4. Verification plan (implementer; nothing run here)

1. `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --scalar-block-layout` on the
   two modified shaders (the repo's standing gate).
2. `cargo test -p bespoke-cherry-inkling2 --lib`: new asserts — `dfly2kv_nch_dense(0)==0`,
   `(4096)==16`, `(12288)==48`, `(30720)==120`; part-sizing bound (`129+1` chunks at cap 32768);
   `dfly2kv_nctx_qsa` bound still respected for a `CHERRY_QSA_K=1024` indexer (sparse bound 21 < 129).
3. Oracle: extend the `engine/tools/dfly2kv_ref.py` / `selftest.rs` dfly2kv numerics arm with a
   dense case; assert `part` floats match the reference at p0 = 4K / 12K / 30K (kvarn5 + WHT),
   and dense ≡ sparse bit-identical at p0 = 300 and 3000 (EXQW=1).
4. On-card gates (owner): `spec-check --widths 0,1,3,7 --steps 128` 0 mismatches with dense on
   (correctness of verify, not stream identity); then A/B acceptance per depth bucket
   (≤3.1K must be *equal*; >3.1K is the signal), AUX_PROF Stage-B µs, and end-to-end tok/s on
   both a VRAM-pool boot (`--ctx 32768`, no `--ram-kv`) and the production `--ram-kv` boot.

## 5. Red-team list

1. **ALU wall.** The ~55 lane-ops/(key,dim) phase-3 model is the weakest number in §2.7. If
   measured dense Stage-B at 30K exceeds ~0.6 ms, the fix is a phase-3 restructure (per-key V
   gather hoisting codes/axes L-040-style) — only valid if each output dim's ascending-key sum
   stays in one thread (bit-identity contract). Do not accept a re-association.
2. **PCIe.** §2.6 is the whole ram-kv story; a "dense everywhere" default would crawl at depth on
   the production boot. Keep dense off by default; cap + per-round fallback.
3. **Under-allocation.** If anyone later raises `CHERRY_QSA_K` (sparse bound 21) or the cap
   without re-deriving part/NCTX, the shader's `min(ctl[5], NCTX)` clamp silently drops chunks.
   The boot-time `ensure!` in `new_dfly2kv` (part size) and `write_draft_ctl` (nch5 bound) must
   both use `max(sparse_bound, dense_cap/256)`; add a test that fails loudly on mismatch.
4. **Stale-flag / stale-NSEL.** ctl word 8 is rewritten every round by `write_draft_ctl` (all 16
   words); dense arm must still define `NSEL` (shared var, garbage from the previous WG otherwise).
5. **B1 residue.** mtp `tap3[frow]` and sparse-round sel derefs persist; fix B1 independently
   (per-slot frow + scan guard). Don't ship dense as "the B1 fix".
6. **Merge cost at cap.** 129-chunk serial fold ≈ 26 µs DRAM + 10–20 µs chain — fine at 32768,
   disqualifying at 262144 (102 MiB part, 1025 chunks). Cap is a hard design parameter.
7. **Grid semantics drift.** Dense moves the intra chunk to `c == ceil(p0/256)`; everything keys
   off ctl[5]/dtick[8], but any future code assuming `c == NCTX` for intra reintroduces the R5
   off-by-one class (LOG 3570-era). Keep the "intra = c == nctx" invariant in comments/tests.
8. **Not training-parity proof.** `dfly2_ops.cu` is not in this repo; the claim "matches training"
   is inherited from the task, not verified here. The §4.3 reference diff is the check.

## 6. Open questions for the owner

1. Default policy: off (recommended) vs on-below-cap. On-below-cap is numerically free below
   ~3.1K (bit-identical) and only spends extra ALU between 3.1K and the cap.
2. Deploy threshold if the A/B wins: dense-only-below-X vs "dense while p0 ≤ X, else sparse"
   (the latter is what the ctl bit already gives for free).
3. Whether to relax the `--qsa` boot requirement when dense is pinned on (draft no longer needs
   sel; the target's indexer still does for its own masked passes on ram-kv).
