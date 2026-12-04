# Wave-3 ROI #14 + ROI #15 — implementation-ready spec

**Status:** implementation-ready spec, Rev 1 (2026-12-01). Read-only design pass: **no repo file was edited by this task**; only this markdown was written.
**Target:** `bespoke-infer/cores/cherry-inkling2-vulkan` (`engine/shaders`, `engine/src`) on CHERRY / RX 6900 XT (`gfx1030`).

- **ROI #14** — extend the exact D-UNION attention path from `nrow <= 4` to `nrow <= 8` (draft widths `W=5..7` ⇒ verify rows `6..8`), and hoist the per-row `barrier()` traffic out of the phase-3 16-key loop in `attn_qsa_u.comp`. The win is that `W=5,7` verify rounds stop paying for eight independent `attn_qsa` gathers and use one shared K/V decode per union block, with **8-bit row masks**, **LDS ≤ 65,536 B**, **0 spills / 0 scratch**, and no occupancy loss accepted without an A/B.
- **ROI #15** — replace the over-provisioned decode `KBs` grid `(8, (n/4+3)*2, 8)` (384 WGs at `n=2` / `W=1`) with the tight replay-safe `(8, ceil(nb/4), SLICES)`, move `SLICES` to a host-driven specialization constant, and fold the separate `KT` tail-append dispatch `(8,1,1)` into `KBf` as `QKB=4`: **8 dispatches + 8 barrier epochs per decode step removed**, bit-identical `kc`/`kt`.

**Conventions / drift.** `file:line` anchors are from the tree read on 2026-12-01 (snapshot tags: `engine.rs#66DF`, `qsa.rs#C073`, `qsa_union.comp#1295`, `attn_qsa_u.comp#5F86`, `qsa_k.comp#962E`, `selftest.rs#8D56`). The prompt's anchors are stale: `engine.rs:4785-4810` is `run_cands_spec`, not the union gate (actual gate: `engine.rs:4883-4890`; union dispatch: `3458-3483`); `engine.rs:3125-3170` is projection setup, not `qsa_k` (actual dispatch: `3216-3258`). Symbols are primary; re-read before implementing. The working tree also has concurrent uncommitted ROI #3/#4 edits in `engine.rs`, `selftest.rs`, `qsa_score.comp` — do not overwrite them.

**Owner rules (binding).** `bespoke-infer/CLAUDE.md` and `bespoke-infer/kernel-kb/README.md`: read `kernel-kb/index.md`, `hardware/gfx1030/*`, `deadends.md` before writing a kernel; every attempt (including rejected) gets a `kernel-kb/records/` entry and an `engine/LOG.md` entry; no optimization lands without the oracle; every trick is a toggle with measured effects; flip a default only on a paired A/B win, in a separate commit. **This spec ran no GPU commands.** All speed statements are either recorded figures (with source) or arithmetic from code; new measurements are marked `[INFERENCE]` until run.

---

## 0. Ground truth, gates, harness

| Item | Value / source |
|---|---|
| Device / wave | CHERRY, RX 6900 XT, `gfx1030`, 80 CU, ~507 GB/s GDDR6, 128 MiB ILV, 16,368 MiB VRAM, RADV/RDNA2 wave64 = 64-lane subgroups, 4 per 256-thread WG (`kernel-kb/hardware/gfx1030/subgroups.md`). Both shaders stay wave64; no wave32 claim. |
| Bundle | `Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`; `--qsa .../inkling2-qsa-indexer-v3t.bin --ram-kv`; `CHERRY_KV` = `kvarn_hi`; `CHERRY_QSA_K=1024`, `CHERRY_QSA_QW=1024`, `CHERRY_QSA_CACHE_MIB=256`, `CHERRY_RESERVE_MIB=384`; DFlash-2 drafter, `--draft-max 7`. |
| Width ↔ rows | `spec=2` verify batch rows `n = W+1`; union path currently gates `n=2..4` (`W=1..3`). ROI #14 unlocks `n=5..8` (`W=4..7`). `SPARSE_ROWS = 8` (`engine.rs:1066`), so no host cap change is needed above 8. |
| Recorded baseline | L-024d/L-024e: union chain `qsa_union + attn_qsa_u + window attn_qsa` = **7.046 ms/round** vs per-row **7.738** at 32k W=3; `qsa_union` 0.219 ms/round, `attn_qsa_u` ~5.9 ms (`engine/LOG.md`, `kernel-kb/...l024d-parallel-qsa-union_attempt01.md`). qsa_k L-017b: KB slice split cut that chain 3.06 → 0.93 ms/step (`kernel-kb/...qsa-indexer-chain_attempt03.md`). These are **recorded**, not remeasured here. |
| Hard limits | `attn_qsa_u` LDS ≤ 65,536 B/WG on `gfx1030`; `qsa_union` bitmap LDS likewise. `RADV_DEBUG=shaderstats`: 0 spills, 0 scratch, record VGPR/LDS and active waves/CU; a drop in waves/CU must be justified by the A/B. |
| Known dead ends (binding) | `deadends.md`: 2026-11-27 in-process env-arm sweeps without `AUX_NO_REPLAY=1` measure the first recorded arm; 2026-11-28 sharing row-0 `sel[]` across verify rows is inexact (8/12 flips); 2026-11-28 grid-order-only QSA fixes are neutral; 2026-11-28 serial full-capacity union scan is 21 ms/round; 2026-11-29 non-uniform `subgroupAdd` corrupts prefix scans; 2026-12-01 per-visit push constants in recorded CBs are invalid — new knobs ride boot-time spec constants or the tick. |
| Gate order (each ROI) | G0 build + `spirv-val` + `shaderstats` → G1 selftest → G2 losslessness (`spec-check` 0/64) → G3 paired wall A/B → G4 kernel-kb record + LOG; then a separate default-flip commit. |
| Zero-regression | Each win has a boot-time env toggle, default OFF during development. Flat/slower ⇒ keep opt-in, write a dead-end, no deploy. |

### 0.1 Exact commands (copy/paste)

Run with the live service stopped, one GPU user, clock settled, under the exclusive lock; `AUX_PROF=0` for wall time (`AUX_PROF=1` bypasses the replay CB cache and inflates wall by ~3 ms, but prints the per-kernel table).

```bash
BIN=/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan
M=/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf
QSA=/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin
DF2=/mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-IQ4_NL-dyn-lite.gguf
TOK=/mnt/dura/models/inkling2/g2/deep32768.tokens
LONG=/mnt/dura/models/inkling2/ref/long.tokens
KV='full=kvarn6:kvarn6,kvarn6:kvarn6,kvarn6:kvarn6,kvarn5:kvarn5,kvarn5:kvarn5,kvarn5:kvarn4,kvarn5:kvarn4,kvarn4:kvarn4;swa=f16:f16'
systemctl --user stop inkling2-bespoke.service
trap 'systemctl --user start inkling2-bespoke.service' EXIT
flock /tmp/cherry-inkling2-gpu.lock bash -c '
  export AUX_PROF=0 CHERRY_ADAPTIVE_W=0 CHERRY_QSA_CACHE_MIB=256 CHERRY_QSA_K=1024
  export CHERRY_KV="'"$KV"'"
  # one arm per fresh process; no in-process env sweep
'
```

Build / static (both ROIs):

```bash
cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml   # 0 warnings
cargo test --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/engine/Cargo.toml --lib
cd bespoke-infer/cores/cherry-inkling2-vulkan/engine
for s in qsa_union.comp qsa_union8.comp attn_qsa_u.comp qsa_k.comp; do
  glslc -O --target-env=vulkan1.3 -Ishaders shaders/$s -o /tmp/$s.spv || exit 1
  spirv-val --target-env=vulkan1.3 --scalar-block-layout /tmp/$s.spv || exit 1
done
```

Selftest filters (verified in `selftest.rs`, not the roadmap's stale names): there is **no** `--filter qsa_union`; `qsa_union_scan_case` and `qsa_union_case` run inside `--filter kv` (`selftest.rs:5035-5059`). `qsa_cache` has its own filters; `--filter qsa_qk` and `--filter ckpt` are standalone.

```bash
$BIN --model $M --device 03:00.0 selftest --filter kv          # includes qsa_qk, union scan/parity, cache cases
$BIN --model $M --device 03:00.0 selftest --filter qsa_cache   # miss/collide/epoch counters
$BIN --model $M --device 03:00.0 selftest --filter qsa-cache-miss
$BIN --model $M --device 03:00.0 selftest --filter qsa-cache-collide
$BIN --model $M --device 03:00.0 selftest --filter qsa_qk
$BIN --model $M --device 03:00.0 selftest --filter ckpt        # park/checkpoint bit-exactness, 4/4
```

Losslessness / timing:

```bash
# correctness: 0/64 mismatches at EVERY width, identical accept lengths and greedy stream
$BIN --model $M --device 03:00.0 --qsa $QSA \
  spec-check $TOK --prompt 32000 --steps 64 --widths 0,1,3,5,7 --draft $DF2
$BIN --model $M --device 03:00.0 --qsa $QSA \
  spec-check $LONG --prompt 300 --steps 64 --widths 0,1,3,5,7 --draft $DF2

# attribution: per-kernel ms/step table (AUX_PROF bypasses replay)
AUX_PROF=1 $BIN --model $M --device 03:00.0 --qsa $QSA \
  spec-check $TOK --prompt 32000 --steps 64 --widths 0,1,3,5,7 --draft $DF2

# wall: synthetic host-pool decode, n=1
$BIN --model $M --device 03:00.0 --qsa $QSA --ram-kv bench-ram 32768 --steps 64 --warm 8

# spills / LDS / occupancy (hard gate for both shaders)
RADV_DEBUG=shaderstats $BIN --model $M --device 03:00.0 --qsa $QSA --ram-kv \
  bench-ram 32768 --steps 32 --warm 4
```

Accept only `0 FAIL` / `0 mismatches` / `0 bit-different`; no tolerance widening. Watch `journalctl -b -k` for `amdgpu` faults/resets after every GPU arm.

---

# PART 1 — ROI #14: 8-row union path + phase-3 barrier hoist

## 1. Current implementation (verified)

| Site | Current fact |
|---|---|
| `engine.rs:4883-4890` (`plan_batch`) | `qsa_union` requires `qsa_chain`, `(2..=4).contains(&n)`, `same_seq`, `kblk <= 2048`, `cap*392*4*8*n <= PART_BYTES`, `CHERRY_QSA_UNION != 0`. |
| `engine.rs:493` (`qsa_union_cap`) | `(4*kblk+64).div_ceil(UC) + (qw+31).div_ceil(512)`, `UC=32` (`engine.rs:487`). |
| `qsa.rs:45-49` (`uhead_bytes`) | `(8 + 4*(4*kblk+64))*4` B; `Qsa::new:214` allocates it, `cache_bytes:265` counts it. |
| `engine.rs:3460-3483` | `nch_cap = qsa_union_cap(ki,qw)`; `qsa_union` push 52 B; explicit `rec.barrier(g)`; indirect `attn_qsa_u` push 164 B with spec `[KQ,VQ,KVB,VVB,UC,NSUB,QW,QCACHE,QC_SETS,QCS_LO,QCS_HI]`; `k.n` already pushed as `nrow`. |
| `qsa_union.comp:26` | guard `p.nrow < 2 || p.nrow > 4`; bitmap `shared uint bm[4][2048]` = 32,768 B; `max_entries = 4*kstride+64`; entry `(rowmask4 << 16) | block`. |
| `sel` layout | `[row][slot][kstride]` with 8 row slots and 8 layer slots: `qsa.rs:209` alloc `8*QSA_NFULL*kblk`; shader address `(r*8 + p.slot)*kstride`. `r=7,slot=7` is the last legal row. |
| `attn_qsa_u.comp:30-37` | `QS[4][3][32]` 6,144 B; `S[4][3][NK=128]` 6,144 B; `VT[16][129]` 8,256 B (+1 float pad is bit-exact); `acc2[4][16][24]` 6,144 B; `red[12][4]` 192 B; `AM/VAD/VSC[128]` 2,048 B. Total **23,928 B** (2 WGs/CU today). |
| `attn_qsa_u.comp:49,78,339` | `nrow = min(min(p.nrow, tick_n), 4u)`; `rmask = (ent>>16)&0xF`; phase-3 mode 2 re-reads the entry for `crow`. |
| Phase 3 (`:323-382`) | 8 sub-keys × (`barrier()` after `VT`, then **2 barriers per row** for `acc2` write / `outacc` read-back) = 1 + 2·`nrow` barriers per key: 9 at `nrow=4`, 17 at `nrow=8`. `outacc[4][8]` registers, 48 writer threads. |
| Partial layout | 392 words per `(row, head-group g, chunk c)`: 6 header floats + 384 accumulator floats. `attn_qsa_merge.comp` folds `uhead[1] + wch`; **no merge edit**. |

## 2. Design decisions (exact, no ambiguity)

### 2.1 Row masks, cap, and bitmap size

1. **8-bit row mask** in the existing one-word entry: `(rowmask8 << 16) | block`, `block < 65536` still fits the low 16 bits. No uhead word-width change, no push-length change.
2. **Union cap must grow with row count** or `W=5..7` silently drops selected blocks:
   ```rust
   fn qsa_union_cap(kblk: u32, qw: u32) -> usize {
       (8 * kblk as usize + 64).div_ceil(QSA_UNION_UC)
           + (qw as usize + 31).div_ceil(512)
   }
   // qsa.rs
   pub fn uhead_bytes(kblk: u32) -> usize {
       (8 + 4 * (8 * kblk as usize + 64)) * 4   // keep the existing 4x slack
   }
   ```
   At `K=1024, QW=1024`: `max_entries = 8256`, `cap = 258+3 = 261`, `uhead_bytes = 132,128 B` (was 66,592 B). `PART_BYTES` guard at `n=8`: `261*392*4*8*8 = 26,191,872 B` < 256 MiB. `attn_qsa_merge`'s `cm/ce[1024]` limit still holds (`cap = 263` at the maximum `QW=2048`).
3. **Bitmap capacity**: the shipped `[4][2048]` words covers 65,536 blocks (262,144 tokens). An 8-row bitmap at that width would be `8*2048*4 = 65,536 B`, leaving **no** room for `cs2[16]` + `wmax/sU/snu` (76 B) — it cannot compile. Use two pipelines from the same source family:
   - `qsa_union8.comp` (new file): `shared uint bm[8][1024]` = 32,768 B + 64 + 12 = **32,844 B**, identical to the shipped LDS/occupancy; supports `nblk <= 32,768` (≤131,072 tokens), guard `p.nblk > 32768` fails closed.
   - `qsa_union.comp` stays the shipped 4-row `[4][2048]` pipeline (65,536 blocks), used for `nblk > 32768` with `n <= 4` so deep-context `W=1..3` union does not regress. `W=5..7` at `nblk > 32768` uses the per-row `attn_qsa` path (correct, slower).
   Both write exactly the same header and 32-entry chunk layout; only the mask has 8 meaningful bits. `build.rs` compiles each `.comp` independently, so two files are the clean mechanism (no dynamic array sizes; GLSL array bounds are compile-time constants).
4. **Host mode** (boot-time, `CHERRY_QSA_UNION`; never per-visit):
   | Value | Meaning |
   |---|---|
   | `0` | union off (A/B baseline) |
   | `1` | shipped: `n=2..4`, any `nblk <= 65536`, 4-row pipeline |
   | `2` (candidate new default) | `n=2..8` with `nblk <= 32768` on `qsa_union8`; `n=2..4` with `nblk > 32768` on `qsa_union`; otherwise per-row |
   Invalid values = loud boot error. Add `debug_assert_eq!(sel row cap, 8)` in `Qsa::new`.

### 2.2 Exact LDS budget — must be printed in the record

`attn_qsa_u.comp` after the 8-row edit (derived from declarations; verify with `spirv-dis` and `shaderstats`):

| Array | Bytes |
|---|---:|
| `QS[8][3][32]` vec4 | 12,288 |
| `S[8][3][128]` f32 | 12,288 |
| `VT[16][129]` f32 (keep pad) | 8,256 |
| `acc2[16][24][4]` f32 (layout changed, same size) | 6,144 |
| `red[24][4]` f32 | 384 |
| `AM[128]` + `VAD[128]` + `VSC[128]` | 2,048 |
| **Total** | **41,408 B** (40.43 KiB) ≤ 65,536 B |

This is 1 WG/CU instead of today's 2 (23,928 B × 2 ≤ 65,536). Record `shaderstats` active waves/CU for both arms; if the A/B shows a loss attributable to the occupancy drop, keep the toggle off and write a dead-end, or implement the documented fallback: run the same metadata with **two** 4-row `attn_qsa_u` passes (row halves via a spec constant `ROW_LO`), which restores ~23.9 KiB LDS at the cost of decoding each union K twice — it must still beat the eight per-row gathers in A/B before adoption. Do not silently narrow `W`.

## 3. Host edits (ROI #14)

`engine.rs` (symbols, not stale lines):

```rust
// plan_batch, replacing (2..=4).contains(&n)
let mode = qsa_union_mode();                       // 0/1/2, boot-time LazyLock
if mode != 0 && qsa_chain && same_seq && qs.cfg.kblk <= 2048
    && n >= 2 && n <= (if mode == 2 { 8 } else { 4 })
    && (mode == 1 || qs.nblk <= 32768)
    && cap * 392 * 4 * 8 * n <= PART_BYTES
{ qsa_union = true; }
```

```rust
// visit, union dispatch
let wide = qsa_union_mode() == 2 && qs.nblk <= 32768;
let nch_cap = qsa_union_cap(ki, qw) as u32;
let pu_name = if wide { "qsa_union8" } else { "qsa_union" };
let pu = g.pipe(pu_name, &[])?;                    // push stays 52 B
// ... unchanged push / rec.barrier(g)
let pua = g.pipe("attn_qsa_u", /* spec ids unchanged */)?;
// push stays 164 B; k.n is nrow; nch_cap uses the new formula above
```

`qsa.rs`: update only `uhead_bytes` (§2.1) and the comment "4 entries" → "8-block-budget entries"; `sel` allocation is already `8*8*kblk` and needs no change. Keep `QSA_MAX_CTX = 262144` for the per-row path.

`selftest.rs`: parameterize both fixtures on `NROW` (4 and 8) and use the same pipeline the engine would select (`qsa_union` for the 4-row/65536-block cases, `qsa_union8` for the 8-row/32768-block cases):

- `qsa_union_scan_case`: sel buffer `8*NROW*k`; `max_entries = NROW*k+64`; expected entries `(mask<<16)|b` with `mask` bit 7 live; `nrow=9` must fail closed; `nblk=32769` must fail closed on `qsa_union8`; `block 32767` valid and `32768` dropped; dense→sparse tail clear; `nsel<kstride` for 8 rows; `nsel=0` fail closed; the K=2048 ceiling case becomes **8 rows × 2048 distinct blocks ⇒ U=16384, nu=512, `qargs=[512,8,1]`**, with `uhead` 263,200 B and sel 524,288 B.
- `qsa_union_case`: `n = 8`, tick with 8 ascending positions, sel `8*n*k` with per-row distinct entries (include bit-7-only blocks), `part` buffers sized `n*8*nch_cap*392`, `attn` buffers `n*3072`. Baseline is eight `attn_qsa` rows + merge; union arm is `qsa_union8` → indirect `attn_qsa_u` → window `attn_qsa` → merge. Keep the CPU key-set oracle and CPU softmax loop over `r in 0..8`, and the two-run byte-identity check. Print `U/nu/nc` so the new cap is visible.
- Add one assertion that the uhead region is large enough for `8+max_entries` words in every fixture; a silent under-allocation is the classic failure here.

## 4. Shader edits (ROI #14)

### 4.1 `qsa_union8.comp` (new file; `qsa_union.comp` stays the shipped 4-row source, unchanged)

- Guard: `p.nrow < 2u || p.nrow > 8u || p.nblk == 0u || p.nblk > 32768u || p.kstride == 0u || p.kstride > 65536u || p.nsel == 0u || p.nsel > p.kstride || p.slot >= 8u`. Fail-closed block writes `uhead[0]=uhead[1]=0`, `qargs=[0,8,1]` — unchanged.
- `shared uint bm[8][1024]; shared uint cs2[16]; shared uint wmax,sU,snu;` → 32,844 B.
- `max_entries = 8u*p.kstride + 64u`.
- Clear: `for (i=tid; i<8u*1024u; i+=256u) bm[i>>10u][i&1023u]=0u;`.
- Gather: `total = p.nrow*p.nsel`; `r=i/p.nsel`, `j=i-r*p.nsel`; address `(r*8u+p.slot)*p.kstride*4ul` (unchanged); `atomicOr(bm[r][b>>5], 1u<<(b&31))`, `atomicMax(wmax,b)`.
- Scan: `words=(p.nblk+31u)>>5u`, `awords=min((wmax>>5u)+1u, words)`; per-thread 8-word chunk `for (w=tid*8u; w<min(tid*8u+8u,awords); ++w)` OR **all eight** rows; keep uniform `subgroupInclusiveAdd`/`subgroupAdd` and `if (subgroupElect()) cs2[...]=subtotal` (dead-end: non-uniform subgroup call).
- Emit: `rowmask` loop `for r<8u`; `(rowmask << 16u) | block`; saturation `pos < max_entries`; tail clear `8u+sU .. min(8u+UC*snu, 8u+max_entries)`; header `U/snu` and `qargs=[snu,8,1]`.
- Everything is deterministic ascending by `(word, findLSB)`; D-DET selection order is unchanged.

### 4.2 `attn_qsa_u.comp` (edit in place; single shader serves 2..8 rows)

1. Guard/row cap: `uint nrow = min(min(p.nrow, tick_n(p.tick)), 8u);`; `nrow < 2u` early-out unchanged. Entry decode `(ent>>16u)&0xFFu`; mode-2 `crow` still uses `ent & 0xFFFFu` for the block.
2. Stage/accumulate arrays: `QS[8][3][32]`, `S[8][3][NK]`, `d[8][3]`, `outacc[8][8]`; QS load loop bound `i < 768u` (`rr=i/96u` now yields 0..7); S/`AM` init loop `for rr<8u`; `for r<nrow` loops stay as written.
3. Phase 2: `mloc/mm/esum/ls` and `red` become **24** entries (8 rows × 3 heads). Keep `[[unroll]]` on the subgroup reductions; every lane participates; `mm[i] = max(max(red[i][0],red[i][1]),max(red[i][2],red[i][3]))` unchanged. Partial header writes (`t<6`) stay one row at a time (3 m + 3 l) — **partial stride and `attn_qsa_merge` are untouched**.
4. Phase 3 — hoist per-row barriers. Replace `acc2[NSUB][16][24]` with `shared float acc2[16][24][4]` (lane `l`, head/dim `h*8+e`, subgroup id; still 6,144 B):

```glsl
// one barrier after VT staging, then all rows write their subgroup partials with NO per-row barrier
barrier();
for (uint r = 0u; r < nrow; ++r) {
    for (uint h = 0u; h < 3u; ++h) for (uint e = 0u; e < 8u; ++e) {
        float a = ((AM[jj] >> r) & 1u) != 0u ? S[r][h][jj] * VT[grp][8u*l + e] : 0.0;
        a += subgroupShuffleXor(a, 16u);
        if (gl_SubgroupSize >= 64u) a += subgroupShuffleXor(a, 32u);
        // EXACT existing leader predicate: one writer per (l, output, subgroup)
        if ((t & 16u) == 0u && (gl_SubgroupSize < 64u || (t & 32u) == 0u))
            acc2[l][h*8u+e][gl_SubgroupID] = a;
    }
}
barrier();                                  // one, after ALL rows' writes
if (t < 48u) {
    uint h2 = t >> 4u, l2 = t & 15u;
    for (uint r = 0u; r < nrow; ++r) for (uint e = 0u; e < 8u; ++e) {
        float o = 0.0;
        for (uint w = 0u; w < 4u; ++w) o += acc2[l2][h2*8u+e][w];
        outacc[r][e] += o;                   // same FP order as the old 4-wide fold
    }
}
barrier();                                  // before the next key overwrites acc2
```

Barriers per key: **3** instead of `1+2*nrow` (9 at 4 rows, 17 at 8 rows) — 48 / 112 fewer barriers per 128-key union chunk. The butterfly order (`xor16`, then `xor32`) and the 4-subgroup sum order `((w0+w1)+w2)+w3` are preserved, so partials stay bit-identical; prove it with the repeat-run byte check in `qsa_union_case`.
5. V-load unrolling: add `[[unroll]]` to the local 8-element `vf → VT[grp]` store loops and to the `h/e` loops above; in modes 0/1/3, stage `VAD[jj+16]` / `VSC[jj+16]` into named registers for the next `sub` when `jj+16 < NK` and consume them through the same `kv_row8`/`tail_row8` path (same dequant order, no skip loads). **Never** prefetch mode 2 (KVarN `prev_vd`/`Cv` state is order-sensitive), never change `VT[16][129]`, and do not edit `kv.glsl` helpers shared with other shaders. `shaderstats` 0 spills / 0 scratch is a hard stop; if a spill appears, retry `[[unroll(4)]]`, then drop the lookahead bit, then drop unrolling — never drop the barrier hoist without recording why.

## 5. Invariants (ROI #14)

- Exact read set per row: selected blocks below `kme_r` where row `r` is in the 8-bit mask, plus the exact window `[kme_r, pos_r]` from the window `attn_qsa` dispatch. No cross-row `sel[]` sharing (dead-end 2026-11-28).
- `-1`/OOB/`nsel` padding and `b >= nblk` are dropped by `qsa_union`; skipped keys keep `VSC == 0xFFFFFFFF`, `m=-1e30`, `lsum=0` (L-021c). A stale bit 4..7 must never make a row read another row's block.
- Cache fail-open unchanged: a `qsa_cache` miss or non-cacheable block takes the exact tail/pool/batch path; `QCACHE=0` arms remain byte-identical to HEAD; `qc_lookup` is still single-probe in this shader.
- `QW`, `QCACHE`, `QC_SETS`, `QCS_LO/HI`, `UC`, `NSUB` stay specialization constants; the row-mode switch is boot-time only (recorded CBs freeze pushes).
- Header/chunk/partial layout and `attn_qsa_merge` are untouched; `nu = ceil(U/32)` and `nch = nu + WCH` still fit `cm/ce[1024]`.

## 6. Verification and A/B gates (ROI #14)

1. **G0**: build + `spirv-val` (both union variants, `attn_qsa_u`) + `shaderstats` on `spec-check`/`bench-ram`: record exact LDS (expect 32,844 / 41,408 B), VGPRs, spills=0, scratch=0, active waves/CU. Any LDS > 65,536 or any spill = stop.
2. **G1**: `selftest --filter kv` (contains `qsa_union` scan/guards + 7-format × VRAM/host parity at `NROW=8`), `--filter qsa_cache`, `--filter qsa-cache-miss`, `--filter qsa-cache-collide`, `--filter qsa_qk`, `--filter ckpt`: `0 FAIL`, `0 mismatches`, repeat-run bit-identity. Legacy `mode=1` arm must stay 0 FAIL too.
3. **G2**: `spec-check` on `deep32768` and `ref/long` with `--prompt 32000`/`300`, `--steps 64`, `--widths 0,1,3,5,7`: **0/64 mismatches** at every width, identical accept lengths and greedy stream, for `mode=1` and `mode=2` in fresh processes. `AUX_PROF=1` attribution must show the union arm active at `W=5,7` (boot log / `prof` table), not silently fallen back to per-row.
4. **G3 paired W=5,7 A/B**: under `flock`, service stopped, `AUX_PROF=0` for wall, `CHERRY_ADAPTIVE_W=0`, `AUX_NO_REPLAY=1` for any in-process comparison; prefer fresh process per arm anyway. Arms: `CHERRY_QSA_UNION=1` (baseline, `W=5,7` per-row) vs `=2` (new union). ≥3 interleaved reps, medians; record `W=5` and `W=7` ms/step separately from the `spec-check` summary line, plus `AUX_PROF=1` medians for `prof qsa_union`, `prof attn_qsa_u`, `prof attn_qsa`, `prof sum`.
   Accept only if both `W=5` and `W=7` improve by **≥ 0.10 ms/step or ≥ 5 %**, W=0/1/3 show no regression > 0.05 ms/step, 0/64 mismatches, 0 spills, and waves/CU either unchanged or the loss explained by the measured win. `[INFERENCE]` — no speed has been measured by this spec task.
5. **G4**: one `kernel-kb/records/2026-12-01_*_attempt01.md` per arm (including rejection), LDS/hardware facts if new, `engine/LOG.md` entry with commands + medians, and only then a default-flip commit (`CHERRY_QSA_UNION` default `2`) plus README/ledger update.

**Files touched (ROI #14):** `engine/src/engine.rs`, `engine/src/qsa.rs`, `engine/src/selftest.rs`, `engine/shaders/attn_qsa_u.comp`, new `engine/shaders/qsa_union8.comp` (`qsa_union.comp` unchanged), `engine/LOG.md`, `kernel-kb/`.

---

# PART 2 — ROI #15: tight `qsa_k` grid + fold `KT` into `KBf`

## 7. Current implementation (verified)

`engine.rs:3216-3258` dispatches, for every QSA-full visit (`8` full layers per decode step):

| Mode | Pipeline spec | Grid | Purpose |
|---|---|---|---|
| `QKB=2` KBs | `[i,2]` | `(8, (n/4+3)*2, 8)` | one block per WG, 8 E-slices, writes `kps` partials |
| `QKB=3` KBf | `[i,3]` | `(8, n/4+3, 1)` | sum 8 partials, RMS, pack f16 → `kc` |
| `QKB=0` KT | `[i,0]` | `(8,1,1)` | append last ≤16 rows of each run to `kt` tail ring |

Arithmetic from the grid formula (not measured): `n=2` (`W=1`) → `(8,6,8)` = **384 KBs WGs**; `n=4` → 512; `n=8` → 640. Replay uses `segment_cb`'s `nb` key (`engine.rs:4357-4377`), and grids are baked into the command buffer; therefore a tight grid must be derived from the **recorded `nb`**, never from `tick_n` at replay time.

`qsa_k.comp`:

- `const uint SLICES = 8u;` (`:44`) drives `e0 = z*288`, `z = gl_WorkGroupID.z`, `kps` stride `SLICES*128` and the KBf sum `for (s<SLICES)` (`:113,124,132`). It is a plain const today, not a specialization constant.
- `b = (pos0>>2) + gl_WorkGroupID.y` for `QKB=2` (one block/WG); `b = (pos0>>2) + 2*gl_WorkGroupID.y + (t>>7)` for `QKB=1/3` (two blocks/WG) (`:89-94`). `act` guards `4b+3 <= pos_end` and `b < p.nblk`.
- `QKB=0` copies `r0 = nseq>16 ? i0+nseq-16 : i0 .. i0+nseq` from `p.x` to `kt[(pos&15)*NE]` with all 256 threads (`:74-85`). It must stay after KB* (ring-slot aliasing); only `qsa_k.comp` ever reads `kt` (verified by grep), so folding is safe with respect to the epoch-B siblings (`reltab`/`kvq`/`kv_tail` read `qkvr` outputs, not `kt`).

## 8. Design (ROI #15)

### 8.1 Tight, replay-safe block bound

For a run starting at `pos0` with `nseq` rows, the completed blocks are `b in [floor(pos0/4), floor((pos0+nseq)/4)]` with `4b+3 <= pos_end`; the count is exactly `floor((pos0+nseq)/4) - floor(pos0/4) <= ceil(nseq/4) <= ceil(nb/4)`. The existing `n/4+3` and the extra `×2` are slack, not needed. Therefore:

```rust
let nbnew = k.n.div_ceil(4).max(1);       // k.n == recorded nb; never tick_n at replay
// KBs: (8, nbnew, SLICES)       [was (8, (n/4+3)*2, 8)]
// KBf: (8, nbnew, 1)            [was (8, n/4+3, 1)]  -- one/two blocks per WG, surplus WGs exit via act
// KT standalone (non-sliced path): (8,1,1) unchanged
```

`kps` is a 64-entry ring (`blk & 63`) and `n <= 116` ⇒ `nbnew <= 29 < 64`; no aliasing change. Grid counts after the change (arithmetic): `n=2` 384 → **64** KBs WGs; `n=4` 512 → **64**; `n=8` 640 → **128**. Add `debug_assert!(nbnew <= 32)` on the sliced gate (which requires `n <= 116`, derived from `n/4+3 <= 32`; keep the guard).

### 8.2 `SLICES` as a specialization constant

```glsl
layout(constant_id = 2) const uint SLICES = 8u;   // was: const uint SLICES = 8u;
```

Host helper (boot-time, recorded CB-safe):

```rust
pub fn qsa_k_slices() -> u32 { /* CHERRY_QSA_KB_SLICES, default 8, clamp 1..=32 */ }
// boot ensure: 1152 % slices == 0 (dword-pair dim walk), kps bytes cover slices, QKB modes see the same value
```

Every `g.pipe("qsa_k", ...)` site (engine + `selftest.rs::qsa_k_case`) becomes `&[i, mode, qsa_k_slices()]`. **Default stays 8**: any other value changes the KBf partial summation order and needs the KL + 0/64 gate before it may be used; it is not part of the required win, only a consistency/tuning knob.

### 8.3 Fold `KT` into `KBf` (`QKB=4`)

New mode `4` = `KBf` epilogue **plus** the old `KT` tail copy, dispatched as `(8, nbnew, 1)` in the sliced path. Only workgroup `(run, wy=0)` performs the tail copy (one writer per run), with the exact existing loop and `r0` rule; all 256 threads participate in the copy, then the same threads continue into the KBf finalize (they write disjoint `kc` bytes and `red[]` LDS; no extra barrier is needed for the `kt` writes because no in-dispatch consumer reads `kt`). Keep `if (run >= 8u) return;` and `if (i0 >= n) return;` before the branch.

Sliced path becomes **2 dispatches** (`KBs`, `KBf+KT`); non-sliced path stays `KB` + standalone `KT` (no `KBf` there) — do not fold into prefill KB. Per decode step: **8 KT dispatches and 8 barrier epochs removed**; each remaining KBs dispatch also shrinks from 384/512/640 WGs to 64/64/128.

Host toggle: `CHERRY_QSA_KB_FOLD=0|1` (default `0` during development) and `CHERRY_QSA_KB_GRID=0|1` (default `0`), both read once at boot. `CHERRY_QSA_KB=0` continues to mean "old non-sliced shape" and is orthogonal. Use a 2×2 A/B matrix; do not compare a folded arm against a different replay cache state.

## 9. Host edits (ROI #15)

```rust
// inside `if let (Some(i), Some(qs)) = (qsa_full, c.qsa.as_ref())`
let sl = qsa_k_slices();
let nbnew = k.n.div_ceil(4).max(1) as u32;
let push = Push::new().p(nrm[1]).p(qs.kt.addr).p(qs.kc.addr).p(qs.w.addr).p(k.tick).u(qs.nblk).p(qs.kps.addr); // 56 B unchanged
if sliced {
    let pk = g.pipe("qsa_k", &[i as u32, 2, sl])?;
    let gy = if qsa_k_grid_tight() { nbnew } else { (k.n / 4 + 3) as u32 * 2 };
    rec.dispatch(g, &pk, &push, (8, gy, sl));
    // qsa_q / epoch boundary unchanged
    let mode = if qsa_k_fold() { 4 } else { 3 };
    let pkf = g.pipe("qsa_k", &[i as u32, mode, sl])?;
    let gyf = if qsa_k_grid_tight() { nbnew } else { (k.n / 4 + 3) as u32 };
    rec.dispatch(g, &pkf, &push, (8, gyf, 1));
    if !qsa_k_fold() {
        let pkt = g.pipe("qsa_k", &[i as u32, 0, sl])?;
        rec.dispatch(g, &pkt, &push, (8, 1, 1));
    }
} else {
    let pk = g.pipe("qsa_k", &[i as u32, 1, sl])?;
    let nyb = if qsa_k_grid_tight() { nbnew } else { (k.n / 4 + 3) as u32 };
    rec.dispatch(g, &pk, &push, (8, nyb, 1));
    let pkt = g.pipe("qsa_k", &[i as u32, 0, sl])?;
    rec.dispatch(g, &pkt, &push, (8, 1, 1));                            // unchanged
}
```

Assertions: `sl == 8` unless the KL gate has been run for another value; `nbnew*SLICES` writes stay inside the 64-block `kps` window; `kps` allocation in `qsa.rs:213` uses the same `SLICES`.

## 10. Shader edits (ROI #15)

In `qsa_k.comp`:

1. Replace `const uint SLICES = 8u;` with the spec constant (§8.2); keep every existing use of `SLICES` unchanged.
2. Extend the `QKB == 3u` branch header to `if (QKB == 3u || QKB == 4u)`, and insert immediately inside, before the `red[]` write:

```glsl
if (QKB == 4u && gl_WorkGroupID.y == 0u) {
    // exact old QKB=0 body: last <=16 rows of THIS run -> kt[pos & 15]
    const uint r0 = nseq > 16u ? (i0 + nseq - 16u) : i0;
    for (uint r = r0; r < i0 + nseq; ++r) {
        const uint pos = row_pos(p.tick, r);
        const uint64_t tw = kt + uint64_t(pos & 15u) * (NE * 4ul);
        const uint64_t xr = p.x + uint64_t(r) * (NE * 4ul);
        for (uint e = t; e < NE; e += 256u) F32(tw).v[e] = F32(xr).v[e];
    }
}
```

No `barrier()` added; `kt` and `kc`/`kps` are disjoint, and the full device barrier at group end orders the next visit's `KB` reads. Do **not** let `wy>0` WGs copy the tail. Keep `QKB=0` intact for the non-sliced path and for selftest A/B.

3. Update the file comment (`:1-18`) to document the tight bound and mode 4.

## 11. Selftest edits (ROI #15)

`selftest.rs::qsa_k_case` currently uses `ny = n/4 + 3` and separate `KBs → KBf`, `KT` fixtures. Extend it so every check runs **both** arms and compares bytes:

- Grid cases: `(nseq, pos0 mod 4)` ∈ `{1,2,3,4,5,6,7,8,116} × {0,1,2,3}`, 1–2 runs (including an absent run), legacy grid `(8,(n/4+3)*2,8)` vs tight `(8,ceil(n/4),8)`; require identical `kc` f16 bytes and identical `kt` f32 bytes, no canary writes, no dropped completed block.
- Fold cases: `QKB=3 + QKB=0` vs `QKB=4` at `(8,ceil(n/4),1)`; require the `kt` tail bytes (all 16 slots) and `kc` bytes bit-identical; exercise `wy>0` WGs to prove they do not write `kt`.
- Keep the existing run-0/run-1 f64 CPU key oracle (`maxabs ≤ 1e-2`, `shape = 0` expectation on the shipped fixture), the `b == nblk` canary, and the poison check.
- All `g.pipe("qsa_k", &[...])` calls pass the same `SLICES` value the engine will use; assert push length 56 B.
- `--filter ckpt` must remain 4/4 bit-identical: it byte-compares `kc`/`kt` across park/rewind/replay (`park.rs:281-358`), so it is the end-to-end guard that folding did not change indexer state.

## 12. Verification and A/B gates (ROI #15)

1. **G0**: build, `spirv-val` on `qsa_k.comp` (all modes), `shaderstats`: 0 spills / 0 scratch, record LDS/VGPR and dispatch count per step (`AUX_PROF=1` table).
2. **G1**: `selftest --filter qsa_qk` (new tight/fold byte-equality matrix, 0 mismatches), `--filter ckpt` (4/4 bit-exact), `--filter kv` (union/cache neighbors unaffected).
3. **G2**: `spec-check` 32k `deep32768` and `ref/long`, `--prompt 32000`/`300`, `--steps 64`, `--widths 0,1,3,5,7`: **0/64 mismatches**, identical accept lengths and greedy stream, for all four toggle combinations; no new `amdgpu` faults.
4. **G3 paired A/B**: under `flock`, fresh process per arm, ≥3 interleaved reps, medians:
   - `bench-ram 32768 --steps 64 --warm 8` for `(GRID,FOLD) = (0,0)` vs `(1,1)`, plus the isolated `(1,0)` / `(0,1)` cells to attribute the win;
   - `AUX_PROF=1 spec-check ... --widths 1,3` for the `n=2/4` grid effect, recording `prof qsa_k` and `prof sum` (this is where 384→64 WGs shows);
   - expect ~8 fewer dispatches + 8 fewer barrier epochs per step; `[INFERENCE]` no wall number is assumed.
   Accept only if the combined arm improves `bench-ram` by **≥ 0.05 ms/step (or ≥ 3 %)** and `W=1/3` by ≥ 0.05 ms/step, with no width regression > 0.05 ms, 0/64 mismatches, and byte-identical selftest/ckpt.
5. **G4**: kernel-kb record + LOG entry + ledger; default flip (`CHERRY_QSA_KB_GRID=1`, `CHERRY_QSA_KB_FOLD=1`) only afterward, in its own commit.

**Files touched (ROI #15):** `engine/src/engine.rs`, `engine/src/qsa.rs` (SLICES sizing assertion), `engine/src/selftest.rs`, `engine/shaders/qsa_k.comp`, `engine/LOG.md`, `kernel-kb/`.

---

## 13. Shared risks and rollback

- **Recorded CB replay**: all new knobs are boot-time spec constants / host toggles and all grids derive from the recorded `nb`. A per-visit push or a grid from `tick_n` will silently break replay (dead-end 2026-12-01 and `deadends.md:52`).
- **Occupancy**: ROI #14's 41,408 B LDS halves active WGs/CU for `attn_qsa_u`. If `shaderstats` shows a drop and the paired A/B is flat or slower, do not flip the default; the fallback in §2.2 is the only sanctioned way to keep the wider union.
- **Numerical order**: both ROIs must keep dot/FMA order, butterfly order, f16 pack order and KVarN `prev_vd` state machine. Any change that is not byte-identical in selftest requires KL (mean ≤ 1e-3, top-1 ≥ 97 %, 0 non-finite) plus 0/64 spec-check before it can ship.
- **Deep context**: union 8-row path is intentionally unavailable above 131,072 tokens; verify the `W=1..3` legacy arm at 131k/262k is unchanged (`mode=1` selftest + one `spec-check` spot run) so the new gate is not a silent regression.
- **Rollback**: `CHERRY_QSA_UNION=0/1`, `CHERRY_QSA_KB_GRID=0`, `CHERRY_QSA_KB_FOLD=0`, `CHERRY_QSA_KB_SLICES=8` restore shipped behavior without touching weights or KV state; no deploy, no `:8088` restart and no bundle regeneration until G4.

## 14. Definition of done

- [ ] Both ROIs compile (`glslc`, `spirv-val`, release build, lib tests) with 0 warnings.
- [ ] `shaderstats`: 0 spills / 0 scratch; exact LDS numbers recorded (32,844 / 41,408 / qsa_k unchanged); occupancy decision documented.
- [ ] `selftest --filter kv`, `qsa_cache`, `qsa-cache-miss`, `qsa-cache-collide`, `qsa_qk`, `ckpt`: 0 FAIL / 0 mismatches / bit-exact `kc`/`kt`.
- [ ] 32k `spec-check` widths `0,1,3,5,7`: 0/64 mismatches at every width for both arms; greedy streams identical.
- [ ] Paired `W=5,7` timing A/B (ROI #14) and paired `bench-ram 32768` A/B (ROI #15) with medians, ≥3 interleaved fresh-process reps; thresholds in §6/§12 met.
- [ ] Two kernel-kb records + two LOG entries with exact commands, medians, spills/LDS and verdict; default flips only in separate commits.
