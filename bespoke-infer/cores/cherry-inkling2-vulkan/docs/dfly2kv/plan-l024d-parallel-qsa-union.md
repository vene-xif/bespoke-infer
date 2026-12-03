# L-024d · parallel QSA union metadata + attn_qsa_u micro-tuning — implementation spec

Baseline: HEAD `dbc9527` (L-024c, REJECT-on-speed; `CHERRY_QSA_UNION` default OFF).
Files: `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/qsa_union.comp`, `.../attn_qsa_u.comp`.
Evidence (32k, W=3, RX 6900 XT, `engine/LOG.md` L-024c): baseline `attn_qsa` **7.738 ms/round**;
union arm `qsa_union` **21.160** + `attn_qsa_u` **5.906** + window `attn_qsa` **1.047** = 28.112 (3.63x slower).

## 0 · Ground facts (verified at HEAD)

- `qsa_union` is dispatched **once per full-slot visit, grid (1,1,1)** (`engine.rs:2033-2039`), 8 full layers
  → 8 dispatches/verify-round. `qsa_ctx = min(fit_pre, 262144/PAGE)*PAGE` (`engine.rs:1038`) pins
  `p.nblk = 65536` even at a 32k frontier. Thread 0 serially does: 2048-word count pass, 2048-word emit
  pass × 32 bits (= 65,536 block probes), plus 2048 scalar `sel` loads → **2.645 ms/dispatch** = 21.16/8.
- Defaults: `kblk = 512` (`qsa.rs:from_env`), gate `kblk ≤ 1024` + same-seq rows 2..4 (`engine.rs:2878-2896`)
  → `max_entries = 4k+64 = 2112`, `nu ≤ ceil(2112/32) = 66 ≤ nch_cap = 69` (`QSA_UNION_UC=32`, `engine.rs:148-151`).
- Real distinct-block count never exceeds `nrow·kblk ≤ 4·1024`; with `kblk=512`, `U ≤ 2048 < 2112`
  → the `max_entries` clamp is **defensive only** (keep it, it can never trigger on gated inputs).
- Host contract that MUST NOT change: push 48 B `(sel,uhead,qargs,tick | nblk,k,slot,nrow)`, grid (1,1,1),
  `uhead.v[0]=U`, `uhead.v[1]=nu`, entries `(rowmask<<16)|block` at `v[8..]` ascending, `qargs=(nu,8,1)`,
  fail-closed zero header + `qargs=(0,8,1)`; host `rec.barrier(g)` already orders consumer `attn_qsa_u`
  (indirect dispatch, `engine.rs:2042-2052`).
- `attn_qsa_u` LDS: QS 6144 + S 6144 + VT 8192 + acc2 6144 + red 192 + AM 512 + VAD 1024 + VSC 512 =
  **28,864 B** (2 WG/CU at the 32 KiB design cap; wave64 pinned via `required_subgroup_size(64)`, `gpu.rs:414`).

---

## 1 · Stage 24d-A: parallel `qsa_union.comp` (replace the thread-0 scan)

### 1.1 Design (single WG, 256 threads, all barriers on uniform control flow)

LDS: `bm[4][2048]` uint (32,768 B, kept) + `cs[256]` uint (1,024 B chunk sums) + `cs2[4]` uint +
scalars `wmax`, `sU`, `snu` → **≈ 33.8 KiB**. This is legal: `qsa_union` is a one-WG kernel serialized
by the host pipeline barrier; the ≤32 KiB / 2 WG-CU rule applies to `attn_qsa_u` only. AMD
`maxComputeSharedMemorySize` is 64 KiB on GCN4 and RDNA; keep total ≤ 40 KiB forever.

Phases (thread `t = gl_LocalInvocationID.x`):

0. **Guard (uniform).** Keep the existing predicate verbatim (`nrow∉[2,4]`, `nblk==0||>65536`,
   `k==0||>65536`, `slot≥8`). It is a pure push-constant function → all 256 threads take the same
   branch; thread 0 writes the fail-closed header/args, **all threads `return`** (no barrier on this path).
1. **Zero.** `for i=t; i<nrow*2048; i+=256 → bm[i>>11][i&2047]=0;` + `if(t==0) wmax=0;` — rows ≥ `nrow`
   never get bits, so only `nrow` rows need clearing (16 LDS stores/thread at nrow=2, 32 at 4). `barrier()`.
2. **Parallel sel→bm gather + frontier probe.**
   ```glsl
   const uint total = nrow * p.k;                  // ≤ 4*65536 = 262144, uint-safe
   for (uint i = t; i < total; i += 256u) {
       const uint r = i / p.k, j = i - r * p.k;    // r < nrow ≤ 4
       const int b = I32(p.sel + (uint64_t(r) * 8u + p.slot) * uint64_t(p.k) * 4ul).v[j];
       if (b < 0 || uint(b) >= p.nblk) continue;   // same addressing + bounds as the shipped kernel
       atomicOr(bm[r][uint(b) >> 5u], 1u << (uint(b) & 31u));   // ds_or_b32; idempotent, commutative
       atomicMax(wmax, uint(b));                   // active-word frontier, data-derived (no new push arg)
   }
   ```
   `barrier()`. Non-uniform indices over a `buffer_reference` emit **vector** loads → the parallel form also
   removes the thread-0 scalar-load chain (the `common.glsl` GU32 hazard comment applies to *uniform-index
   scalar* loads; the shipped `attn_qsa` reads the same `sel` through `I32` and is accepted — keep `I32`).
3. **Active words.** Uniform read: `awords = (wmax >> 5u) + 1u` (init `wmax=0` covers all-invalid `sel`:
   1 word scans empty → U=0; `≤ 2048` since `b < 65536`). At a 32k frontier `nblk_g ≈ 8192` → `awords ≈ 256`,
   i.e. **1 word per thread**, never the full 2048. `awords ≤ words = (nblk+31)>>5` holds by the gather bound.
4. **Per-chunk counts + parallel chunk scan.** Thread `c` owns the contiguous word range `[8c, 8c+8)`
   (256×8 = 2048 ≥ words). Contiguous ownership is what makes emission order bit-identical without a
   full per-word prefix array:
   ```glsl
   uint run = 0u;
   for (uint w = 8u * c; w < min(8u * c + 8u, awords); ++w) {
       uint all = bm[0][w] | bm[1][w] | bm[2][w] | bm[3][w];
       run += bitCount(all);
   }
   cs[c] = run;
   uint s = subgroupInclusiveAdd(run);                 // in-wave prefix over cs
   if (subgroupElect()) cs2[gl_SubgroupID] = s;
   barrier();                                           // cs2 has 4 entries (wave64)
   if (t == 0u) { uint b = 0; for (uint q = 0; q < gl_NumSubgroups; ++q) { uint e2 = cs2[q]; cs2[q] = b; b += e2; }
                sU = min(b, max_entries); snu = (sU + UC - 1u) / UC; }   // U clamp kept defensive
   barrier();                                           // cs[c] = exclusive chunk base after fix-up:
   // chunk base = cs2[gl_SubgroupID] + s - run   (fold into cs[c] or recompute in phase 6)
   ```
   (`subgroupInclusiveAdd` is core in the required `GL_KHR_shader_subgroup_arithmetic`; 4 subgroups pinned.)
5. **Parallel emission — bit-identical to the old order (word-major, bit-ascending).**
   ```glsl
   uint pos = chunk_base;                              // saturated running cursor
   for (uint w = 8u * c; w < min(8u * c + 8u, awords); ++w) {
       uint all = bm[0][w] | bm[1][w] | bm[2][w] | bm[3][w];
       while (all != 0u) {
           const uint bit = findLSB(all);              // core GLSL
           all &= all - 1u;
           if (pos < sU) {
               uint rm = 0u;
               for (uint r = 0u; r < nrow; ++r) rm |= ((bm[r][w] >> bit) & 1u) << r;
               const uint block = w * 32u + bit;       // < nblk by the gather bound; keep guard if(audited)
               U32(p.uhead).v[8u + pos] = (rm << 16u) | block;
           }
           if (pos < max_entries) ++pos;               // saturation ⇒ no wraparound, no writes past cap
       }
   }
   barrier();
   ```
   Bit set in `all` ⇒ bit set in some `bm[r][w]` ⇒ `rm ≠ 0`; `block ≥ nblk` is unreachable after the gather
   guard. The old kernel's `rowmask == 0` / `8u+pos < 8u+max_entries` checks were dead; drop them
   (no behavior change). `nrow` here is WG-uniform.
6. **Tail clear (NEW guard — fixes an L-024c latent fault).** Entries `[U, 32·nu)` of the last chunk are
   never written, so `attn_qsa_u` (which reads every `j < NK` entry of every dispatched chunk `c < nu`)
   consumes **stale entries from earlier layers/rounds**: stale `(rmask,b)` pass `rmask≠0 ∧ b<nblk ∧
   key<kme` and contaminate per-chunk softmax with history-dependent keys. The selftest hides this
   (fresh zeroed arena; scan fixture uses U=7 ≤ one chunk with no prior dirt). This is a prime suspect
   for the unstable `deep32768` spec-check variance recorded in L-024c.
   ```glsl
   for (uint i = 8u + sU + t; i < 8u + 32u * snu; i += 256u) U32(p.uhead).v[i] = 0u;
   barrier();
   ```
   Zero ⇒ `rmask==0` ⇒ `attn_qsa_u` already skips the slot (`S` stays `-1e30`, `VSC` stays `0xFFFFFFFF`).
   This is the **only intentional deviation from the old kernel's byte output**; it is bit-exact against
   the CPU/per-row oracle (the oracle is the product), strictly safer than leaking stale masks.
7. **Header.** Thread 0: `uhead.v[0]=sU; uhead.v[1]=snu; qargs.v[0]=snu; v[1]=8; v[2]=1;` — still written
   **after** all entry stores (same relative order as L-024c; the host pipeline barrier carries it).

Barrier count: 6 (≈ µs). Cost/thread at 32k: ≤8 gather iters + 1 count word + ≤8 emitted entries +
≤1 tail store. **Predicted 10–30 µs/dispatch → 0.08–0.24 ms/round over 8 dispatches** (includes ~5 µs
launch); the old 2.645 ms/dispatch is gone. Zero new global traffic beyond `sel` reads + `uhead`/`qargs`
writes that already existed.

### 1.2 Bounds-safety table (every index, every guard)

| Write/read | index range | guard | bound source |
| --- | --- | --- | --- |
| `bm[r][w]` | r<4, w<2048 | `nrow≤4`, `b<nblk≤65536` in guard+gather | push guard (unchanged) |
| `sel[...]` | same bytes the shipped kernel read | `b<0 ∥ b≥nblk → continue` | `sel` slice = `8·4·k` i32 |
| `cs[c]`, `cs2[q]` | c<256, q<4 (wave64 pinned `gpu.rs:414`) | static | local_size 256 |
| `uhead.v[8+pos]` | pos<sU≤2112 | saturation `pos<max_entries` | host alloc `8·(8+4·(4k+64))·4` |
| tail clear | `8+sU … <8+32·snu` ≤ 8+2144? **no**: snu=ceil(sU/32) ⇒ 32·snu < sU+32 ≤ 2144; host cap 2112+8 → clamp loop bound `min(8+32·snu, 8+max_entries)` | defensive | same |
| `qargs.v[0..2]` | 3 u32 | static | 12 B alloc |

No `sU=0` special case: loop bounds and `attn_qsa_u`'s `c >= nu` gate (`nu=0` → indirect x=0) close it.
Determinism: `bm` is a set (idempotent `atomicOr`); per-word `cs`/emission are deterministic functions of
`bm`; `findLSB` walk is deterministic ⇒ byte-identical across repeats **and** across differing prior
`uhead` dirt (new, guaranteed by phase 6).

### 1.3 Invariants preserved
Same push layout (48 B), grid, host record path, `uhead`/`qargs` semantics, fail-closed branch, entries
ascending with identical `(rowmask<<16)|block` encoding, header written last. `engine.rs` change: **none**
for 24d-A (T3 below is the only file with more than the two shaders touched).

---

## 2 · Stage 24d-B: why `attn_qsa_u` = 5.906 ms, and safe tweaks

### 2.1 Analysis (measure U first — no blind tuning)
Union decodes `U` keys/layer×8 groups vs baseline `4·kblk = 2048`/row-set: byte floor ratio = U/2048.
Measured 5.906/7.738 = 0.763 ⇒ **U ≈ 1560** (≈24% inter-row overlap at 32k, W=3). So the kernel is
already ≈ at its dedup byte floor: the remaining gap to floor is barrier/LDS overhead + decode latency,
not decode volume. Expect only single-digit-to-~15% from micro-tuning; the chain win is already
`5.906+1.047 = 6.953 < 7.738` **once qsa_union is parallel** (target chain ≤ 6.1 with B below).
Zero-GPU measurement first: extend `tools/qsa_sel_replay.py` to histogram `|∪ sel[r]|` per (layer, round)
from replayed selection — pins U without a run.

Barrier math (phase 3, nrow=4, NK/16=8 subs): `1 VT + 2 per row` = **72 barriers/WG-chunk**, plus LDS
bank aliasing on `VT` (row stride 128 floats = 0 mod 32 banks → same-bank across `grp`).

### 2.2 T1 — phase-3 barrier batching (**bit-exact, +0 B LDS**)
Hoist the per-row double barrier out of the `r` loop; keep one `acc2` buffer:
```glsl
for (uint sub = 0; sub < NK / 16u; ++sub) {
    /* stage VT[grp] */             barrier();          // VT published
    for (uint r = 0; r < nrow; ++r) { /* a[h][e], shuffleXor 16/32 fold,
                                         same writer predicate (t&16)==0 && ...
                                         acc2[gl_SubgroupID][l][h*8+e] = a[h][e]; */ }
    barrier();                                            // all rows' acc2 published
    if (t < 48u) for (uint r = 0; r < nrow; ++r) { o = Σ_w acc2[w][l2][h2*8+e]; outacc[r][e] += o; }
    barrier();                                            // next sub's acc2 writes
}
```
72 → 24 barriers/WG-chunk. Bit-exact: writer predicate, fold order, per-`r` sub-ascending `outacc`
accumulation and the exact readout arithmetic are unchanged; only the write/read interleaving is
serialized more, never reordered. LDS stays 28,864 B.

### 2.3 T2 — VT row pad 129 (**bit-exact, +64 B → 28,928 B ≤ 32 KiB**)
`shared float VT[16][129]` breaks the stride-128 bank alias (`bank = (g + 8l + e) mod 32`, worst-case
2-way vs current ~8-way) on both stage and readout. Values untouched ⇒ bit-exact. All indexing
(`VT[grp][8l+e]`) unchanged except the declaration.

### 2.4 T3 — UC 32→40 (**NOT bit-exact reduction order; separate gated experiment**)
NK 128→160: phase-1 occupancy 128/256→160/256 threads, 20% fewer WG chunks, QS staging amortized.
LDS 30,912 B (≤ 32 KiB ⇒ 2 WG/CU holds); `NK/16 = 10` subs; `NK/4 = UC` entries ✓. Touchpoints (must move
together or fail closed): `qsa_union.comp #define UC`, `engine.rs QSA_UNION_UC`, `g.pipe("attn_qsa_u",
&[..., 32, 4])` spec, recompute `nch_cap = ceil(2112/40)+3 = 56` (window writes `nu..nu+2`, merge folds
`nu+3` — unchanged contracts, smaller grid). Chunk-max boundaries move ⇒ fp reassociation vs both
L-024c build and reference ⇒ gate = spec-check 0-mismatch on ref/long + deep32768 band + parity ≤1e-6.
**Rejected: UC=64** (37,056 B > 32 KiB → 1 WG/CU, breaks the occupancy rule) and **UC=48** (32,960 B, over).
**Rejected: split-key phase 1 (2 threads/key)** — partial-sum reassociation, not bit-exact, and does not
reduce VRAM bytes on a byte-bound kernel. **Rejected: VT[32] two-key-per-barrier staging** (LDS +8 KiB).
Do T1+T2 only if U confirms ≈ floor: they buy barrier/latency slack, not bytes.

---

## 3 · Gates (exact; run in order, stop on first FAIL)

**G0 — compile + validate (zero GPU, zero cargo):**
```sh
cd bespoke-infer/cores/cherry-inkling2-vulkan/engine
glslc -O --target-env=vulkan1.3 -Ishaders -o /tmp/qsa_union.spv   shaders/qsa_union.comp
glslc -O --target-env=vulkan1.3 -Ishaders -o /tmp/attn_qsa_u.spv  shaders/attn_qsa_u.comp
spirv-val --target-env=vulkan1.3 /tmp/qsa_union.spv && spirv-val --target-env=vulkan1.3 /tmp/attn_qsa_u.spv
spirv-dis /tmp/qsa_union.spv | grep -E 'LocalSize|Offset'   # LocalSize 256; push offsets 0/8/16/24/32/36/40/44 (48 B)
```
Reflection checks: `qsa_union` push total 48 B unchanged; Workgroup arrays sum ≤ 40,960 B (`qsa_union`,
target ≈33,804) and ≤ 32,768 B (`attn_qsa_u`: 28,864 unchanged; 28,928 with T2; 30,912 with T3);
`attn_qsa_u` spec combos = shipped `[KQ,VQ,0,0,32,4]` (+`[...,40,4]` only if T3 lands).

**G1 — build:** `cargo build --release -p cherry-inkling2-vulkan -p bespoke-shell`.

**G2 — `selftest --filter kv` → 0 FAIL.** Extend `qsa_union_scan_case` (`selftest.rs:1575`), reusing
`run(nrow, nblk)` with k=128:
- *A/B tail:* run dense U=256 (4 rows × 64 disjoint blocks, nblk=256, nu=8), then the existing U=7 rows
  (nblk=64) → assert `uhead.v[15..39] == 0` and `v[8..14]` == oracle entries. **Old kernel fails this case.**
- *Sparse frontier:* rows `{0,31,32,63}`, `{64,4095}`, `{4096}`, `{65535}` with `run(4, 65536)` →
  assert U=8 exact entries (exercises `wmax`→awords=2048, `findLSB` edges 31/0, chunk boundaries).
- *Empty:* all `-1` → `U=0, nu=0, qargs=(0,8,1)` on dirtied `uhead`.
- Keep existing: repeat determinism (now byte-identical **including tail**), nrow 1/5 fail-closed,
  OOB `b=nblk` drop, block-65535 top-bit case. `qsa_union_case` 7-format parity must stay ≤1e-6.

**G3 — correctness end-to-end (GPU):** `spec-check ... --prompt 300|2040 --steps 64 --widths 0,3
--draft intuit` → 0 mismatches both arms; `deep32768 --prompt 32000` run union=0 arm first, then union=1:
mismatch counts must fall inside the union=0 empirical band (the recorded `qsa_sel` tie-order instability
is a **separate D-DET prerequisite**; tail-clear is expected to shrink but not cure it).
`journalctl -b -k` since run start: zero `amdgpu` fault/timeout/reset/device-loss lines.

**G4 — AUX_PROF A/B (32k, W=3, 64 emitted tokens, two interleaved runs per arm, histogram-converted
medians — same protocol as L-024c):**
- `qsa_union` ≤ **0.200 ms/round** (hard; predicted 0.08–0.24, 8 dispatches) — the 100x+ gate vs 21.160.
- `attn_qsa_u` ≤ **5.906** (no regression); T1/T2 arm target ≤ 5.6.
- window `attn_qsa` ≈ 1.047 (unchanged); chain total ≤ **7.738** → L-024 deployment precondition finally met.
- total GPU ≤ 32.978 and wall ≤ 41.271 vs union=0 (must no longer be 1.6x/1.5x).

**G5 — default flip** (all above green; plus D-DET deterministic selection green **or explicit owner
waiver** — L-024c verdict names it as a reopen condition): `engine.rs:2895`
`map_or(false, |v| v == "1")` → `map_or(true, |v| v != "0")` (the `CHERRY_QSA_SHORT` opt-out idiom);
replay key already carries the bit; LOG.md `## L-024d` entry with the A/B table; kernel-kb record
`records/2026-11-XX_l024d-parallel-qsa-union_attemptNN.md` (verdict + U histogram); no bundle
regeneration / no `:8088` restart until G0–G4 green twice.

**Rollback:** shader-local; a regressed arm is a single-commit revert (`qsa_union.comp` byte-restores the
serial kernel; host path is untouched in 24d-A).

## 4 · Out of scope (do not sneak in)
Selection-quality work (overlap ⇒ U), D-DET selection determinism, `qsa_sel` tie ordering, host-side
`uhead` per-layer buffering, UC other than {32, 40}, anything in `attn_qsa_merge` / window path,
prefill (`!pf` gate unchanged), `nrow>4`, `kblk>1024`.
