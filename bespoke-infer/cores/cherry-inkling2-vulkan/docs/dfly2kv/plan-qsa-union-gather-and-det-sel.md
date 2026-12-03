# L-022 Blueprint: Deterministic `qsa_sel` Tie-Break + Union-Gather QSA Verify (spec=2, 32k–131k)

Read-only design mission, 2026-11-28. Zero GPU / zero cargo / zero edits in the repo were performed;
every claim below cites source. The executor runs everything on the RX 6900 XT after `omp-cc-worker`
releases the card. All paths relative to `bespoke-infer/cores/cherry-inkling2-vulkan/`.

## Evidence base (verified by reading)

- `engine/shaders/qsa_sel.comp:131-146` — both emission passes write `sel[]` with
  `atomicAdd(s_out, 1u)`; pass 4 (ties `key16 == thresh`) decides **which** tied blocks are kept by
  atomic arrival order. `engine/LOG.md:1993-2001` measures this as 0.396 / 0.596 / 0.693 max|dlogit|
  across three `spec-check --prompt 2040` runs (0 mismatches — the token stream survives, the
  bit-identity does not), and the `park-check` control failing with QSA forced on (0.0007–0.13 drift).
  The 2052 crossover is the L-021b short-bypass boundary (`pos < 4*kblk = 2048` runs dense attn3).
- `kernel-kb/records/2026-11-28_qsa-spec2-short-bypass_attempt01.md`: at 32k `AUX_PROF` W=3,
  `attn_qsa` = **4.49 ms/step** (rows × 512-block host-RAM gather), `qsa_sel` 0.19, GPU sum 20.99,
  W=3 wall 27.5 ms/step. Rows-fastest grid neutral (4.41); row-0 `sel[]` sharing −45 % but 8/12
  greedy mismatches → rejected. Union sharing must keep **per-row** key sets.
- Pipelines force `required_subgroup_size(64)` (`src/gpu.rs:414`): a 256-thread workgroup is exactly
  **4 subgroups** (`NSUB = gl_NumSubgroups == 4` in the shaders). `subgroupExclusiveAdd`/
  `subgroupAdd`/`subgroupElect` are core GLSL 460 and already used (`attn_qsa.comp` phase 2/3).
- Dispatches in one recorded command buffer sequence today without explicit per-dispatch barriers
  (the `qsa_q → qsa_score → qsa_sel → attn_qsa` chain at `src/engine.rs:1988-1999` proves it) — new
  kernels rely on the same RADV dispatch serialization, no extra barriers.
- Pool geometry (`shaders/kv.glsl`): pages 256 tokens; block-format cell = `kv_db+kv_sb` per (kvh, idx)
  (q8_0: 128+8 B/row; scales in a tail region); KVarN page plane = 16 tiles of 128 keys
  (`2048*N + 1024` B). The pool base may be pinned **host** RAM (`Cache.base` is a plain address).
  `attn_qsa` sources per key: pool (< sealed) / bf16 tail ring [sealed, base) / batch planes (≥ base).
- `sel` is allocated in the host-visible `warena` (`src/qsa.rs:121`, `[row][slot][K] i32`) — probes can
  read it back for determinism checks.

---

# Part 1 — Deterministic tie-break in `qsa_sel.comp` (design **D-DET**)

## 1.1 Principle

Both emission loops (strictly-above `>` and tie `==` passes) already walk the score row in
**ascending block-id order at the workgroup level**: iteration `u` covers blocks
`4*(t + 256u) .. +3`, and every block of iteration `u` is id-lower than every block of `u+1`.
So an exclusive prefix sum of the per-iteration qualifying counts, scanned in **thread-id order**
(= block-id order within an iteration), turning `atomicAdd` into a deterministic rank, emits

1. all strictly-above blocks in ascending block-id order, then
2. exactly `K − above_count` tie blocks, **lowest block ids winning** — a fixed, spec'd tie rule
   (Strata-style "first K by (key desc, id asc)").

The selected SET is identical to the atomic version for the strictly-above part (its count is always
`< K`: `s_cnt + acc2 < s_cnt + rem = K` from the histogram scans); only the tie-bin composition
changes, deterministically. No extra row scan: the scan rides the existing vec4 passes.

## 1.2 Exact GLSL patch

Replace `shared uint s_out;` with:

```glsl
shared uint s_pre;       // emitted count before this iteration (uniform at every barrier)
shared uint ssw[2][4];   // per-subgroup qualifying counts, parity double-buffered
```

`if (t == 0u) { ... s_thresh = (hi_bin << 8) | lo; s_out = 0u; }` → `s_pre = 0u;`.

Replace the pass-3 (`> thresh`) loop body's four `atomicAdd(s_out, …)` lines with:

```glsl
    uint par = 0u;
    for (uint b4 = t; 4u * b4 < nblk_g; b4 += 256u) {
        // ... identical vec4 load + key16 as today (L-021c tail-quad guards unchanged) ...
        uint m = 0u;
        if (bx && kx > thresh) m |= 1u;
        if (by && ky > thresh) m |= 2u;
        if (bz && kz > thresh) m |= 4u;
        if (bw && kw > thresh) m |= 8u;
        const uint c = bitCount(m);
        const uint excl = subgroupExclusiveAdd(c);            // wave-scoped exclusive scan (wave64)
        if (subgroupElect()) ssw[par][gl_SubgroupID] = subgroupAdd(c);
        const uint mypre = s_pre;                              // uniform: s_pre written only between barriers
        barrier();
        if (t == 0u) s_pre = mypre + ssw[par][0] + ssw[par][1] + ssw[par][2] + ssw[par][3];
        uint i = mypre + excl;
        for (uint w = 1u; w <= gl_SubgroupID; ++w) i += ssw[par][w - 1u];   // subgroups before mine (<= 3 LDS reads)
        if ((m & 1u) != 0u) { if (i < K) I32(selb).v[i] = int(b);         ++i; }
        if ((m & 2u) != 0u) { if (i < K) I32(selb).v[i] = int(b + 1u);    ++i; }
        if ((m & 4u) != 0u) { if (i < K) I32(selb).v[i] = int(b + 2u);    ++i; }
        if ((m & 8u) != 0u) { if (i < K) I32(selb).v[i] = int(b + 3u);    ++i; }
        par ^= 1u;
        barrier();
    }
```

Race argument: `mypre` is captured before the first barrier of each iteration, so the `t == 0`
`s_pre` update is ordered after every read of it; iteration `u+1` writes `ssw[par^1]` while a slow
thread may still read `ssw[par]` — different parity, safe; the next `mypre` read is after the closing
barrier, which orders it after the update. Pass 4 is the identical loop with `== thresh`, continuing
the same `s_pre`. The tail pad becomes `for (uint k = s_pre + t; k < K; k += 256u) I32(selb).v[k] = -1;`
(existing trailing barrier already orders the final `s_pre`). Update the header comment: emission is
"strictly-above ascending, then threshold-bin ties ascending (lowest block id wins)".

**Semantics preserved**: dense case (`nblk_g <= K`) untouched; `thresh == (hi<<8)|0` never matches
bin-0 zeros (keys are `hi<<8 ≠ 0` for emitted entries); padding lanes (`bx..bw`) never counted;
ties beyond K dropped exactly as the atomic `i < K` guard did; pass 1/2 histograms untouched
(their `atomicAdd` order never affected totals).

## 1.3 Cost

- LDS: +40 B (`ssw[2][4]` + scalar). `hist[4][256]` = 4 KiB still dominates; occupancy unchanged.
- ~+10 VGPR (mask, counts, scan temps). No extra row scan, no extra dispatch.
- Barriers: +2 per iteration per emission pass. Iterations = `ceil(nblk_g/1024)`: 3 @2k, 8 @32k,
  32 @131k. A 4-wave LDS barrier ≈ 60–150 ns → **≈ +3 µs/step at 32k, ≈ +20 µs at 131k** against a
  0.19–0.30 ms `qsa_sel` and a 4.49 ms `attn_qsa`. Negligible.

## 1.4 Selftest + gates (D-DET)

1. **selftest** (`src/selftest.rs`, extend `qsa_sel_case` at :1525): fixture with engineered ties
   (e.g. 600 blocks, K = 512: 60 blocks scored 2.0, 500 blocks at one identical 0.5 score straddling
   two waves) → dispatch twice into two slices; assert (a) byte-identical `sel[]`, (b) the CPU-expected
   list = 60 high ids ascending + the 452 lowest tie ids ascending + −1 pad. Gate: 0 FAIL
   (`cherry-inkling2-vulkan selftest --device 03:00.0`).
2. `CHERRY_QSA=$IDX cherry-inkling2-vulkan spec-check ref/long --prompt 300  --steps 64 --widths 0,3 --draft intuit` → unchanged **0.00e0**.
3. Same at `--prompt 2040` and `--prompt 2060`: 0 mismatches, 0 non-finite, max|dlogit| == **0.00e0**
   (replaces the logged 0.40–0.69 / 0.13–0.16 deviation), and **three repeats at 2040 print the
   identical dlogit** (today: 0.396/0.596/0.693) — the cross-run determinism gate.
4. `park-check ref/long --ctx 2048,16384` with `CHERRY_QSA` **set** (the L-021c control that failed
   0.0007–0.13): now **12/12 bit-identical**.
5. `spec-mt g2/deep131072 --steps 64 --width 3 --draft intuit` 6/6; `state-check ref/long` 8/8;
   `AUX_PROF=1` cell: `qsa_sel` delta ≤ +30 µs at 32k.
6. Selection-set oracle (the tie rule changed the set at near-ties): `sparse-probe deep131072
   --modes dense,qsa` KL/top-1 must land inside the recorded L-017b envelope (mean 0.025 / top-1
   0.875 ± noise); update `tools/qsa_sel_replay.py` to the new tie rule and require bit-match on
   dumped score rows.
7. kernel-kb record `records/2026-11-28_qsa-det-tiebreak_attempt01.md` + LOG.md entry + bundle
   regeneration (the sel bits change → every QSA bundle regenerates; that is the point).

Rollback: `git revert` the one shader + selftest hunk (no buffer/push/ABI change — D-DET is
self-contained in `qsa_sel.comp`).

---

# Part 2 — Union-gather `attn_qsa` for verify rows (design **D-UNION**)

## 2.1 Why the naive forms fail, and what "bit-exact" can mean

- Row-0 sel sharing (L-021b): −45 % but wrong key sets → 8/12 mismatches. Union keeps per-row sets.
- Reordering a row's per-key arithmetic changes FP bits, and verify-row logits must match the
  greedy (n=1) path closely: today they match **exactly** once D-DET lands (identical kernels,
  identical sel). Any union kernel that shares one K/V load across rows necessarily groups that
  row's reduction partials differently — a *fixed* per-config re-association. So the honest contract is:

  > **D-UNION is exact in every key, every dot product, every exp weight, every max, and every
  > source byte** — it differs from per-row `attn_qsa` only in the summation grouping of `lsum`
  > and the merge fold (chunk boundaries), i.e. deterministic reduction noise ~1e-6–1e-7, never a
  > key-set change. Token streams must stay identical across every spec gate; determinism
  > (`park-check`) is exact.

  (A raw-VRAM-staging variant that keeps today's per-row trees byte-for-byte exists — §2.7 Plan C —
  but is bit-exact only for block-format pools, not KVarN tiles; it stays a tuning option.)

- Greedy is untouched: the union path arms only for `2 <= k.n <= 4`; n=1 runs today's `attn_qsa`
  unchanged, so the W=0 oracle stream and its 0.00e0 property are structurally preserved.

## 2.2 Architecture (one visit of a full-attention slot, decode batch 2..4 rows, `qsa_chain`)

```
qsa_sel(+bitmap writes) → qsa_union → [dispatch_indirect] attn_qsa_u(nu,8,1) → attn_qsa(wonly)(3,8,n) → attn_qsa_merge(+uhead)
```

1. **`qsa_sel.comp` (1-line growth)**: push gains `ubit`; after the pad loop each row workgroup
   writes its selection into a per-row bitmap: `for (uint k = t; k < K; k += 256u) { const int b =
   I32(selb).v[k]; if (b >= 0) atomicOr(U32(p.ubit + uint64_t(r) * (p.nblk >> 5) * 4ul + uint((uint(b) & 31u) >> 2) * 4ul), 1u << (b & 31)); }`
   (order-free: bitsets are order-invariant; **requires D-DET** for a deterministic set). Dense
   (`nblk_g <= K`) rows also write their bits (the union kernel runs regardless of which path selected).
2. **`qsa_union.comp`** — ONE workgroup, 256 threads, per visit (grid (1,1,1), depth-independent):
   - scans the `nrow × ceil(nblk_g/32)` bitmap words (`≤ 4 × 2048` words @131k; 8 word-chunks);
   - for each word: `all = or_r ubit[r][w]`; walks its set bits ascending; per-bit row mask
     `=(or_r bit<<r)`; counts via `bitCount`, positions via the §1.2 subgroup-scan pattern → emits
     `uhead[8 + pos] = (row_mask << 16) | block` — **ascending block-id order, fully deterministic**
     (block ids < 65536 fit 16 bits; mask 8 bits);
   - writes `uhead[0] = U`, `uhead[1] = nu = ceil(4U / U_C)` and the 12-byte indirect dispatch args
     `(nu, 8, 1)` into a BAR scratch slice; re-zeroes every bitmap word it consumed (no separate
     zeroing dispatch; first visit's memory is zeroed once at `Qsa::new`);
   - cost: 8 chunks × (nrow loads + one 256-scan + 2 barriers) ≈ 10–25 µs; × 8 visits ≈ 0.1–0.2 ms/step.
3. **`attn_qsa_u.comp`** — grid `(nu, 8, 1)` **indirect**, spec constants `(KQ,VQ,KVB,VVB, U_C=128, NROW=4)`.
   Workgroup `(c, g)` handles union keys `[c*U_C, +U_C)` (4 keys per `uhead` entry) for **all rows**,
   writing today's attn3-shape partials at `((r*8+g)*NCH_TOT + c)*392` (`NCH_TOT` from push, host
   worst-case constant; see §2.4 for the merge). Per-row tables built in the prologue (no ridx buffer):
   `uent[]` = chunk's packed entries into LDS; `cnt_r` = count of row r's valid keys below the chunk
   (`valid(r,u) = mask-bit r && 4*b+3 < kme_r`, tail-cut `max(0, min(4, kme_r-4b))` at the straddle),
   and `rmap[r][u_local]` = row-r compact slot rank for phase 2/3. Per-row inputs (`pos_r, base_r,
   r0_r, pt_r, kme_r`) exactly as `attn_qsa.comp` derives them; `sealed` is per (seq, slot) — identical
   for all rows of the MB.
   - **phase 1 (K)**: for each 16-key sub-chunk: stage the **decoded K rows into LDS** `ST[16][128]`
     f32 by running `attn_qsa`'s per-key loaders verbatim (pool fast paths / KVarN `kvn_row8` / tail /
     batch — bytes fetched ONCE per key for the whole batch; keys `>= min_r base_r` are a handful of
     fresh rows and stay per-row as today). Then threads take `(row, key)` pairs (`256 threads =
     4 rows × 16 keys × 4 dim-quarters` or loop over U_C/NROW) and run the identical dot ladder
     against `QS[r][h][qi]`, storing the raw score into `S[r][h][compact slot]`. Skipped slots carry
     `-1e30` and the L-021c `exp` guards, per row.
   - **phase 2**: per row, replicate today's reduction machinery over the chunk's **compact rank**
     slot space: `mloc` ascending per thread (`slot = t + 256u`), `subgroupMax` → `red[r][h][sub]` →
     `max(max(r0,r1),max(r2,r3))`; in-place `exp` with the same validity guards; `subgroupAdd` →
     `lsum[r][h] = (red0+red1)+(red2+red3)`. (Compact-rank numbering = the one intentional tree
     difference vs per-row slots — §2.1.)
   - **phase 3 (V)**: same LDS `ST` reloaded per 16-key sub-chunk with the V loaders (once per key
     per head), then for each row in turn: threads `(grp, l)` accumulate `a[h][e]` over the row's
     ranks `= grp, +16u` within the sub-chunk — per-row accumulation order stays ascending in the
     row's key order ⇒ each weight meets the identical V float it met before; invalid slots skipped
     (no `-1`/OOB possible: sel ids are `< nblk_g ≤ (pos+1)>>2`, and per-row `kme` filtering is exact).
     Row outputs reduce through the reused `acc2[4][16][24]` ladder and write
     `dst(r,g,c)` = `{m[0..2], lsum[0..2], 3×128 acc}` — the byte layout `attn_qsa_merge` already folds.
   - empty chunk (indirect `nu` is exact): none launched; rows with no chunk keys keep the −1e30/0
     sentinels as today.
   - **LDS budget** (`U_C=128`, NROW=4): `QS[4][3][32]` 6.0 KiB + `S[4][3][128]` 6.0 + `ST[16][128]`
     8.0 + `acc2[4][16][24]` 6.0 + `rmap[4][128]×u16` 1.0 + `red`/scalars ≈ **28 KiB → 2 WG/CU**;
     VGPRs ~160–190 (per-row QS dot loop) → 1–2/CU. The kernel is PCIe-latency-bound: ~80–200 live
     WG × 4 KiB+ in flight ≫ the 45 KB the PCIe pipe needs — occupancy is safe; tune `U_C` 128↔256.
4. **Window** `[kme_r, pos_r]` — the always-exact ≤ 1056 keys — stays **exactly today's kernel**:
   a second dispatch of unmodified `attn_qsa` with `kstride = 0` (→ `n_sel = 0`, the key list is only
   the window), grid `(3, 8, n)` host-constant, one added push u32 `wbase`; when nonzero the kernel
   reads `c0 = U32(p.uhead).v[0]` and writes its partial at `+ (c0 + c)`. Window bytes come from the
   VRAM batch planes / tail ring (≤ 70 MiB/step @500 GB/s ≈ 0.15 ms) — sharing them buys little;
   the PCIe pool reads are the target, so the window is deliberately **not** unioned and its
   reduction tree is byte-identical to today's.
5. **`attn_qsa_merge.comp`** (3-line growth): push gains `uhead`; `uint nc = p.uhead != 0 ?
   U32(p.uhead).v[0] + p.nch : p.nch;` and fold `c < nc` at stride `p.nch` — sentinels of unfilled
   chunks beyond `nc` are never read; real chunks fold in deterministic ascending `c` order (the
   serial fold loop's term sequence is a fixed function of the deterministic chunk count).

## 2.3 Determinism chain (park-check)

D-DET makes `sel[]` bit-stable → bitmaps (order-free writes) → single-WG ascending scan (`uhead`) →
WG prologue tables (pure scans) → partials → deterministic `nc` → serial merge fold. Everything
downstream of the deterministic sel is a pure function ⇒ repeated runs at identical inputs are
bit-identical **at fixed n**; the union path never fires for n=1, so the greedy oracle stream (and
its recorded state) does not move at all.

## 2.4 Buffers / sizing (add to `Qsa` + `cache_bytes`, `warena`, host-visible)

| buffer | size | @131k, K=512 |
|---|---|---|
| `ubit` | `SPARSE_ROWS(8) × ceil(nblk/32) u32` | 64 KiB |
| `uhead` | `8 + UMAX u32`, `UMAX = 4·kblk + 288` (4 verify rows + ≤272 window-straddle pad; NROW=4 gate) | 8.3 KiB |
| `qargs` | 12 B indirect args (BAR scratch arena, like tick) | 12 B |

Boot: `ubit` zeroed once via `Slice::write` (arena is otherwise uninitialized); afterwards
`qsa_union` re-zeroes what it consumed. `uhead[0]=U`, `[1]=nu`, entries from index 8.
Push budget: `attn_qsa_u` = 13 u64 + 11 u32 + f32 ≈ 152 B — the driver already accepts 136 B
(today's `attn_qsa`), RADV's limit is 256 B.

## 2.5 Engine plumbing (`src/engine.rs` step chain, `qsa_chain && !pf && k.n <= SPARSE_ROWS`)

- Arm condition (host, per visit): `k.n >= 2 && k.n <= 4 && qs.cfg.kblk <= 1024 &&
  env CHERRY_QSA_UNION != 0` → run `qsa_sel(+ubit) → qsa_union → dispatch_indirect(attn_qsa_u,
  &qargs) → dispatch(attn_qsa wonly, kstride=0, wbase=1, NCH_TOT pushed) → attn_qsa_merge(+uhead)`;
  otherwise the existing `qsa_sel → attn_qsa(qattn) → merge` code is **untouched** (n≥5 verify, K
  overrides, `CHERRY_QSA_UNION=0` rollback). The pushed `nch` stride becomes the host constant
  `NCH_TOT = ceil(4·UMAX / U_C) + 3` (= 76 at K=512, U_C=128; worst-case `nu` + 3 window chunks);
  for n=1 keep the exact current `qattn` value.
- Recorded-command-buffer keying (`qsa_on`, microbatch shape): add the arm boolean to the key.
- `qsa_k` append discipline unchanged (frontier stays seamless).

## 2.6 Roofline (gfx1030, pinned host pool; anchor = measured 4.49 ms @32k W3)

Per-step host bytes ≈ entries × 8 kvh × 2 (K,V) × ~552 B (q8_0 cell; KVarN: 4-row slice + tile axes
amortized 32 blocks/tile) — today 8 visits × 4 rows × 512 entries ≈ 145 MiB ⇒ 32 GB/s effective
(= 4.49 ms incl. window/overhead). Union entries @ n=4, K=512 (90–95 % overlap): `U ≈ 540–620` +
window blocks `≤ 272`; per-step pool bytes ÷ ≈ 3.5 (2048 → ~600 sel-block-lanes, 4× → 1× the shared
near-frontier PCIe band), plus union-chain kernels ≈ 0.15–0.25 ms and merge fold widening.

| cell (host pool) | today | D-UNION projected |
|---|---|---|
| attn_qsa 32k W=3 | 4.49 ms | **1.6–2.0 ms (−55…−65 %)** |
| W=3 wall 32k | 27.5 ms | **24.6–25.0 ms (−9…−10 %)** |
| 131k W=3 host (est. ~20.5 ms) | ~4.5 ms attn_qsa | **−2.4…−2.8 ms/step (−11…−13 %)** |
| W=0 32k / 131k (greedy, n=1) | 16.93 / 17.45 ms | **unchanged (union not armed)** |
| qsa_sel | 0.19 ms | +0.01 (DET scan) — chain +0.15–0.25 ms total |

The `2048 → ~560–615 sel-block` cut is the mission's 3.5× PCIe-reduction target; the measured
floor is the shared window band and the union kernels, hence −55…−65 % on the kernel, not −72 %.

## 2.7 Plan C (optional follow-up, block-format pools only)

`qsa_stage.comp` raw-copies `uhead` block cells (data + scale regions) into a VRAM scratch
(≤ 32 MiB @ UMAX) once per visit; `attn_qsa` gains a mode-4 address (`STAGE + ridx`) for pool blocks.
K/V bytes fetched once (same 3.5× PCIe cut) **and** every reduction tree is byte-identical to today's
per-row kernel (true 0.00e0 even between n=1 and n=4) — but KVarN tiles cannot be sliced at raw-byte
granularity (dequant→bf16 round-trip would change the floats), so KVarN pool slots — the deep-recipe
format — must stay on the direct path there. Ship D-UNION first; keep C as the recipe-conditional
upgrade if the ~1e-6 noise ever bites a near-tie.

## 2.8 Selftest + gates (D-UNION)

1. **selftest** new cases (patterns exist at `selftest.rs:1317 qsa_case`, `:1525 qsa_sel_case`):
   - `qsa_sel bits`: dispatch-then-scan fixture — `uhead` exactly the ascending dedup of the rows'
     sel lists with correct 4-bit masks; bitmap re-zeroed; `U`/`nu`/args correct; **two runs byte-identical**.
   - `attn_qsa_u` × the existing 7-format × {vram, host} fixture matrix, 4 overlapping rows: per-row
     partials vs the `qsa_case` CPU reference at the existing tolerances (m/l rel 1e-3, accrel 2e-3),
     **and** two runs byte-identical.
   - `attn_qsa_u` vs `attn_qsa` same fixture, per row: max rel error ≤ 1e-6 (re-association noise
     bound; catches any real key-set/addressing bug while pinning the §2.1 contract).
2. `spec-check ref/long --prompt 300 --steps 64 --widths 0,3`: **0.00e0** (union never arms < 2048).
3. `--prompt 2040` / `2060` (verify rows now hit the union path): **0 mismatches**, 0 non-finite,
   max|dlogit| ≤ **1e-4** (expect ~1e-6; the D-DET 0.00e0 evidence stays logged with D-DET), and two
   repeat runs print the identical dlogit.
4. `spec-mt g2/deep131072 --steps 64 --width 3 --draft intuit` **6/6 PASS**, worst ratio 1.00 —
   the 131k gate.
5. `park-check ref/long` with `CHERRY_QSA` set: **12/12 bit-identical** (control included);
   `state-check ref/long` 8/8; `selftest` 0 FAIL; `sparse-probe deep131072 --modes dense,qsa`
   unchanged KL (key sets did not change); `AUX_PROF=1 spec-check g2/deep32768 --prompt 32000
   --steps 12 --widths 0,3 --draft intuit` showing the §2.6 table; live long generation +
   `tools/e2e_stress.py --only 11` 10/10.
6. kernel-kb `records/2026-11-28_qsa-union-gather_attempt01.md` (verifier line = the gate cells),
   LOG.md section, ledger toggle `CHERRY_QSA_UNION` (default on after the gates), bundle regeneration.

---

## 3. Sequencing, risks

**Order: D-DET first, land it, then D-UNION** — union determinism and the 0.00e0/≤1e-4 dlogit
interpretation both depend on the deterministic sel; two kernel-kb records, two bundle regenerations.

| risk | mitigation |
|---|---|
| tie rule changes the selected set near thresholds | D-DET gate 6: KL/top-1 envelope + replay bit-match; the rule is the same "first-K by value, lowest id" the histogram was always meant to implement |
| barrier-pair scan slows `qsa_sel` past budget | measured bound §1.3 (+≤30 µs); fallback if it misbehaves: single-wave serial `s_out` fill behind a per-wave ballot (1 barrier/iter) |
| union-chain overhead eats the saving at 32k | it is ≤ 0.25 ms vs ≥ 2.4 ms saved; single-WG scan is the tuning knob (2-WG two-pass scan keeps ascending order) |
| re-association flips a near-tie in deep generation | gates 3–5 + live run; §2.7 Plan C restores true bit-identity for block-format pools if needed |
| LDS/VGPR overrun in `attn_qsa_u` | `U_C` spec constant (28 KiB @128 → 35 KiB @256); compile-time LDS probe + `vk_pipeline` build check before any bench run |
| rows span different `base` regions (batch cells) | keys `>= min_r base_r` stay on the per-row path inside phase 1; batch sources are per-row by construction |

Projected headline: **32k spec=2 decode −9…−10 % wall, 131k −11…−13 % wall, greedy cells bit-identical
and unchanged; `park-check` with QSA forced on goes from failing control to 12/12.**
