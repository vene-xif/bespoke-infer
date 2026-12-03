# Red-team Pass 2 — Hardware, ABI, Replay/State, KVarN/Spec=2, Test Vacuity

Spec audited: `scratch/spec_pf_roi4_8.md` (2026-12-01) vs `bespoke-infer/cores/cherry-inkling2-vulkan/`
(gfx1030 / RX 6900 XT). No repo file edited; no GPU binary run. Read-only.

Pass 1 (`rt1_pf_roi4_8.md`) covered B1 (qkvr row-count/local-size conflation), B2 (qkvr partial-WG
barrier), B3 (qsa_k staging covers 1024 of 2304), B4 (qsa_k unroll double-counts), B5 (conv_kv_fused has
no RUNGRID path), M1-M7. This pass does **not** re-derive those; it adds what Pass 1 missed and records
the claims I verified as sound so an implementer does not re-open them.

---

## BLOCKER

### B6 — ROI #5a: widening `conv_kv_fuse_arm` silently arms `afuse` on prefill, which deletes qkvr's Q and R work
`engine.rs:3563-3566`:
```rust
let kv_fuse = conv_kv_fuse_arm(k);
let afuse = kv_fuse && attn3_qb() && AUX_NO_ATTN3 absent && !(k.qsa && Full(i) if qsa_slot_ok(i));
```
`afuse` is **derived from `kv_fuse`**, not independent. ROI #5a's new predicate
(`conv_kv_fuse() && conv_kv_rope() && !k.emu && !attn_pf_off() && !skip("conv")`, i.e. `!pf` dropped,
`engine.rs:288-291`) makes `kv_fuse == true` on prefill, so `afuse` becomes true on every prefill visit
of a SWA layer (and of a QSA full layer when `qsa_slot_ok` is false) as soon as `CHERRY_ATTN3_QB=1`.

Consequences on that visit:
- `engine.rs:3619` `if !afuse { qkvr … }` → **qkvr is not dispatched at all**. Q heads 0..23 lose
  `clip_head(qa, …, p.thr, tau)` + `rot&1` fwht (`qkvr.comp:59-62`); R heads 40..63 lose
  `clip_head(p.r, 16, p.qclip?, p.rthr, tau)` (`qkvr.comp:87-90`).
- `engine.rs:3712-3716` `if !afuse { reltab … }` and reltab is `if !pf` anyway, so nothing replaces it.
- `attn_pf.comp` has **no** QB/TAB equivalent: it reads raw `p.r` (`attn_pf.comp:115`) and raw `p.q`
  (`attn_pf.comp:106`). The folded path exists only in `attn3.comp` (ids 8/9).

So `CHERRY_CONV_KV_ROPE=1` + `CHERRY_ATTN3_QB=1` produces prefill logits with unclipped/unrotated Q and
unclipped R. Both are opt-in toggles, but the spec explicitly asserts "`afuse` stays independent;
`CHERRY_ATTN3_QB` is not part of this ROI" (spec §5a) — that assertion is false, and `afuse` also feeds
`arms_for` bit 5 (`engine.rs:4899-4901`), so it is a replay-identity bit.

**Fix:** `let afuse = kv_fuse && !pf && attn3_qb() && …` (the `pf` binding already exists at
`engine.rs:3562`, hoisted for exactly this purpose — it is computed *above* `afuse`). Add to G2:
`CHERRY_CONV_KV_ROPE=1 CHERRY_ATTN3_QB=1` prefill must be bit-identical to `CHERRY_ATTN3_QB=1` alone.

---

### B7 — ROI #6: the `CHERRY_SITU_Q8_WGS=144` arm never launches 144 threads
Spec §ROI #6: "Change `situ_q8.comp` to `layout(local_size_x_id = 1) in; layout(constant_id = 1) const
uint WGS = 256u;` and pass `&[wgs]` to `g.pipe("situ_q8", &[wgs])`".

`Gpu::pipe` builds `SpecializationMapEntry { constant_id: i }` for **`spec[i]`, i = 0..len**
(`gpu.rs:436-438`). `&[wgs]` therefore binds `wgs` to **constant_id 0**, while `local_size_x_id = 1`
reads constant_id 1, which keeps its default (256). The "144" arm launches 256 threads with `WGS = 256`;
`i = t*8` reaches 2040 > F = 1152 and the extra threads return at `situ_q8.comp:28`. Output bytes are
unchanged — so the G1 fixture "WGS 256 vs 144 → 0 diffs" **passes vacuously** and G3 measures a 0 %
delta that will be read as "flat, toggle stays off".

The `local_size_x_id = N` + `constant_id = N` pairing is the house pattern (`mmv6.comp:14,23`
`local_size_x_id = 5` + `constant_id = 5 const uint WGS`, `mmv6_moe_dedup.comp:40`, `mmv7.comp:8`) —
the id must be the **same** slot, and the value must be the **thread count**.

**Fix:** `layout(local_size_x_id = 0) in; layout(constant_id = 0) const uint WGS = 256u;` (the shader has
no other spec constant, so slot 0 is free) and keep `pipe("situ_q8", &[wgs])`. Add a G1 assertion that
the shader sees the intended width — e.g. have the fixture dispatch both arms and additionally check
`RADV_DEBUG=shaderstats` local_size, or (cheapest) make the 144 arm *observably* different by asserting
`gl_WorkGroupSize.x` in a debug probe. Without that, the A/B is unfalsifiable.

---

### B8 — ROI #7: `src32 = pf && …` also flips spec=2 verify, contradicting the "verify untouched" contract
Spec §0: "Decode, KVarN seal and spec=2 verify paths remain untouched in every ROI"; §ROI #7: "no decode
visit sets `SRC32`". But the binding is `src32 = pf && CHERRY_PF_F32SRC=1`, and `pf` is
`(k.pf() || k.n >= 2 && pf_fam("attn")) && !emu && !attn_pf_off()` (`engine.rs:3562`, mirrored at
`engine.rs:4939`). A spec=2 verify batch is `w+1 >= 2` rows and is routed to `attn_pf`
(`engine.rs:6754` calls `segment_cb(… spec = 2 …)`), so **`src32` is on for verify**: verify reads f32
keys, while the same token later read by plain decode comes from the pool/tail quantized from f32 (and,
for non-KVarN, `kv_commit` also quantizes from f32 in that visit). That is a real numeric change in the
verify path and it is exactly the path frozen by
`2026-11-28_spec-kvarn-verify-drift` / `engine.rs:1049-1054` and `kv.glsl:14-15`.

**Fix:** `let src32 = pf && spec == 0 && pf_f32src();` — `spec` is already a `K` field and already in
the replay key (`engine.rs:4950`), so the variant is keyed. Then verify keeps `kvq` + the fmt-7 batch
cells and stays byte-identical, and the spec's hard gate is true. If the intent is to include verify,
say so explicitly and re-scope the gate (and drop the "0 mismatches" claim from the invariance list,
since `spec-check` is a top-1 agreement test, not a bit gate).

---

### B9 — ROI #7: the f32 row read uses the wrong slice stride and (multi-run tiles) the wrong row
Spec: "read the eight vec4 slices directly from pushed `p.k` / `p.v` rows (`row*1024 + kvh*128 + l8*32`)".

`l8` is a **16-way** 8-dim slice index, not a 4-way 32-dim one:
`attn_pf.comp:147-148` `idx = t + 256*s; key = (idx>>4) % KB; l8 = idx & 15u`, and the staging writes
`Ks[key][sidx(2*l8)] , …[sidx(2*l8+1)]` (`attn_pf.comp:193-194`) = two `vec4` = dims `[8*l8, 8*l8+8)`.
`kv_row8(fmt, data, sc, l8, v)` (`attn_pf.comp:188`) fills the same 8 floats. So the source offset is
**`l8*8`**, and `l8*32` over-runs the 128-dim head for every `l8 >= 4` (15*32 = 480 > 128).

Row index: the batch-plane read uses `ci = r0 + (kpos - base)` (`attn_pf.comp:185`), where `r0` is the
**run** start, not the tile row `r` (`attn_pf.comp:87` `r = r_lo + ri`). A 21-row tile can straddle two
runs (`start`/`send` loop, `attn_pf.comp:76-95`), so `r != ci` in general. The spec's `row` must be `ci`.

**Fix:** `v[e] = F32((kv == 0u ? p.k : p.v) + (uint64_t(ci) * 1024u + g * 128u + l8 * 8u + e) * 4u).v[0]`
for e = 0..7 (scalar is fine — it is 8 dwords per lane, coalesced 16-B per quad, same as `kv_row8`'s
`U4` pattern; do **not** widen to `V4` per lane, the quad already covers 32 contiguous dwords).

---

## MAJOR

### M8 — ROI #4: `nrun` on `K` breaks three `dspark.rs` literals the spec does not list
`K` has struct literals outside `engine.rs`: `dspark.rs:746`, `dspark.rs:747`, `dspark.rs:868`
(`K { …, arms: 0, runs1: true }`), plus a functional update at `engine.rs:5233`
(`K { n: nout, …, ..k }`). Adding a required `nrun: u16` to `K` fails to compile at all four. `dspark`'s
`k8` is `n = DBLOCK = 8` (`dspark.rs:20`) so it stays on mode 2 and never reads `nrun`, but the field must
be set to `1` (a draft block is one run) — `0` would be a landmine if `DBLOCK` ever exceeds
`CTL_GROUP_ROWS` (64).

**Fix:** spec must list `dspark.rs:746,747,868` and `engine.rs:5233` in the ROI #4 file set, and set
`nrun: 1` there. `engine.rs:5233`'s `..k` inherits the conv `nrun` into a head-only `K`; harmless today,
but add a comment or set it explicitly.

### M9 — ROI #4: `nrun` in the replay key is only needed when the reduced grid is live
Spec step 4: "put `nrun` in the replay-key tuple … and set bit 7 in `arms_for` when either reduced grid is
active". Putting `nrun` in the key unconditionally means every distinct run layout re-records a full
prefill CB even when `RUNGRID = 0` (where `grid.y = nb` and the shader walks the live tick, so the CB is
layout-independent). With multi-sequence prefill on 8 resident streams this is up to 8x more recordings
per bucket.

**Fix:** `let nrun_key = if conv_commit_grid() && nrun <= CONV_RUN_CAP { nrun } else { 0 };` and key on
`nrun_key`. Bit 7 should be set from the same condition (`arms_for` computes it from `kp`, which has the
`n` needed; `nrun` is not on `kp` — see M10).

### M10 — ROI #4: `arms_for` cannot see `nrun`, so bit 7 and the key disagree by construction
`arms_for(&kp)` is called at `engine.rs:4920` **before** the cache lookup, and `kp` is built from the
`segment_cb` arguments (`engine.rs:4919`). `nrun` is produced in `plan_batch` (`engine.rs:5437`) and the
spec threads it through `RoundPlan` → `segment_cb`. Equal shapes share `nb`, so two batches with the same
`nb` but different run counts collide **unless** `nrun` is in the key — which it is, per step 4 — so the
only real requirement is that `arms_for` receives the same `nrun` that goes into the key.

**Fix:** add `nrun` to `K` and to the `kp` literal at `engine.rs:4919` (`nrun: 0` is fine for the
arm-bit computation only if bit 7 is derived from the *host* condition passed down, not from `k.nrun`).
State explicitly which of the two carries the bit, or the two halves will drift.

### M11 — ROI #4: the proposed `if (q >= U32(p.tick).v[1]) return;` turns a count mismatch into silent state loss
Verified: tick word 1 **is** the run count, not the sequence count — `write_tick`'s walk at
`engine.rs:3315-3342` counts maximal same-`res` groups (`nseq += 1` per group, `w[1] = nseq`). Good, the
spec's reading is right. But the consequence is asymmetric: if `grid.y (= nrun)` ever *exceeds* the live
run count the extra WGs bail safely; if it falls *short*, the missing runs' conv state is never committed
and nothing fails — logits rot many tokens later. The same trade exists at `nseq >= 2` today only via the
`i == 0` rule, which is exact by construction.

**Fix:** `debug_assert_eq!(nrun, runs_in(rows))` in `plan_batch`, and add a G1 case where `grid.y` is
deliberately `nrun - 1` to prove the harness *detects* it (the shader cannot).

### M12 — ROI #5b/ROI #6: the local-size default must be the thread count, and all pipe sites must agree
Beyond Pass 1's B1: `qkvr`'s existing sites pass **one** word — `engine.rs:3623` `&[(!kv_fuse) as u32]`,
`selftest.rs:7227`, `selftest.rs:7341` `&[1]`. With `layout(constant_id = 1) const uint ROWS = 1u;` as
the spec states, those three sites keep launching **1 thread** (grid `(n, 64, 1)` × 1 lane) — a silently
wrong, non-crashing shader for every legacy call site. The spec's proposed `[1,1]` / `[1,rows]` values
(spec §5b, "Selftest pipe spec sites …") are the same error, not a fix.

**Fix:** `layout(local_size_x_id = 1) in; layout(constant_id = 1) const uint WGS = 64u;`
`const uint ROWS = WGS >> 6u;`, and `pipe("qkvr", &[(!kv_fuse) as u32, 64 * rows])` at `engine.rs:3623`
plus `&[1, 64]` / `&[1, 256]` at the two selftest sites. `WGS = 64` default keeps every un-touched site
correct instead of one-thread-correct.

### M13 — ROI #5b: `row_sum` is wrong on any device whose subgroup is not 64, including the CPU oracle
`common.glsl:61-63`: `wg_sum` returns `subgroupAdd(x)` when `gl_NumSubgroups == 1`, so on a 64-lane WG
the identity `wg_sum == subgroupAdd` **holds** — verified, the spec's claim is correct *for wave64*.
But `pipe()` only requests 64 (`gpu.rs:440-445`: `if self.wave64 { … required_subgroup_size(64) }`); on
llvmpipe the comment at `common.glsl:59` states the subgroup is 8, and `wg_sum` then reduces across
subgroups in LDS while `subgroupAdd` sees 8 lanes → `ROWS = 4` silently computes 1/8 of each row's sum.
Real GPU is fine; the *selftest* is not, and the oracle is what gates the change.

**Fix:** the `ROWS = 4` pipe must be gated at record time on `g.wave64 && gl_SubgroupSize == 64`
(`supports_w32()` is not the inverse), and the G1 fixture must `ensure!(subgroup_size == 64)` and skip
(otherwise report "skipped", never "ok").

### M14 — ROI #8: 18.4 KiB of LDS drops occupancy 10 → 3 WGs/CU on gfx1030
`qsa_k.comp:60` today has `shared float red[4]` (16 B). Adding `shared float mean[2][NE]` is
2·2304·4 = 18 432 B (18 448 B total; 36 × 512 B allocation granules → 18 944 B by RADV's granularity).
64 KiB / 18 944 = **3 WGs/CU** against a 256-thread WG = 4 wave slots → 12 of 40 waves (30 %), where the
kernel today is wave-limited (≤ 1 KiB LDS → 10 WGs = 40 waves). The gain (1152 → 18 staging iterations)
must be measured against a 3.3x occupancy cut, not just instruction count. Spec G3 must report
`shaderstats` occupancy and include a depth-131k case where the `qsa_k` grid is `(8, ny, 1)` with
`ny = ceil(n/4)` — 512 WGs at 4 k, so 3 WGs/CU still fills 96 CUs at 4 k but **not** at small `ny`.

**Fix:** keep 18.4 KiB but state the occupancy target; if `shaderstats` shows < 3 WGs/CU, fall back to
staging only *half* the dims per barrier (2 × 9.2 KiB) or to the un-unrolled `e += 2` variant (M15).

### M15 — ROI #8: the `U4` weight load buys nothing and the "4 redundant loads" premise is false
The current inner loop's `src[]` loads are **lane-uniform** (the address `wk + e*256 + (d&126)*2` differs
per lane pair, and `F32(src[j]).v[e]` does not depend on `d` at all) — ACO hoists them to scalar/broadcast
loads, and the redundant `(x0+x1+x2+x3)*0.25` across 128 lanes costs nothing under SIMD. So neither
"4 redundant scalar global loads per iteration" nor "128 lanes recompute" is a real cost; the real cost is
1 152 iterations × 2 dependent dword loads + 4 dependent f32 broadcasts.

The replacement `U4(wk + e*256 + (d>>3)*16)` reads 16 B per lane where 2 B are used. It coalesces to the
same 256 B/wave as the `U32` pair (16 × 16 B chunks = 4 sectors), so bandwidth is neutral, but it costs
4 extra dwords of VGPR per unrolled step (up to 16 with k = 0..3 hoisted) in a kernel already at
18.4 KiB LDS/30 % occupancy. Net: no instruction saving vs. the 4 `U32` loads it replaces.

**Fix:** keep the existing `U32(wk + e*256 + (d&126)*2)` + `unpackHalf2x16(...)[d&1]` expression and spend
the win on the mean staging only; drop `[[unroll]]` from the 576-trip loop (I-cache and compile time), or
unroll ×2 with the original `e += 2` stride. If `U4` is kept, `RADV_DEBUG=shaderstats` VGPR count is the
acceptance number, not the instruction count.

### M16 — ROI #4/ROI #8 tests are partly tautological as written
- ROI #4 G1: "run mode-0 then mode-1 with grid `n` vs grid `nrun`, compare `state`, `y` and `hist`". Mode 1
  writes **only** `p.state` (`conv.comp:80`, `conv_kv_fused.comp:164-168`; `commit` touches `p.state`
  only, `conv.comp:58-68`). `y` and `hist` comparisons are guaranteed-equal tautologies. Drop them or
  compare only `state` — and make the fixture dispatch `pipe("conv", &[1])` with the reduced grid
  explicitly, since the production path is unreachable at the fixture's n = 5 (`n <= CTL_GROUP_ROWS = 64`
  → mode 2, `engine.rs:3571`, `:4728`).
- ROI #4 G1 uses ticks `[(0,0,3)]` etc.; the existing fixture builder writes only the run-start row
  descriptor (`selftest.rs:7194-7201`), leaving `row_nseq` = 0 for row 4 of the second run. A RUNGRID walk
  that sums `row_nseq` must have a valid descriptor at **every** run start, or the second `q` iteration
  reads `r0 = 3`, `ns = 0`, and `commit(r0, seq, 0, c)` writes `past()` taps — a silent difference the
  `state` compare would catch, but only by luck. Build both descriptors.
- ROI #7 G1 "`pf_case` with `SRC32=1` checked against a CPU mirror that reads the f32 source (and the legacy
  arm still 0 mismatches)" needs **two** mirrors: the `SRC32=1` expectation is
  `quantize_fmt(f32)` and the legacy expectation is `quantize_fmt(f16(f32))`. One mirror used for both
  makes one of the two arms self-referential.

---

## MINOR

- **Push-length arithmetic (also Pass 1 M3):** `attn_pf`'s `pushp` is 12 × 8 + 11 × 4 + 4 = **144 B**
  (`engine.rs:3998-4022`), not 136; adding `p.k`/`p.v` makes **160 B**, not 152. Assert 160.
- **ROI #7 `kv_commit` destination format:** spec step 3 says `fmt = kv_fmt_b(kv)` (pool format). The
  existing body derives `fmt = KVB/VVB` and resolves **both** endpoints through `bat_data`/`bat_scale`
  with `kv_fmt_bb` (`kv_commit.comp:18-29`, `kv.glsl:65-70`), and `cache_loc` (`kv.glsl:78-87`) sizes the
  ring/pool cell the same way. Use the destination cell format the addressing already uses
  (`kv_fmt_bb`), or a slot with `KQ != KVB` gets a wrong stride. Today `KvFmt::spec` forces
  `KVB = KQ` for every non-KVarN pool (`engine.rs:1053-1057`) and KVarN never dispatches `kv_commit`
  (`ts != usize::MAX`, `engine.rs:4131`), so it is latent — keep it latent deliberately.
- **ROI #7 accuracy claim depends on `CHERRY_ATTN_PF_F16=0`:** the default is FP16 = 0
  (`engine.rs:522-524`, `attn_pf_f16()` is opt-in), so the claim holds today. With `FP16 = 1` the batch
  rows are re-rounded into `f16vec4` LDS staging (`attn_pf.comp:196-200`), so the f16 round-trip is
  re-introduced downstream and the KL delta collapses. Record the gate as "measured at the default
  `CHERRY_ATTN_PF_F16=0`".
- **ROI #6 144-thread execution (question 3):** `144 = 2×64 + 16`, so wave64 gives 2 full waves + one
  16-lane wave (4 intact quads); `subgroupShuffleXor(…, 1|2)` masks stay inside quads
  (`situ_q8.comp:46-49`), `blk = t>>2` covers 0..35 for F = 1152 (`situ_q8.comp:54`), and the
  `_id`-specialized local size is legal GLSL/SPIR-V. **No undefined lanes.** The cost is 3 wave slots
  (192 lane-slots) per 144 threads: VGPR/wave-slot accounting is per allocated wave, so the register
  footprint is that of 192 invocations. Occupancy (waves/CU), not "idle shader threads", is the metric.
- **Line/site drift in the spec:** `g.pipe("conv", …)` is `engine.rs:4772` (spec says 4770);
  `qsa_k_case` starts at `selftest.rs:5581` (spec says 5680); `conv_kv_fused.comp`'s clip/FWHT helpers are
  `:79-110` (spec says 110-136); the replay key is `engine.rs:4950-4951` (spec §0 says 4937-4951).
  Anchor by symbol.
- **`arms` widening:** bit 3 is already taken by `if k.spec == 2 && k.runs1 { a |= 8; }`
  (`engine.rs:4893`), so "bits 0..6 used" is correct and bits 7..10 genuinely require `u16` in `K`,
  `arms_for`, `segment_cb`, `record_into` and the key tuple (7-element second tuple → 8, still within the
  tuple Hash/Eq impl bounds). Name the new constants (`ARM_CONV_COMMIT_GRID`, `ARM_QKVR_ROWS`,
  `ARM_PF_F32SRC`, `ARM_QSA_PF_MEAN`) — the spec only names the legacy three.
- **ROI #4 `RUNGRID` pipe arity:** `conv.comp` gains `constant_id 0`. `conv_mode` currently fetches
  `g.pipe("conv", &[])` (`engine.rs:4772`) and the three selftest sites pass `&[]`
  (`selftest.rs:2026,2151,2286`). A missing word keeps the default 0 (= legacy), so nothing breaks — but
  mixing `&[]` and `&[0]` creates two pipelines per shader in `Gpu::pipes` (`gpu.rs:424-427`). Pass the
  word everywhere or nowhere.

---

## Verified sound (do not re-open)

1. **Tick word 1 = run count.** `write_tick`'s walk (`engine.rs:3315-3342`) increments `nseq` per maximal
   same-`res` group and stores `w[1]`; `row_r0`/`row_nseq` are the group bounds. The RUNGRID early-out
   `q >= U32(tick).v[1]` is therefore the correct bound, and the walk
   `for s<q: r0 += row_nseq(tick, r0)` reproduces the old `i == 0` commits exactly for a valid tick.
2. **ROI #4 bit-identity.** Mode 1 does nothing but `commit(r0, seq, ns, c)` (`conv.comp:79-80`); the
   per-channel WG (`grid.x = ceil(ch/256)`), `coff`, `xin` order, and `past` taps are untouched, so the
   reduction is a pure grid shuffle. `commit` reads `p.x`/`p.state`, never `y`, so mode 1 does not depend
   on mode 0 having run in this submission.
3. **`wg_sum == subgroupAdd` at one subgroup.** `common.glsl:61-63` short-circuits on
   `gl_NumSubgroups == 1`; `g.pipe` forces 64 (`gpu.rs:440`). For `ROWS = 1` the old bit pattern is
   preserved and for `ROWS = 4` each 64-lane subgroup is exactly one row, so `subgroupAdd` is the same
   tree. The claim holds on gfx1030 (see M13 for non-64 devices).
4. **KVarN seal path is genuinely untouched by ROI #7.** `kvarn_seal.comp` reads only `p.tail`
   (`kvarn_seal.comp:113-140`: `M[r][cj] = U16(p.tail + …)`), never `bkv`/`batch_plane`; `kv_tail.comp`
   writes that f16 ring from `p.k`/`p.v` f32 (`kv_tail.comp:21-30`) and the spec keeps it. `kv_tail`'s
   `tres` is in f16 *elements* (`kv_tail.comp:18`), `attn_pf`'s is in *bytes* (`engine.rs:4021` vs
   `:3736`) — both stay as-is; do not "unify" them.
5. **Decode KVB exact-f16 contract.** `KvFmt::spec` maps KVarN full slots to batch fmt 7
   (`engine.rs:1046-1058`); decode never sets `src32` (B8 is about verify only), so batch cells keep the
   fmt-7 bits that `kv.glsl:14-15` and `2026-11-28_spec-kvarn-verify-drift` require.
6. **Batch-plane reader set for ROI #7 is closed.** Only `attn_pf` reads the plane on a pf visit
   (`attn_pf.comp:183-189`); `attn2` (`:70-79,151-158`), `attn3` (`:119-121`), `attn_qsa{,_u}`
   (`:311,359,461`), `attn_meta`, `qsa_cache_fill` are decode/sparse paths, all gated off `pf`
   (`engine.rs:3763`, `:4035`). `attn_pf`'s guard `kpos >= base` is exactly the branch condition because
   `sealed == base` for non-KVarN (`attn_pf.comp:90`).
7. **`conv_kv_fused` mode-0/1 state order.** `commit` reads `xin`/`past` only and both streams write
   disjoint `[coff, coff+C)` ranges of `state` (`conv_kv_fused.comp:144-145`); `barrier()` at `:129` is
   `wg`-uniform (`s.coff` is a function of `gl_WorkGroupID.x`). Rows are disjoint in `y`, so row order
   inside a WG is free — the `kv = 1` register path is order-safe.
8. **ROI #8 `QKB = 5` routing.** `d = QKB == 2u ? t : (t & 127u)` and
   `b = (pos0>>2) + wy*2 + (t>>7)` (`qsa_k.comp:92-94`), and the `QKB == 3/4` block returns before the
   prefill body (`:129-158`); a new `5` falls into the `QKB == 1` body, so only the mean staging + dot loop
   need a branch. `red[t>>6]` + `subgroupShuffleXor(y,1)` pairing and the `kc` store address
   (`qsa_k.comp:174-187`) are unchanged by definition.
9. **`NE % 4 == 0`** (2304) so the proposed 4-wide tail-free unroll is arithmetically legal once B3/B4
   are fixed; `U4` alignment holds (`wk = p.w + QLAYER*2950160 + 2359296`, both terms divisible by 16).

## Summary

`afuse` inheriting the widened prefill predicate (B6), the `situ_q8` spec-id/thread-count mismatch (B7),
and `src32` flipping the spec=2 verify path (B8) are the three regressions that would ship silently — B7
in particular makes the ROI #6 A/B unfalsifiable. B9 (`l8*8` vs `l8*32`, `ci` vs `r`) is a wrong-answer
bug in the only new address arithmetic ROI #7 introduces. M8/M9/M10 are the ABI/replay bookkeeping the
spec's step lists omit (a compile break plus avoidable CB churn), and M14/M15 argue that ROI #8's stated
win is overstated until occupancy and VGPR are measured. ROI #4's core idea (grid over runs walked from
the live tick) is sound: tick word 1 is exactly the run count and mode 1 writes only `state`.
