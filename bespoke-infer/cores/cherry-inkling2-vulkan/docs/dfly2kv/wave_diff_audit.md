# Wave diff audit — cherry-inkling2-vulkan, 2026-11-30 (read-only, zero-GPU)

Scope: full `git diff` of the 15 engine/core files (attn_pf, dflash2_conv, dflash2_select, mix_a_conv, mix_b,
mmv7, reltab, router, dspark.rs, engine.rs, gpu.rs, selftest.rs, tune.rs, main.rs, serve.rs). Read-only review
against full file context (common.glsl, dq.glsl, dq16.glsl, moe_route.comp, ctrl_down_ks8/ctrl_post_w4 item
indexing, gpu.rs Rec barrier/group machinery, KvCfg, attn_chunk/chunking, router host dispatch, mmv7 tuner,
model.rs packing alignment, serve/dspark adaptive-W producers & consumers). No repo files edited, no GPU run.

Verdict: **1 BLOCKER, 6 MINOR, rest CLEAN.**

---

## BLOCKER

### B1. attn_pf split gate decoupled: engine threshold 24576 vs shader hardcoded `khi > 49152u` (regression, non-KVarN formats)
- `engine.rs:372` lowers `ATTN_PF_SPLIT_FROM` 49152 → 24576; `engine.rs:2954` (grid.z) and `3656` (pfz) use it.
  `attn_pf.comp` still computes `bool ksplit = kvn_fmt(KQ) || (p.window == 0u && khi > 49152u);`
- For block-32 (`sp[0] < 12`) full-attention (`which == 0`) visits with `24576 < maxkeys ≤ 49152` the engine now
  dispatches `grid.z = nch` (up to 20 at n=1024/2048, up to 35+ for 512-row DEEP chunks), while every z workgroup
  takes the **unsplit** path: `kb_lo/kb_hi = [klo, khi)` for all z → each workgroup scans the **full** range and
  writes chunk slot 0 (`b0 + (ksplit ? z : 0)`) plus the same zeroed chunks 1..chunks.
- Correctness survives: all z workgroups compute bit-identical full-range partials, the WAW on slot 0 is
  identical-value per word, merge (`chunks = min(ceil(nk/ck), nch)`, tick always carries ck/nch from
  `attn_chunk`, `engine.rs:2431/2438`) reads slot 0 + zeroed slots → byte-identical output.
- **Performance/TDR is the bug**: total dispatch work = rows × keys × nch instead of rows × keys. E.g.
  2048 rows × 30k keys with nch≈10 → ~614M row-key units vs the 50M proven-safe L-022 budget; 512×35k in a
  24k–32k context with nch≈35 → ~630M. Exactly the 10 s compute-ring timeout regime the new constant claims to
  guard. The diff's own comment says the threshold "guards balanced/k8v6 boxes" — those are precisely the
  `sp[0] < 12` boxes hit by the mismatch. Pre-diff the two thresholds were equal (49152), so gz>1 ⇒ ksplit=true.
- Unreachable on the cherry all-KVarN recipe (`kvn_fmt` forces ksplit) — invisible to the 6/6 selftest if the
  box runs KVarN only.
- Fix (smallest): make the shader trust the engine — `ksplit = kvn_fmt(KQ) || (p.window == 0u && ck != 0u && <engine split bit>)`, or clamp the engine gate for block formats to 49152 and keep 24576 for KVarN only. Any fix must keep SWA (`which==1`) unsplit; tick `cks/nchs` (v[6]/v[7]) keep ck≥256 there, so a plain `ck != 0` signal would wrongly split SWA — use the recorded split bit or gate on `p.window == 0u && nch > 1u` matching how gz/tick are produced together at record time.

---

## MINOR

### M1. `RING` comment arithmetic is wrong (behavior correct)
`engine.rs:341-345`: "2080 = NMAX + 32 keeps `n + 1024 <= RING` (the no-barrier commit gate) sound for every
legal pass" — 2048 + 1024 = 3072 > 2080. The gate at `engine.rs:2909` (`kind == 0 || k.n + 1024 <= RING`) is
**sound**: 2048-row passes fail the gate and get the lazy barrier before `kv_commit` (pending-flag semantics,
`gpu.rs:834-862`), which is the safe branch; ring wrap inside a pass is also impossible (2048 < 2080). Only the
comment invites the false reading that 2048-row passes ride the no-barrier path (they don't — decode n ≤ 16
does). Reword; code CLEAN.

### M2. router.comp new undefined path + missing host contract assert
- `lane = winners.x != 0u ? findLSB(winners.x) : 32u + findLSB(winners.y)` → `findLSB(0)` is **undefined** when a
  rank round finds no live candidate (possible only if `p.k > p.ne`; unreachable at ne=128/k=8, and the old
  shader misbehaved differently for k>ne). Add a `winners == uvec4(0)` guard or assert `k ≤ ne`.
- Shared OOB `top_id[16]` if `top_k > 16`: same exposure as the old rank-scan code, but the plain `pipe("router")`
  path (`engine.rs:3159`) has **no** assert — the dedup path does (`assert!(hp.n_exp == 128 && hp.top_k <= 16 …)`,
  3094). Mirror the assert on the plain path. Silent expert drop for `n_exp > 128` is pre-existing (was 128
  threads), not a regression.
- Tie-break semantics verified bit-matching the old rank scan: max value, then min expert index; NaN → -3e38;
  `top_pr` = raw sigmoid prob; final normalize/write identical. n=2048 prefill: grid.x = n rows, per-row wave64,
  no interaction with NMAX. CLEAN for the shipped model (ne=128, k=8).

### M3. router.comp uses `subgroupMin/Max/Shuffle` declaring only `GL_KHR_shader_subgroup_ballot`
`subgroupMin/subgroupMax` are the arithmetic group, `subgroupShuffle` the shuffle group; only ballot is
`#extension … : require`. Mesa accepts it under `#version 460` (clean build proves this toolchain), but the
declaration set is non-portable. Add `GL_KHR_shader_subgroup_arithmetic` (+ shuffle) or drop the partial
declaration asymmetry.

### M4. dflash2_select device-side adaptive W: dead code on both ends
- Producer missing: nothing ever writes `sel_ctl[10]` (constants at `dspark.rs:50-53` define words 0/1/2..8/9;
  `engine.rs:5286-5287` writes `d.sel.get()` — word 10 stays 0 from the `&[0u32; SEL_WORDS]` init) ⇒ `th > 0.0`
  never true.
- Consumer missing: nothing reads `out_q_rb` word 231 — `serve.rs:891-893` and `main.rs:862` still run host-side
  `adaptive_w_select` over words 224..230 (`dspark.rs:569` reads only `7*32 .. 7*32+w`).
- The write itself is safe: word 231 is inside the `(7*32+8)` copy, `SH_CONF[e]` is written and read by t==0 only
  (no cross-thread visibility needed; loop trailing barrier present), and the replay matches `adaptive_w`
  (`dspark.rs:245-257`) exactly, including the `w.min(w_max)` and `w_max = 0 → 0` corners (wmax=min(slots,7)=7).
  When the threshold is later wired: note the word is **stale** across rounds where the threshold is off
  (write is skipped, previous value survives). Classify: harmless now, misleading comment ("the host needs no
  second fence") until wired.

### M5. mix_b phase-1 slice count hardcoded `nsl = 9u`
`mix_b.comp`: partials are summed over a literal 9 while phase 1 grid.y is `D.div_ceil(256)` and grid_b.y is
`D/64` — all three coincide only because `D: usize = 2304` (engine.rs:12) and every Mix caller uses the same
layout. Fine today; a silent contract. Prefer passing the slice count in push (it already fits) or a
`debug_assert!(D % 256 == 0 && D/256 == 9)`.

### M6. ks8 for `nc == 1` is default-ON and numerics shift vs the mmv path
`ctrl_ks8_on()` defaults on (`engine.rs:230-232`); with decode wave 8 opening `nc == 1`, the 24 FFN control
visits per target pass (and any non-grouped attention control when `n > CTL_GROUP_ROWS`) switch from the mmv GEMV
to `ctrl_down_ks8` K-slice reduction — acknowledged "NOT bit-identical (relL2 ~1e-7)": gate values shift, the
committed stream re-baselines, spec-check must be re-recorded. Structurally the nc==1 path is sound
(`slots = [0,0,0]`, `set(i)` collapses to `ctl[0]` when `!grouped`, `grid.z = nc`, shaders index slot pointers
only via `item = gl_WorkGroupID.z < nc`, `cs[0].0 = 3 → name = "ffn"` exists, cgate ensure loop covers nc), so
this is a ledger/oracle question (ground rule 4), not a code defect. Ensure the regeneration + quality eval is
recorded before sealing.

---

## CLEAN (per hunt area)

### A1. Buffer overruns / vec4 alignment / edge sizes — CLEAN (B1 aside)
- **attn_pf vec4**: slot stride 392·4 = 1568 = 98·16 B and `part = arena.alloc` (ALIGN 256, gpu.rs:116) ⇒ every
  `V4` reference 16-B aligned for all n, nch. `o4 = (8 + hj·128 + sl·32)/4` integral (8,128,32 all ×4); hj∈0..2,
  sl∈0..3 ⇒ o4 ∈ 2..90, o4+7 ≤ 97 < 98 — the acc blocks tile exactly [8·4, 392) floats, m/l scalars stay in the
  [0,8) header (`dst.v[hj]`, `dst.v[3+hj]`, hj ≤ 2). Zero-fill loop covers the byte-identical region; stores run
  only under `if (live)` with `r < send ≤ min(n, …)`. Max slot index (n·8−1)·nch + nch−1; `attn_chunk` bounds
  nch via `PART_BYTES/(n_pow2·8·392·4)` with `n_pow2 = n.next_power_of_two().min(NMAX) ≥ n` ⇒ part capacity holds
  for n=1..2048 (nch_max: 2048→10, 1→21428; ck ≥ 256/512 multiple preserved).
- **mix_b vec4**: `i = sl·64 + t·4 ≡ 0 mod 4`, `D = 2304 ≡ 0 mod 4`, `ostride = NMAX·D ≡ 0 mod 4`; bases are
  256-aligned arena slices and per-tensor uploaded weight slices (model.rs packs each tensor into its own
  `plan.add` slice ⇒ 256-aligned). `grid.y = D/64 = 36` covers [0, D) exactly, per-thread guard `i >= D` is belt.
  Guarded reads of `st[s]` for s < ns, coef/tot phases unchanged; w32 opt-in keeps `mix_a_32/mix_b_32` and the
  old grid (`grid_b = grid`), so the new shader never runs under w32 — verified in `mixes` (engine.rs:2182-2190).
- **reltab**: rv/bv loads write every entry that is later read (32 writers per rv, per-j bv writers); the
  `d == extent` sink column is loaded nothing and read nothing (`d < extent` gate on the dot); dot element order
  (4 vec4 × .xyzw) unchanged ⇒ bit-identical incl. emu rounding; tab write bounds `rows·24·(extent+1)` unchanged.
- **dflash2_conv MODE 3**: in-place `y = y + conv` reads only `(r, c)` of y in the same thread that writes it;
  conv taps read `p.x` (opre) rows r, r−1 — no cross-thread WAR; side=1 remap of base/delta is exact.
- **mmv7 IQ4_NL**: 18-B blocks `row + g·18` within row_bytes (K/32·18); codebook staged `WT[0..15]`, WT sized
  416; `u32h`/`h16` little-endian reads in range; weight map (low nibble qs[i] → w i, high → w 16+i) matches the
  pre-verified mmv6/dq16 convention (mmv6.comp:237, dq16.glsl:77) and the dot pairs `w[i][j] ↔ x[4i+j]`,
  `w[4+i][j] ↔ x[16+4i+j]` exactly. Double-buffer: parity(c) write races only parity(c) reads from dot(c−2),
  and dot(c−2) program-precedes barrier B_{c−1} which precedes write(c) — sound; WT staging barrier present;
  XC doubling stays under LDS (NB=8 ≈ 19 KiB "3 WG/CU" checks out; NB=16 ≈ 36 KiB legal on GCN3, tuner filters
  by timing). `mmv7_fmt` still excludes 11/12+ despite the stale "FMT 11" WT comment.

### A2. dspark.rs / engine.rs RAW/WAW barrier groups — CLEAN
Verified the lazy-barrier machine (gpu.rs): every command calls `sync()` **before** encoding (flushes any pending
barrier regardless of grouping); grouping only suppresses the **trailing** barrier; `group_end` re-marks pending.
Therefore each new group's first member (`df2_q/k/v`, the two `dspark_norm`s, `df2_gu/df2_gup`, first copy) still
syncs against the preceding standalone command (conv mode 0, merge, selector, …). Members pairwise disjoint:
q/k/v writes; q-norm vs k-norm (disjoint buffers, ctl read-only, push constants per recorded command); gu vs gup;
dids←dids_dev, cand_rb←cand_dev, out_q_rb←out_q disjoint triples whose sources are covered by the selector's
pending barrier. The indirect attention sits after `df2_nr.group_end` (barrier before INDIRECT read of dtick).
MODE 3 replaced conv-mode1+ew with no ordering change. `AUX_NO_GROUP=<tag>` fallback verified in
`group_begin_t`. The `df2_o`/`df2_down`/`df2_hsel` `mmv_l` labels are tags only. `df2_copy` group ends → pending
→ fence; host readback after fence (unchanged protocol).

### A3. NMAX=2048 scratch / ring / KV tail / TDR — CLEAN (B1 aside)
- pitems/pitems2 `(4 + 3·(128 + NMAX·8/32))·4` and all NMAX-sized dst buffers (ostride NMAX·D, msgs/inp/mx/hn)
  scale with the const; ring `nres·40·pair_bytes(RING)` and tail `nres·ntslots·2·tail_cap·2048` grow coherently.
- Ring: pass length ≤ NMAX 2048 < RING 2080 ⇒ no double-slot write inside one unordered kv_commit; the
  alias-vs-window case (q−c = 2080 possible at n=2048) is exactly where the gate at 2909 falls to the barrier
  branch (M1 wording).
- Tail: `tail_cap = 128 + (2304+144)→2560 = 2688`, invariant `tail_cap−128 = 2560 ≥ 127+NMAX+256 = 2431` holds
  (old margin was 1); `tail == 0` (non-KVarN / ram-kv f16-ring path) untouched; seal-lag clamp reads tail_cap,
  consistent.
- VRAM: +192 MiB part, ring +97 %, tail +62 % per resident — the page pool sizes itself off the remainder above
  the 1024-page floor, so boot degrades loudly, not silently. Bundle regeneration is implied (ground rule 1).
- TDR: warmup adds the 2048 bucket; `ATTN_PF_SPLIT_FROM` budget math (2048×24575 ≈ 1024×49151) is right for the
  KVarN-split path; PART_BYTES→256 MiB restores nch_max=10 at 2048 rows; ATTN chunk uses rounded-up rows so the
  PART budget never under-provisions. The one hole is B1's ×nch amplification in the mismatch zone.

### A4. ctrl_down_ks8 nc==1 / mix_a_conv NS·NQ / reltab grid.z / router rewrite — CLEAN (M2/M3/M6 caveats)
- ctrl: six scratch pointers all land on `ctl[0]` when `!grouped`; shader slots indexed by `item < grid.z = nc`;
  `ks8_shape` generalizes the old q/k/v checks to `cs` (fmt==0, [64×2D], gain/forget [D×64] F32) and the nc==1
  gate reads the gate's own tensors (loop_ffn_* for the FFN, loop_{q,k,v}_* for a solo attention control).
- mix_a_conv: `v[NS]/qv[NQ]` spec-constant arrays are legal Vulkan GLSL; active-subset `subgroupAdd` runs the
  same tree on the same products ⇒ bit-identical partials; inactive `red[w][k]` staleness across the row loop is
  never read (`is_active` guard mirrors the 21 Gram + NS·NQ query map exactly); part stride 60 and the [rows][9]
  layout unchanged so mix_b `nsl=9` reads zeros where mix_a wrote zeros before; `fused && st[s]==cy` kept for
  s < NS; host passes `(m.states.len(), m.nq)` and mixes with a deferred conv force the wave64 pair, so NS always
  equals the runtime `p.ns` mix_b consumes; selftest updated in lockstep.
- reltab grid.z=3: 3 groups × 8 heads = 24 heads, independent of n; grid.y = ceil((extent+1)/32) covers
  0..extent; summation order preserved.
- router: exact top-k with (value, index) total order; at the shipped (ne=128, k=8) geometry the ids/probs/
  weights are bit-equal to the old scan; wave64 full coverage on GCN (local_size 64); prefill n=2048 unaffected
  (one wave per row, grid.x = n).

---

## Notes outside the 15-file scope
- kernel-kb deadends/index/manifest + 5 records are the ground-rule-0 bookkeeping for this wave (attn_pf vec4,
  mmq v5 TN128, nmax2048 ring wrap, router gemv max8 fusion, router max8 promotion); consistent with the diff.
- `mmv6_moe_dedup` gate_up spec flip `UNR 1→0` (engine.rs:2053): spec id 8 is the loop-roll flag
  (mmv6_moe_dedup.comp:41), numerically neutral, and the path is `CHERRY_MOE_DEDUP_GU=1` opt-in. CLEAN.
- Residual risk (not a finding): IQ4_NL now enters mmv7 batches, inheriting the open aux1
  batched-decode nondeterminism (LOG L-021, cause open). Cherry gate is default-on per L-011; aux1 keeps
  `CHERRY_MMV7=0` discipline.
