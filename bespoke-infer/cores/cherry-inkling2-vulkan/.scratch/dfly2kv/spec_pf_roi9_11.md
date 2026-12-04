# Prefill Tier 2 ROI #9 / #10 / #11 — implementation spec (red-team-resolved)

**Status:** spec only. No repo file edited, no GPU binary run. This revision incorporates every BLOCKER and
MAJOR finding from `scratch/rt1_pf_roi9_11.md` (Pass 1) and `scratch/rt2_pf_roi9_11.md` (Pass 2); the
disposition table in §6 is the checklist. All paths are relative to `/home/vene/Projects/Bespoke`.

**Dirty tree / anchors.** Pass 2 audited HEAD `680e8c0` **plus** uncommitted changes (`engine.rs` +287,
`selftest.rs` +407, shaders). Spec line numbers from clean `680e8c0` have drifted by 80-200 lines; §0 lists
working-tree anchors. Re-anchor again before editing.

**Naming collision:** these are the *non-GEMM audit's* ROI #9/#10/#11. The cherry engine already uses ROI #9
for `CHERRY_QSA_KMAX`, ROI #10-A..D for CB/topk work, ROI #11 for `CHERRY_QSA_LOAD`. New knobs use the
`CHERRY_PF_` prefix; no existing toggle or replay arm is reused.

**Targets vs. physics (Pass 2 BLOCKER-4).** Audit stage sums: ctrl 45.6 ms, mix 44.4 ms, router 9.92 ms per
2048-token pass (48 visits). Byte-roofline analysis in §5.4 shows the audit's end-to-end claims are not
reachable by these mechanisms: realistic ROI #9 ≈ 29-31 ms, ROI #10 saves ≈ 2-6 ms, ROI #11 saves
≤ 0.5 ms end-to-end. Per-ROI ≥ +2 % end-to-end flip gates therefore fail individually; evaluate the three
as **one combined arm** or restate targets (§5.4). All toggles stay OFF until a paired gate passes.

## 0. Ground truth read before writing (working-tree anchors)

- Audit: `scratch/prefill_audit_non_gemm.md:30-33` (R1/R2), `:39-40` (R4), `:46` (R6), `:56-62`, `:72-77`,
  `:96-103`, `:124-125`.
- Controls (working tree): `engine/src/engine.rs:4647` (`controls`), `:4661` (`control_stages`),
  `:4678-4694` (`ks8_shape`/`ks8`; disjoint from prefill via `!k.pf()`), `:4700-4733` (L1286 pre-norm),
  `:4786-4807` (L1293 ctrl_down), `:4810-4865` (`ctrl_post` + `ctrl_norm` epilogue), `:4867-4889`
  (gf pair + L1306 consumer). L-020 race note: `:4867-4868`; the `ks8` early `return Ok(emitted_xq)` at
  `:4784` must not be bypassed.
- Dispatch helpers: `:2105-2140` (`K`, `K::arms` doc), `:2146-2148` (`K::pf()` = `n >= gemm_min() || multi`),
  `:2542-2625` (`gemm`/`gemm_inner`, RM at `:2581`, push at `:2584-2601`, split-K/ksum at `:2613-2621`),
  `:1283-1291` (`split_k`), `:1799` (`gsplit` = `NMAX*2048` f32 = 16 MiB), `:1787` (`rlog` = `NMAX*n_exp`,
  so router tail row indices are in-bounds), `:1644` (`mixp`).
- Mix: `:3102-3169` (`K::mixes`; groups `L842`/`L847`; `b` 180 B assert at `:3147`),
  `engine/shaders/mix_a.comp:1-36`, `engine/shaders/mix_b.comp:1-97` (`nsl = 9u` at `:50`,
  `if (i >= p.D) return;` at `:88`).
- Router: `:4418-4515` (four router arms, plain dispatch at `:4502-4513`),
  `engine/shaders/router.comp:1-51`, `engine/shaders/common.glsl:82` (sigmoid).
- Replay: arm constants `:654-670` — **bits 0..10 are live** (bit 7 conv rungrid, 8 qkvr 4row,
  9 PF_NO_KVQ, 10 QSAK_LDS); `:5034-5092` (`arms_for`), `:5094-5155` (`segment_cb`: `arms_for` at `:5109`,
  `AUX_NO_REPLAY=1` early record with actual `n` at `:5117-5119`, cache-miss record with `nb` at `:5151`,
  `arms` in key at `:5142-5143`), `:5157+` (`record_into`), `engine/src/gpu.rs:423-453` (`pipe`, wave64
  subgroup request only when `g.wave64`), `:465+` (`pipe_w32`), `:777-896` (`Rec`).
- Shader ABI: `gemm2.comp:98-104` push block = 8 u64 + 12 u32 = **112 B** (Rust sends 100 B: 8 u64 + 9 u32,
  driver zero-pads the 3 `soa_*` words); u32 order is `row_bytes, K, M, n, ldx, ldy, expert_bytes, xdiv,
  acc, soa_a, soa_b, soa_c`; `acc` is the **9th u32** (`:102`, used at `:337`). `gemm2.comp:191-193`:
  `kb = gl_WorkGroupID.z * kspan`, `ybase = p.y + (KS>1 ? z*expert_bytes*4 : 0)` — **z is split-K**.
  `gemm2.comp:12-25` specializations: ids 0 FMT, 1 MOE, 2 TX, 3 RN, 4 TK, 5 KS, 6 RAW, 7 KO, 8 RM,
  9 WSKIP, 10 FP16, 11 SWIZZLE, **12 SOA**.
- Gates: `engine/src/selftest.rs` filter dispatch ~`:1370-1455` (working tree), `ctrl_ks8_check`,
  `mix_a_conv_check`, `mix32_check`, `router_gemv1_check`; `engine/tools/cmp_logits.py`; `engine/LOG.md`
  G2/G3/G4; `docs/HANDOFF-2026-11-29-gfx1030-90pct-sprint.md:132-155`.
- KB constraints: `bespoke-infer/kernel-kb/README.md:1-68`, `deadends.md`: `:33` depth-mix single pass
  REJECTED at batch 1; `:52` env-arm sweeps without `AUX_NO_REPLAY=1` measure the first arm only; `:63`/`:74`
  32k chunk gates; `:72` serial-closing-WG router rejected; `:102` promoted wave64 top-8 bit-identical over
  142,784 cases; `:73` format branch inside group loop changes FMA contraction; `:58` no f16 tile path on
  ACO; `:77` never push per-tick values into recorded CBs.

## 1. Cross-cutting contract (all three ROIs)

1. **Boot-time strict toggles.** Every knob is a `LazyLock` parsed once with the strict `pf_no_kvq` pattern
   (`engine.rs:183-193`): accept only the documented values, panic on anything else, default OFF/32 as
   stated. A boot-frozen knob cannot change a CB after the in-memory cache is warm. Nothing derived from
   the live tick, cursor or depth enters a push constant or grid at replay time — **reword the old §1.1
   rule**: `tick` *is* a push constant and is already in the `segment_cb` key; the forbidden thing is an
   **unkeyed** per-tick value (e.g. a live `n` pushed beside `tick`).
2. **Replay arm bits (fixed).** Bits **7/8/9/10 are live** (`ARM_CONV_RUNGRID`, `ARM_QKVR_4ROW`,
   `ARM_PF_NO_KVQ`, `ARM_QSAK_LDS`) and bits 0..6 are live too. Allocate exactly:
   `ARM_PF_CTRL = 1 << 11`, `ARM_PF_MIX_FUSED = 1 << 12`, `ARM_PF_ROUTER_MROW = 1 << 13`. `arms: u16`
   fits; `arms` is already in the `segment_cb` key (`:5142-5143`), so distinct bits give distinct CBs.
   - Bit 11 covers the whole ctrl dispatch set (`CHERRY_PF_CTRL_GEMM` ∨ `CHERRY_PF_CTRL_GF_FUSED` ∨
     `KSCAP != 32`). This is safe **because all three are boot-frozen `LazyLock`s**: no two values can
     coexist in one per-`Card` in-memory cache, so the bit is a collision guard, not a runtime selector.
     If any of them ever becomes runtime-mutable, split it into free bit 14 before doing so.
   - `arms_for` must be fed the **same `n` that `record_into` receives**, not the unbucketed `n`. In
     `segment_cb`, move `nb = if spec == 2 { n.min(NMAX) } else { n.next_power_of_two().min(NMAX) }`
     before the arm computation; compute the early-record predicate once (`has_img || prof || emu ||
     oracle_live || rec.step.is_some() || AUX_NO_REPLAY`); set `rec_n = if early { n } else { nb }`;
     compute legacy bits 0..10 from `K { n }` as today (so decode arms do not change), compute bits
     11/12/13 from a second `K { n: rec_n }`, then pass that `arms` to `record_into(..., rec_n, ...)` in
     **both** paths. This closes the 9..15 band where actual `n` gives `k.pf() == false` but `nb = 16`
     gives `k.pf() == true` (pre-existing asymmetry for `ARM_PF_NO_KVQ`; do not replicate it silently).
   - Update the stale `K.arms` doc (`:2130-2133`) to "bits 5..10 fusion/PF, bits 11..13 Tier 2 PF".
3. **Decode invariance.** All three paths gated by `k.pf()` and by `g.wave64` where a wave64 fold is
   assumed. Decode/verify `n <= 16` keeps `ctrl_down_ks8`/`ctrl_post_w4` or `mmv`/`ctrl_post`,
   `mix_a`/`mix_b` (or `CHERRY_MIX32`), `router.comp` grid `(n,1,1)` with `router_dedup` unchanged.
   No bit diff in decode, G3/G4 or spec-check.
4. **Barriers.** `Rec::dispatch` emits a full barrier after each dispatch outside a group; inside a group
   only `rec.barrier()` forces one. Fusing two producers into one dispatch is the only safe way to group
   gf (L-020: two grouped GEMMs raced in mixed loads). All in-shader `barrier()` calls must be in uniform
   control flow across every lane/subgroup of the WG.
5. **Measurement protocol.** `AUX_PROF=1 AUX_NO_REPLAY=1` for per-kernel attribution and in-process arm
   sweeps (deadend `:52`). Stage sums are necessary but not sufficient: each arm also needs an end-to-end
   paired A/B (medians of ≥3 interleaved runs, same power limit, service stopped, GPU lock respected).
6. **Ledger.** One kernel-kb record per attempt (header per README), `deadends.md` line for every rejected
   variant, LOG entry with measured ms, KL and exact reproduce command. Defaults OFF until paired gate.

## 2. ROI #9 — ctrl_down / ctrl_gf F32 prefill path

### 2.1 Current state (verify before coding)

At HEAD `K::mmv_l_q4:2151-2154` already forwards every `pf()`, `!acc`, `!emu`, `K % 64 == 0` mat-vec to
`K::gemm`; the control calls satisfy all four conditions, so the NB<=16 loop is unreachable for prefill
controls. Do not implement a forward that exists. Profile first:

```
DISPLAY="" WAYLAND_DISPLAY="" AUX_PROF=1 AUX_NO_REPLAY=1 $BIN --model $MODEL \
  forward --chunk 2048 --last-only /tmp/pf9_tokens.u32 /tmp/pf9.f32
```

Expect `gemm2` + `ksum`; if `mmv` appears, fix the forwarding gate first. The cost is split-K plus two
separate gf dispatches, not NB chunking.

### 2.2 Exact tensors and current GEMM shape

| role | tensor | X → Y | `gemm_inner` shape |
|---|---|---|---|
| ctrl_down | `loop_{q,k,v,ffn}_ctrl_down.weight`, FMT 0 F32 `[64][4608]`, row_bytes 18432 | `cg` → `cgate` | `RM=4`, `RN=8`, `TK=16`, `ks = split_k(64,4608) = 32`, grid `(1,16,32)` = 512 WGs at n=2048; gsplit `[z][r][m]` stride `n*64`; `ksum` 512 WGs; 2 barriers |
| ctrl_gain / forget | `loop_*_ctrl_gain/forget.weight`, FMT 0 F32 `[2304][64]`, row_bytes 256 | `cgate` → `cgain`/`cforget` | `RM=8` (`TM=128`), `ks=1`, grid `(18,16,1)` = 288 WGs each, sequential |

`gemm2` Rust push = **100 B** (8 u64 + 9 u32: `row_bytes, K, M, 0, K, M, n*M, 1, 0`); the shader block
is 112 B with 3 trailing `soa_*` words zero-padded. Put `assert_eq!(push.0.len(), 100, ...)` in
`gemm_inner`'s non-mmq path (`:2584-2601`), not only at a call site, and keep a comment noting the 112 B
shader declaration. FMT=0 dense: `scale`/`tabs` unused, `sc = 1`, `p.n = 0` (tick-derived), `acc = 0`.
Do not enable `CHERRY_GEMM2_F16` (ACO emits no packed f16; deadend `:65`).

`gsplit` is 16 MiB and the `ensure!` at `:2554` is **exactly equality** at ks=32 (16,777,216 B). The cap
in §2.3.2 may only *lower* ks; raising ks or reusing gsplit without `rec.barrier` fails the ensure or
races. Comment this at the cap site.

### 2.3 Change

**2.3.1 `CHERRY_PF_CTRL_GEMM` (strict 0/1, default 0).** In `control_stages`, insert an explicit prefill
branch for the four controls under `k.pf() && !k.emu && !self.prof && !skip("ctrl")`, disjoint from `ks8`
(`:4687-4694` requires `!k.pf()`). It asserts the invariant (`ensure!(t.fmt == 0 && t.row_bytes == t.k()*4)`,
rely on the `gemm_inner` 100 B assert) and routes ctrl_down via `k.gemm()` and gf via `gemm2_gf` (§2.3.3).
Insert it **after** the `ks8` block and **inside/before** the existing L1293 / gf / ctrl_norm structure so
the `batch3` path and the `ctrl_norm` epilogue (`:4849-4865`) still run and the `ks8` early return at
`:4784` is untouched. Remove no decode path. This makes the routing explicit and keyed by bit 11.

**2.3.2 `CHERRY_PF_CTRL_KSCAP` (strict `8|16|32`, default 32 = no change).** Add
`split_k_cap(rows, k, cap) -> usize` returning `split_k(rows,k).min(cap)` (single caller at `:2553`),
applied only when `k.pf() && t.rows() == 64 && t.k() == 2*D`. Keep `CHERRY_SPLITK_TILES/ROWS` and
`AUX_NO_SPLITK` authoritative for every other GEMM: a cap must never *raise* ks.
- Verified loop: `split_k(64,4608) = 32`; predicates `rows*ks*2 <= 2048`, `ks < 32`,
  `4608 % (32*ks) == 0`, `4608/(2*ks) >= 128` all hold through ks=32.
- cap 16 → `ks=16`, grid `(1,16,16)` = **256 WGs**; cap 8 → `ks=8`, grid `(1,16,8)` = **128 WGs**
  (NOT 256). ctrl_down LDS 13,952 B ⇒ 4 WGs/CU ⇒ 320 slots; 128 WGs leaves ~60 % idle and a 48/80-CU
  last wave. **Measure 16 first**, then 8; do not assume time ∝ gsplit bytes.
- `ksum` WG count is `ceil(n*rows/256) = 512` regardless of ks; only reads per WG drop (32→8). Re-check
  the loop bound with the cap and keep the `ensure!` headroom comment above.

**2.3.3 `CHERRY_PF_CTRL_GF_FUSED` (strict 0/1, default 0) — `gemm2_gf.comp`.** New shader, derived from
`gemm2.comp`'s FMT=0 dense path with `KS=1`, `RM=8`, `RN=8`, `TK=16`, `F16=0`, `SWIZZLE=0`.

- **z is NOT a weight selector.** `gemm2.comp:191-193` makes z the split-K axis and scales `ybase` by
  `expert_bytes`; a `grid=(D/128,n/128,2)` with `KS=1` would make z=1 read weight rows past the 64 values
  and store into garbage. Fix by **wg.y half-split**: grid `(D/128, 2*n/128, 1)`, `half = gy & 1`,
  `tok_tile = gy >> 1`, `m0 = gx*128`, `off = tok_tile*128`; select `w = half ? wf : wg` and
  `ybase = half ? yf : yg` from WG-uniform values, force `kb = 0`, `kspan = K = 64`. No z dimension, no
  `expert_bytes` stride, no split-K. Each output tile is computed by the same FMA order as the reference
  `gemm2` dispatch for that half ⇒ bit-identical. 576 WGs at n=2048 (same total as the two 288-WG dispatches).
  Alternative (only if the y-remap loses): one WG per (row tile, token tile) with an **explicit dual-weight
  loop** — two weight loads per K step into `acc_g[8][8]`/`acc_f[8][8]`, same X tile. It keeps the grid
  but adds ~64 VGPRs and is likely >128 at RM=8; measure before choosing. Never reuse z with KS=1.
- **Push field order (112 B, assert).** Explicit declaration, no `items` word:
  `u64 wg, wf, x, yg, yf, tick, plist, pitems, ones, tabs;`
  `u32 row_bytes, K, M, n, ldx, ldy, acc, pad;`
  Rust: `.p(wg).p(wf).p(x).p(yg).p(yf).p(tick).p(plist).p(pitems).p(ones).p(tabs)`
  `.u(wg.row_bytes as u32).u(64).u(D as u32).u(0).u(64).u(D as u32).u(0).u(0)`.
  `acc` is the 7th u32 and **must stay 0** — otherwise `if (p.acc != 0) v += F32(ya).v[0]` at
  `gemm2.comp:337` double-accumulates (and reads uninitialized `cgain` on the first visit). A
  right-length/wrong-field check cannot catch this; assert the exact build order. `p.n = 0`
  (tick-derived, as in `gemm_inner`), `sc = 1`. Pointer words `plist/pitems/ones/tabs` are unused but
  kept for layout parity and safe speculative loads.
- **Spec constants:** no `GF` specialization constant is needed — the two weight/output bases are push
  fields. Mirror `gemm2`'s 12-entry spec with fixed values: `[0,0,16,8,16,1,0,0,8,1,0,0]`
  (FMT, MOE, TX, RN, TK, KS=1, RAW, KO, RM=8, WSKIP, FP16=0, SWIZZLE=0). If a GF constant is added it
  must be `constant_id 13` with a **14-entry** Rust spec whose index 12 = 0 (SOA); a 13-entry string
  would land GF in SOA (harmless at FMT=0 but wrong by construction).
- **Gate on `gemm2_f16() == 0`**: the reference two `k.gemm()` calls honour `CHERRY_GEMM2_F16`
  (`engine.rs:2582`, `engine.rs:615-618`), a hardcoded-F32 shader would not, breaking bit-identity when that
  probe is on. If `gemm2_f16() != 0`, fall back to the two dispatches.
- Replace the two `mmv_l` calls at `:4875-4876` with **one** `gemm2_gf` dispatch before the L1306 consumer
  (`:4881-4889`), outside any Rec group. Do **not** wrap two independent `k.gemm()` calls in a Rec group
  (L-020). Output pointers are distinct; no atomics and no extra barrier needed.

### 2.4 Risks / guarantees

- Accuracy: ks changes reorder FMA groups → expected relL2 ~1e-7; G2 **re-baselines** against golden.
  gf itself is bit-identical to two `gemm2` calls only under the gates above.
- Decode: `k.pf()` false → old branch/bits/pipelines; `ctrl_ks8` stays n<=16 (`:4687-4694`).
- **VGPR, not LDS, is the gf risk.** LDS stays 18,048 B (Wt 8192 + Xt 8192 + WT 1664) and fits.
  `gemm2` at RM=8 already holds `acc[8][8]` (64) + `wv[8]` + `xv[8]` + `xpre[XS]` + addresses ≈
  100-130 VGPRs; two extra 64-bit bases and a `half` select add ~4-6 and may cross 129, halving
  RDNA2 occupancy (2 waves/SIMD at ≤128). Require `RADV_DEBUG=shaderstats` with **≤128 VGPRs, 0 spills,
  0 scratch** at RM=8; above 128, reject the fused arm (or use only the single-base half-split if the
  dual-loop variant was chosen). Also apply the same shaderstats check to ctrl_down at RM=4 (~80-120).
- VRAM: zero new allocations; the reduced ks uses *less* gsplit.

### 2.5 Gates (ROI #9)

- Static: `glslc -O --target-env=vulkan1.3 -Iengine/shaders engine/shaders/gemm2_gf.comp` +
  `spirv-val --target-env vulkan1.3 --scalar-block-layout`; release build 0 warnings; lib tests green;
  `RADV_DEBUG=shaderstats` per §2.4.
- New selftest filter `pf_ctrl_gf` (mirror `ctrl_ks8_check`, register in the `selftest.rs` filter dispatch
  ~`:1370-1455`): real `blk.8.loop_{q}_ctrl_down/gain/forget.weight`, n=1/4/**2048**-shaped fixtures.
  Write `tick[0] = n` explicitly. Use **distinct output slices per arm or NaN-poison + readback per arm**
  (`mix_a_conv_check` pattern) so a no-op cannot compare equal; require ≥1 non-sentinel output word and a
  known-good checksum. Compare fused gf vs two `gemm2` dispatches: **0 bit diffs**; relL2 < 1e-5 vs the
  mmv reference; 0 non-finite. Row-0 invariance for n=1 vs **n=2048** (the real prefill bucket: gy=16 and
  the exact `n*M` ksum stride are what could differ), not just n=4. Gate the fusion test on
  `gemm2_f16() == 0`. `selftest --filter ctrl_ks8`, `mix_a_conv`, `mix32`, `router_gemv1` stay green.
- Oracle: G2 `forward $REF/short.tokens` / `long.tokens` + `python engine/tools/cmp_logits.py
  $REF/{short,long}.ref.f32 cand.f32 200058 [tokens]` (KL ≤ 2x self-noise 0.0094, top-1 ≥ 96 %,
  NLL Δ ≤ 0.02, 0 non-finite); G3 `multi-check`/`decode-check` and G4 `state-check long.tokens`
  bit-identical.
- A/B: `AUX_PROF=1 AUX_NO_REPLAY=1 forward --chunk 2048 --last-only` shows no `mmv` labels under ctrl,
  exactly one gf dispatch, `ksum` WG count still 512 (reads 32→8), and realistic stage sum
  45.6 → ~29-31 ms (not ≤25 ms). Paired `forward --chunk 1024/2048` wall and `bench-ram 32768`
  decode wall unchanged. Apply the §5.4 combined-arm decision rule.

## 3. ROI #10 — prefill-only fused mix

### 3.1 Exact data contract

- `mix_a.comp`: grid `(n, D/256=9, 1)`, `r=WG.x`, `sl=WG.y`, `t=lane`, `i=sl*256+t`; 60 Gram/query
  products per lane; `a[k]=subgroupAdd(a[k])`; `if (subgroupElect()) red[gl_SubgroupID][k]=a[k]`;
  after `barrier()`, lanes `t<60` sum `red[w][t]` for `w=0..3` ascending and store
  `part[(r*9+sl)*60+t]`.
- `mix_b.comp`: `local_size_x=64`, grid `(n,9,1)`, `t<60` sums `part[(r*9+k)*60+t]` for `k=0..8`
  ascending → `tot[t]`; `barrier()`; `t<nq` lanes compute `rr[s]=1/sqrt(tot[s*7]/D+1e-6)`,
  `isd=1/sqrt(D)`, `sc[s]=tot[36+s*4+qi]*rr[s]*isd`, `m=max(sc)`, ascending `l=Σexp(sc-m)`,
  `c[s]=exp(sc-m)/l*rr[s]`, optional `o2=Σ_s Σ_s2 c[s]*c[s2]*tot[min(s,s2)*6+max(s,s2)]`,
  `osc=1/sqrt(max(o2,0)/D+eps)`; store `coef[qi][s]`, `osc[qi]`; `barrier()`; lane `t` writes vec4
  `i=sl*256+t*4` from `a += coef[qi][s]*v[s]` then `(a*osc)*nw[min(qi,2)]`.
- Push asserts in Rust: `mix_a` **84 B** (`:3127`, currently missing — add for parity), `mix_b` **180 B**
  (`:3147`, already present). `mixp[i]` = `NMAX*9*60` f32.

### 3.2 Shader `mix_fused.comp` (new; prefill only)

- `layout(local_size_x = 256)`, gated on **`g.wave64`** so `gl_NumSubgroups == 4` (RADV/gfx1030;
  `Gpu::pipe` requests 64 only when `g.wave64`, `gpu.rs:443-445`). Grid `(n,1,1)`, `r = WG.x`;
  `if (r >= tick_n(p.tick)) return;` before any LDS write (uniform across the WG). On non-wave64 fall
  back to `mix_a`+`mix_b` — do not add another `red[4][60]` instance to a device whose native subgroup
  size differs (the pre-existing `mix_a.comp:13` exposure is out of scope for this arm).
- **Phase 1:** loop `sl=0..8` ascending, 256 active lanes, `i=sl*256+t`; exactly `mix_a`'s `v[s]`,
  `qv[qi]`, 60 products, `subgroupAdd` and `subgroupElect` store to `ps[sl][gl_SubgroupID][k]`.
- **LDS:** `shared float ps[9][4][60]` = 8640 B + `tot[60]` 240 + `coef[4][6]` 96 + `osc[4]` 16 =
  **8992 B = 8.78 KiB/WG** (not 8.99 KiB; LDS-only limit 7 WGs/CU, real bound ~2-3 WGs/CU on VGPRs).
  Bank behavior is fine: one active lane/subgroup on stores, `t<60` reads consecutive, wave64 LDS splits
  into 2×32-lane transactions. Reject the 1312-B two-barrier reuse variant in the A/B unless occupancy
  forces it (18 barriers/WG).
- **Phase 2 (coefficients):** one `barrier()` after the 9-slice loop; lanes `t<60` compute
  `pp[sl] = ((ps[sl][0][t] + ps[sl][1][t]) + ps[sl][2][t]) + ps[sl][3][t]` for `sl=0..8` and
  `tot[t] = ((((pp[0]+pp[1])+pp[2])+...)+pp[8])` with **explicit parentheses and this exact order** —
  it is `mix_a`'s w-fold followed by `mix_b`'s k-fold; flattening to 36 adds changes floats. Copy
  `mix_b.comp:57-75` **verbatim**, including the `p.eps > 0.0` branch, `max(o2, 0.0)` and the same FMA
  contraction shape. Write `coef`/`osc`, `barrier()`.
- **Phase 3 (output lane map — BLOCKER fix):** `for (sl = 0; sl < 9; ++sl)`, then
  **`if (t >= 64u) continue;` at the top of the loop body** (lanes 64..255 idle: they would otherwise
  write 4× the channels, duplicating the next slice's data and adding 4× output traffic/~18.9 MB per
  visit class). `i = sl*256u + t*4u`; keep `if (i >= p.D) return;` after (D=2304 so it never fires for
  `sl<9`, but it is the exact `mix_b` guard). Same `v[s]` loads and same
  `a += coef[qi][s]*v[s]` / `(a*osc)*nw` / `V4(...)=a` expressions as `mix_b:89-96`. The `t < p.nq`
  coefficient guard is a different guard (lanes 0..3 of subgroup 0) and stays unchanged. No `part`
  load/store in phase 3. Do **not** use Pass 1 option (b) (4 channels/lane pre-summed before
  `subgroupAdd`): it changes the reduction tree and the bits.
- **Push = 124 B, assert in Rust.** `u64 st[6], q, dst, tick, nw[3], part` (104 B) +
  `u32 ns, nq, D, ostride` (16 B) + `f32 eps` (4 B). The `part` word exists **only** so the debug
  `WRITE_PART=1` variant can use the same push layout (push layout belongs to the module, not the
  specialization constant); a 116-B block cannot gain a pointer at compile time, so the "compare partials"
  test would be unimplementable. Production never reads or writes `part`. `WRITE_PART=1` is
  selftest-only, never engine-armed, and its writer **hardcodes 9 slices**
  (`part[(r*9u+sl)*60u+t]`, lanes `t<60`) — not `gl_NumWorkGroups.y`, which is 1 for grid `(n,1,1)`.
  No `pad` word (that is `mix_b`'s conv-block artifact).
- **Engine wiring (per-mix, no global L847 skip).** In `K::mixes` (`:3102-3169`), for each mix independently:
  if `g.wave64 && k.pf() && k.n >= 64 && !k.emu && !self.prof && !skip("mix") && m.conv.is_none() &&
  CHERRY_PF_MIX_FUSED`, dispatch `mix_fused` in `L842`; otherwise dispatch `mix_a`/`mix_a_conv` as today.
  `L847` dispatches `mix_b` **only for non-fused mixes** (it is the conv commit site); omit `L847` as a
  whole only when every mix fused. Note the conv-fused case cannot actually co-occur here: `fuse` requires
  `!k.pf()` (~`:3611`) while this arm requires `k.pf()` — keep per-mix code anyway so a future change
  cannot silently skip a needed commit. Decode/verify `n <= 16`, `CHERRY_MIX32=1`, conv mixes, and emu
  keep the current two-phase code and 72-slice wave32 partial layout.

### 3.3 Barriers / VGPR / replay

- Two in-WG `barrier()` calls (after phase 1, after coefficients) vs the current dispatch-level barrier
  between `L842` and `L847`; `Rec::dispatch` still provides the final barrier before the consumer. No
  cross-dispatch read inside the fused shader.
- 9 slices are serial, so no `[9][60]` private array; expect ~40-70 VGPRs. Require `RADV_DEBUG=shaderstats`:
  0 spills / 0 scratch, LDS ≤ 9 KiB, VGPR ≤ max(mix_a, mix_b)+8. Reject if spills (deadend `:33`).
- Replay: grid `(n,1,1)` and pipeline choice come from recorded `n`/`pf()`; arm bit 12 distinguishes the
  dispatch set. No tick-derived push values (only `tick` itself, already keyed).

### 3.4 Gates (ROI #10)

- Static: compile + `spirv-val` for `mix_fused.comp`, release build 0 warnings, lib tests green, shaderstats.
- New selftest filter `pf_mix_fused` — model it on **`mix32_check`** (~`:2369`), not `mix_a_conv_check`
  (which is conv-fused, n≤8, and would invite a conv-path comparison). Fixtures: n=1,4,8,64,256,
  `ns ∈ {4,5,6}` (add 5: final mix), `nq ∈ {1,3,4}` including **`nq=4 && eps=0`** (the `msg_mix` shape —
  `coef[4][6]` and the `eps>0` branch are the easy misses) plus `eps=1e-6`, fixed `ostride`.
  Mandate `tick[0] = n`; zero/poison `dst` and use distinct output slices per arm with readback
  (`mix_a_conv_check:2120-2155` pattern) so a no-op cannot compare equal. Compare **all 60 partials**
  (via `WRITE_PART`, hardcoded 9) and `dst`: 0 bit diffs; row-0 invariance n=1 vs 64/256; require at least
  one non-sentinel `dst` word and a known-good checksum. Register the filter in the selftest dispatch;
  `mix_a_conv`, `mix_a_conv_32`, `mix32` stay green.
- Oracle: G2 unchanged vs pre-change golden bit-for-bit; G3/G4, `spec-check --widths 0,1,2,3,4,7` at
  32k with 0/64 mismatches.
- A/B: `AUX_PROF=1 AUX_NO_REPLAY=1 forward --chunk 1024/2048 --last-only` shows `mix_a`/`mix_b` gone,
  `mix_fused` present, `CHERRY_CB_TRACE=1` one record per arm, paired `bench-ram 32768` decode unchanged.
  The fused shader still reads both state passes, so the floor is ~32-36 ms; only the ~0.35 GB `part`
  round trip (~0.7 ms) and launch/WG overhead are removed: realistic **44.4 → ~38-42 ms**, not 22-25 ms.
  Apply §5.4 decision rule.

## 4. ROI #11 — prefill router top-8

### 4.1 Exact math that must not change

`router.comp:13-50`: `r=WG.x`, `t=lane`, `id0=t`, `id1=t+64`; `pv = sigmoid(logits[r*ne+id])`
(`common.glsl:82`); `v = pv + bias[id]`, invalid `id >= ne → -inf`, `isnan(v) → -3e38`. Per rank `0..k`:
`v1 > bv || (v1 == bv && id1 < bi)`; `mx=subgroupMax(bv)`;
`mi=subgroupMin(equal-to-mx ? id : 0xFFFFFFFF)`; ballot + `findLSB` picks the lane,
`wp=subgroupShuffle(bp,lane)`; explicit `chosen0/chosen1` flags (the `-Inf` duplicate-ID bug in record
`2026-11-30_router-max8-promotion_attempt01`). After `barrier()`, ascending `s = Σ_{i<k} top_pr[i]`,
`inv = 1/(s+eps)`, `ids[r*k+t] = top_id[t]`, `w[r*k+t] = top_pr[t]*inv*wscale`.
Push stays **56 B** (`u64 logits,bias,ids,w,tick`; `u32 ne,k`; `f32 wscale,eps`).
Note: `router.comp` writes only `ids`/`w` — **it does not write `rlog`**.

### 4.2 Change: `router_mrow.comp`

- `CHERRY_PF_ROUTER_MROW` strict **`0|1`** (0 default; 1 = 4 rows/WG). **Drop mode 2 / ROWS=8**: with
  `local_size_x=256` and wave64 there are exactly 4 subgroups, so 8 rows would give each row two
  subgroups and silently corrupt top-k. If 8 rows/WG is ever wanted, it is a separate change requiring
  `local_size_x=512` and `top_id[8][16]`/`top_pr[8][16]` — do not ship 256/8.
- Gate at `:4502-4513`: `k.pf() && !self.emu && !self.prof && !dedup && g.wave64 && hp.n_exp == 128 &&
  hp.top_k == 8 && CHERRY_PF_ROUTER_MROW == 1`; decode/verify keeps `router.comp` grid `(n,1,1)`.
- `layout(local_size_x = 256)`; `gl_NumSubgroups == 4`; `row = gl_WorkGroupID.x*4 + gl_SubgroupID`;
  `lane = gl_LocalInvocationID.x & 63u`; `id0 = lane`, `id1 = lane+64`. Shared arrays
  `top_id[4][16]`, `top_pr[4][16]` (256 B each). Grid `(ceil(n/4),1,1)` = 512 WGs at n=2048 (4× fewer
  WGs/barriers than 2048).
- **Tail handling (no OOB, uniform barrier):** do **not** carry `router.comp:14`'s
  `if (r >= tick_n(p.tick)) return;` — here `r` is the WG index, not the row, and an early return would
  put `barrier()` in non-uniform control flow. Compute `row_valid = row < tick_n(p.tick)`; set
  `valid0 = row_valid && id0 < p.ne`, `valid1 = row_valid && id1 < p.ne`; guard all logits/bias reads
  behind `valid0/valid1` (explicit `if` or a ternary with `row_valid` in the condition — `rlog` is
  `NMAX`-sized so tail indices are in-bounds anyway, but keep the hygiene). Keep `barrier()` unconditional
  for every subgroup, including invalid rows (their k rounds produce sentinels `0xFFFFFFFF`/0). Guard
  the final `ids`/`w` stores with `row_valid`.
- **Per-subgroup shared stores:** the original lane 0 writes `top_id[rank]`; here **each subgroup's lane
  0** (`gl_SubgroupInvocationID == 0`, i.e. `gl_LocalInvocationID.x ∈ {0,64,128,192}`) writes
  `top_id[gl_SubgroupID][rank]` and `top_pr[gl_SubgroupID][rank]`. All rows `barrier()` before any
  subgroup reads `top_id[sg][t]`; the final `t < p.k` block uses `sg = gl_SubgroupID` for both arrays and
  keeps the ascending sum. No cross-subgroup reductions; each lane still owns one row's two experts, so
  VGPRs stay ~30 and per-row floats/IDs are bit-identical.
- Rejected alternatives (record in KB if tried): 128-thread/expert mapping (cross-subgroup reduction,
  changes tie tree); serial-closing-WG relay (deadend `:72`); `router_gemv1` (n=1 decode, arm bit 4);
  wave32 (breaks two-experts-per-lane, record `2026-11-30_router-max8-promotion_attempt01`).
- Replay: **arm bit 13**; selection keyed by recorded `n`/`pf()` only; no new push words, no host readback,
  no grid choice from live depth.

### 4.3 Gates (ROI #11)

- Static: compile + `spirv-val`; release build + lib tests; `RADV_DEBUG=shaderstats` 0 spills/0 scratch,
  LDS ≤ 1 KiB, `g.wave64` confirmed.
- New selftest filter `pf_router_mrow` (mirror `router_gemv1_check` ~`:6317-6380` and register it in the
  filter dispatch): **compare actual router outputs `ids` and `w` (top-k indices and weights) against
  `router.comp`** — 0 diffs for all rows `< n`. Do **not** compare `rlog`: neither shader writes it, so
  that check is vacuous. Tail rows are intentionally not stored and must be excluded from the compare.
  Mandate `tick[0] = n` (both kernels are tick-gated; an unset tick makes both no-op and the compare
  trivially 0 diffs). Poison `ids`/`w`, then require true CB replay to reproduce bit-for-bit and at least
  one non-sentinel output. Cover n=1,4,8,512,1024,2048 including n not a multiple of 4; ne=128, k=8
  (the gated shape), forced ties, NaN and ±Inf logits/bias; keep the exhaustive CPU matrix from record
  `2026-11-30_router-max8-promotion_attempt01` as the math reference.
- Oracle: G2 bit-identical (no numeric change); `spec-check --widths 0,1,3,5,7` 0/64 mismatches at 32k
  and long; `spec-mt` unchanged.
- A/B: the profiler's "router" bucket is the router GEMM + ksum + `router.comp`; `router.comp`'s own share
  is ≤ ~3 ms of 9.92 ms. Target realistically **9.92 → ~9.5 ms** (≤ 0.5 % end-to-end), not ≤5 ms;
  paired `bench-ram 32768` decode unchanged. Apply §5.4 decision rule.

## 5. Final acceptance checklist

1. `AUX_PROF=1 AUX_NO_REPLAY=1` baseline and arm traces for chunk 1024 and 2048, medians of ≥3 paired
   interleaved runs, same power limit, service stopped, GPU lock respected.
2. Decode: `selftest` full sweep, `spec-check --widths 0,1,2,3,4,7`, G3/G4 — 0 FAIL / 0 mismatches.
3. Prefill: G2 KL/top1/NLL floors; `forward --chunk 1024/2048 --last-only` wall; no non-finite logits.
4. `CHERRY_CB_TRACE=1` + `AUX_NO_REPLAY=1` prove bits 11/12/13 produce distinct recorded CBs and the
   measured arm is the armed one (deadend `:52`), including the n=9..15 `nb` band.
5. kernel-kb: one record per ROI/attempt with compiled/correct/tolerance/latency/verifier/verdict fields;
   `index.md`, `deadends.md` (both rejected gf z-axis and dual-weight variants, ROWS=8, 116-B push,
   wave32 mix fold), `manifest.md`; LOG ledger with measured ms/VRAM/quality. Defaults stay OFF until the
   paired gate passes; no deploy or config change in this spec-authoring pass.

### 5.4 Decision rule after Pass 2's budget correction

Per-pass dispatch counts: 30/48 visits run four controls ⇒ 120 ctrl_down, 240 gf, 48 router GEMMs,
79 mix calls. Byte accounting (§2.2, §3.1, §4.3):
- ctrl_gf: 240 × 18.87 MB = 4.53 GB ≈ 8.9 ms floor; fusion saves one dispatch/barrier, not output bytes
  ⇒ ~11-13 ms best case. ctrl_down: KSCAP=8 removes ~3.0 GB ⇒ ~17 ms.
- mix: both phases still read the states twice; only the 0.35 GB `part` round trip (~0.7 ms) and
  launch/WG overhead go away ⇒ ~2-6 ms.
- router: top-8 is ≤ ~3 ms of the 9.92 ms bucket ⇒ ≤ 0.5 ms gain.

Combined realistic saving ≈ 15-25 ms ≈ **1.3-2.1 % end-to-end**, marginal against the ≥ +2 % flip gate.
Therefore: (a) prefer one combined arm for the paired A/B; (b) if the measured combined gain is < +2 %,
keep all three toggles opt-in and record the negative result in the ledger; (c) do not claim the audit's
1,658 → 1,850-1,950 tok/s from these three changes. Any design promising that range must remove the
second global state pass (e.g. staging 6×2304×4 = 55,296 B of states in LDS, leaving ~8.8 KiB for
`ps`/`tot`/coefficients, i.e. ~64.3 KiB and 1 WG/CU) — a different ROI, not this spec.

## 6. Pass 1 / Pass 2 disposition (every blocker and major)

| Finding | Resolution |
|---|---|
| P1 B1 / P2 MAJOR-2 | §1 item 2: bits 11/12/13, 7..10 left alone; `arms_for` fed `rec_n` (`nb` on cache-miss), legacy bits keep actual `n`; bit 11 process-frozen rationale |
| P1 B2 / P2 BLOCKER-1 | §3.2 phase 3: `t >= 64u` guard at top, `i=sl*256+t*4`, `i>=D` guard; option (b) rejected |
| P1 B3 / P2 MAJOR-6 | §4.2: no WG early return, `row_valid` folded into valid flags, unconditional barrier, guarded stores; tail reads in-bounds (`rlog` NMAX) |
| P1 M1 / P2 m1 | §0/§1 item 2: bits 0..10 live, `K.arms` doc update |
| P1 M2 / P2 MAJOR-5 | §3.2 + §4.2: `g.wave64` gates with two-phase fallback; no new non-wave64 fold |
| P1 M3 | §3.2 phase 2: explicit parentheses, verbatim coefficient block, `eps>0` and `max(o2,0)` |
| P1 M4 / P2 verification | §3.2 wiring: per-mix dispatch, L847 only for non-fused mixes; conv mix cannot co-occur (`fuse` needs `!k.pf()`), documented |
| P1 M5 | §4.2: `top_id[sg][rank]`/`top_pr[sg][rank]` from each subgroup's lane 0, barrier before reads |
| P1 M6 / P2 m8 | §2.3.2: `split_k_cap`, default 32, globals untouched, cap-only, bound rechecked |
| P1 M7 | §2.3.1: branch after ks8, before ctrl_norm; 100 B assert in `gemm_inner` |
| P1 M8 / P2 MAJOR-4 | §4.2: mode 2/ROWS=8 dropped; strict `0|1`; 512-thread alternative documented |
| P1 M9 | §3.2: `part` field present but unused in production, `WRITE_PART` selftest-only never engine-armed |
| P1 m1/m2/m4/m5/m6 | §3.1 84 B assert; §1 item 1 strict LazyLock; §2.5/§3.4/§4.3 filter registration; §3.3 LDS 8992 B/8.78 KiB + shaderstats; §2.5 row-0 n=1 vs 2048 |
| P2 BLOCKER-2 | §3.2 push 124 B with `part`, hardcoded 9 slices in debug writer, partial-compare gate implementable |
| P2 BLOCKER-3a | §2.3.3: wg.y half-split, forced `kb=0`, no z; dual-weight alternative noted with VGPR cost |
| P2 BLOCKER-3b | §2.3.3: explicit 112 B struct with `acc` at u32 index 6, no `items`, assert build order |
| P2 BLOCKER-4 | §5.4 + per-ROI A/B target restatements; combined-arm decision rule |
| P2 MAJOR-1 | §2.3.2: 128 WGs at cap 8 / 256 at 16, ksum stays 512 WGs, measure 16 first |
| P2 MAJOR-3 | §2.4: `gemm2_f16()==0` gate, ≤128 VGPR / 0 spills shaderstats at RM=8 |
| P2 MAJOR-7 | §2.5/§3.4/§4.3: `tick[0]=n`, distinct outputs + poison + readback, non-sentinel/checksum proof, no `rlog` compare |
| P2 MAJOR-8 | §3.4: fixture modeled on `mix32_check`, `ns` includes 5, `nq=4 && eps=0` |
| P2 m2/m5/m7/m9/m10/m11/m12 | §0/§3.3 units; §2.3.3 spec-id 12 SOA / 14-entry note; §3.2 no `pad`; §2.5 n=2048 row-0; §3.2 output-loop guard; §1 item 1 tick wording; §3.4 selector list |
