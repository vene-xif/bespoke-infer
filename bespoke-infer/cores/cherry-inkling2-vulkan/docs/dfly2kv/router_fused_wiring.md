# Fused router GEMV+max8 — wiring plan (read-only audit, no GPU, 2026-11-30)

Inputs audited: `/tmp/router_gemv_opt_fused.comp`, `/tmp/router_gemv_opt_report.md`,
`engine/src/engine.rs` (router sites), `shaders/router_fused.comp`, `shaders/router.comp`,
`src/gpu.rs` (Rec), `src/selftest.rs` (router_fused block), `src/model.rs` (hp).

## 0. Headline: the engine is ALREADY wired — the delta is the tail, not the wiring

`engine.rs` L-027 already implements the fused-router call site (`k.arms & 1`, engine.rs:3098–3125),
dispatching `shaders/router_fused.comp` (one GEMV+tail dispatch, device-scope relay on `rdone`)
in place of `mmv_l("router") + router.comp`. It is bit-exact but was measured **+1.4 ms/step**
at 300/W=3, because its Phase-3 tail is the old O(ne²) **rank scan** and `router_fused.comp`
still carries it, while `router.comp` has since been **promoted to the max/ballot max8 tail**.

The new prototype (`/tmp/router_gemv_opt_fused.comp`, 1.355x cold, 16/16 bit-exact) is exactly
the same GEMV + relay shape with the **promoted max8 tail**. So the production change is:

**Port the prototype's max8 tail into `shaders/router_fused.comp` Phase 3 (per-row), keep the
production push layout / NB specialization / engine dispatch untouched, re-measure, flip the default.**

No `.rs` dispatch-site changes are required to land it; the engine push already contains every
word the tail needs (`wscale`, eps=1e-20, alpha=1.0, `grid_x`, `tick`).

## 1. Router weight formats & shapes (Inkling 2 Mini)

model.rs:96 hard-asserts the shape contract: `n_embd = 2304 (D)`, `n_layer = 24`,
`n_exp = expert_count = 128`, `top_k = expert_used_count = 8`; `wscale = expert_weights_scale`
(metadata, model.rs:83; engine passes `hp.wscale` in push, eps is hardcoded `1e-20` at the site).

Per loop layer `blk.N.*`:

| tensor | dims (GGUF) | engine view | format |
|---|---|---|---|
| `ffn_gate_inp.weight` | `[2304, 128]` | 128 rows × k=2304, `row_bytes = 9216` (1 179 648 B/tensor) | **fmt 0 (F32)**, verbatim (`t.fmt == 0 && t.row_bytes == t.k()*4` gate, engine.rs:3610; selftest.rs:706 pins fmt 0) |
| `exp_probs_b.bias` | `[128]` | 128 × f32, 512 B | F32 |

- 48 router visits/step (report §Dispatch audit): the 24 physical layers are visited twice by the
  loop passes; 24 × 1 179 648 B × 2 = the 226 MB/step cold pool, byte floor 0.11176 ms/step.
- Buffers (per-microbatch `Bufs`, engine.rs:1199–1202): `xn = n × 2304 f32` (router input),
  `rlog = n × 128 f32`, `ids = NMAX·top_k u32` (row-major `[row][top_k]`; `ids[64..]` doubles as
  the moe_pair_order permutation scratch), `rw = NMAX·top_k f32`. rlog layout written by both mmv
  and the fused shader: `rlog[b·m_exp + row]` (selftest bit-compares it).
- `rdone`: one global u32 slice (Bufs.rdone, 256 B, boot-zeroed engine.rs:1228), device-scope
  relay counter. NEVER shared with `dedup_rdone` (engine.rs:897 BAR note).

## 2. Exact push / binding / grid changes for n = 1

### What the engine already does (keep verbatim)

- Arm condition (engine.rs:3607–3611, `arms_for`): `!pf && !(n>=2 && pf_fam("dense")) && !emu &&
  !prof && router_fused_on() && n <= 8 && t.fmt==0 && t.row_bytes==t.k()*4 &&
  mmv_eff(t,"router",nb)==0` — the last clause pins the arm to the F32 `mmv` (ch 0) bucket the
  shader mirrors; a re-tune that routes the router to mmv3/4/6/7 disarms automatically. Arm bits
  ride the recorded-CB key (engine.rs:3665), so a cached CB can never replay under a different arm.
- Dispatch (engine.rs:3100–3125): spec const `NB = n.next_power_of_two()`;
  `rec.fill(g, &b.rdone, 4, 0)` in-CB; grid `(rt.rows(),1,1) = (128,1,1)` = `grid_x` push word;
  push = 9 pointers (`w, xn, rlog, exp_probs_b.bias, ids, rw, rdone, tick, tabs`) + u32 row_bytes +
  u32 n_exp + u32 k + u32 top_k + f32 wscale + f32 1e-20 + f32 1.0 + u32 rows ⇒ **asserted 104 B**.

### What changes

1. **`shaders/router_fused.comp`, Phase 3 only** — replace the rank-scan rounds
   (`sel[]` + `rk` counting loop, and `shared float sel[128]`) with the prototype's per-row
   max/ballot loop, wrapped in the existing `for (b < nb)` row loop:
   - register-resident per-lane experts `id0=t, id1=t+64`, recompute `pv=GF32(rlog)[b·m_exp+id]`
     sigmoid, `v=pv+F32(bias)[id]`, `isnan→-3.0e38`, invalid lanes `-inf`;
   - `for rank < top_k`: per-lane candidate compare (tie → lower id), `subgroupMax` / `subgroupMin`
     (id among max) / `subgroupBallot` / `subgroupShuffle` (winner's prob) → lane 0 writes
     `top_id[rank]/top_pr[rank]` (shared, 16 deep — top_k 8 fits); mark winner chosen;
   - `barrier();` then `t < top_k` normalizes: `ids[b·top_k+t]`, `rw[b·top_k+t] = top_pr[t]·inv·wscale`,
     `inv = 1/(Σ top_pr + eps)`.
2. **Take router.comp's empty-ballot fallback, not the prototype's**: the prototype's
   `lane = winners.x!=0 ? … : 32+findLSB(winners.y)` is UB on an empty ballot (fine at ne=128≥k=8,
   but router.comp:31 carries the `: 0u` park-on-lane-0 guard). Keep router.comp's 3-term form —
   this is the one place where copying the prototype verbatim would be a regression.
3. **Add `#extension GL_KHR_shader_subgroup_arithmetic` and `GL_KHR_shader_subgroup_shuffle`** to
   router_fused.comp (it currently declares only `_ballot`; the prototype relies on common.glsl's
   includes, router.comp declares all three explicitly — be explicit).
4. **Keep the production push (104 B, `tabs` 9th pointer) — do NOT port the prototype's 96-byte
   push** (it drops `tabs`). `Rec::dispatch` zero-resizes to `p.push_bytes`; engine and selftest
   both assert 104.
5. **Keep the NB multi-row GEMV body and `rlog` store** (bit-exact vs mmv per the existing
   selftest); keep Phase 2 (memoryBarrier → barrier → WG0-elected device AcquireRelease atomicAdd;
   loser WGs exit immediately, no polling); keep the closing WG's final `atomicExchange(rdone, 0)`
   Release reset.
6. **Engine side: nothing.** If the re-measure wins, the only `.rs` edit is the default policy:
   flip `router_fused_on()` (engine.rs:216) from opt-in `CHERRY_ROUTER_FUSED=1` to default-on with
   an opt-out (the L-027 "+1.4 ms/step" number measured the rank-scan tail; it does not carry over).

### n = 2..8: extends cleanly — but with a measured, not assumed, yes

- GEMV phase: production already mirrors mmv's per-row buckets via `NB` (row accumulators are
  register-independent ⇒ each row sums in exactly its solo-decode order ⇒ bit-exact for any
  `nb = next_pow2(n) ≤ 8`; `mmv_eff` gate keeps a tuned non-mmv bucket from arming).
- Tail phase: the closing WG serializes `nb × top_k = ≤64` ballot rounds ≈ negligible (vs the
  rank scan's ~32 K LDS compares/row that made L-027 lose). The relay still elects exactly one WG.
- The report's "do not generalize to n=2..8" applies to **the prototype file only** (single
  activation row). Production inherits multi-row support for free; spec=2 verify batches route
  through the same site (L-012's exemption is about *grouped experts*, not the router — fused rows
  stay bit-identical to solo rows, which is exactly what verify needs).
- Ship gate: keep the existing `k.n <= 8` arm, but promote per-bucket only after the end-to-end
  A/B at n=1,4,8 shows the win holds for the expert-phase interactions (see §3/§5). A one-line
  tightening `k.n == 1` in `arms_for` is the conservative fallback if the sweep is ambiguous.

## 3. Barrier / grouping interactions

- **Ungrouped region**: the router block sits after the attention `group_end` (engine.rs:3025) and
  before the ctrl groups (3316+). `Rec::dispatch` outside a group leaves a full barrier owed to the
  next command (gpu.rs:891), so fused-router → `moe_pair_order` (reads `ids`) → gate_up/down
  (read `ids`/`rw`) are barrier-serialized exactly like the old mmv+router pair. The single saved
  barrier is the *internal* mmv→router one — the dispatch-level barrier after the fused dispatch
  remains, so consumers see `ids/rw` through a real pipeline barrier; the intra-dispatch
  WG→closing-WG edge is carried by the rdone AcquireRelease RMW (production Phase-2 comment:
  invocation fence + WG barrier + device RMW chain).
- **rdone lifecycle**: `rec.fill(g, &b.rdone, 4, 0)` = sync + `CmdFillBuffer` + owed barrier
  (gpu.rs:974), placed before the dispatch in the CB → clears `fill_all` poison (engine.rs:3708
  poisons `rdone`) and any stale count; each CB `begin` already owes a full barrier, and the
  single global slice is touched by at most one dispatch at a time (barriers before/after) so the
  device-scope relay can never see a second concurrent writer. The shader MUST return `rdone` to
  0 (Release exchange) or every later fused dispatch on any CB wedges/ mis-elects — this is the
  one hard invariant.
- **Mutual exclusions (already correct, do not regress)**: `router_dedup` (P5 §5.3, n=2..8 bit-exact
  expert-weight dedup) requires `k.arms & 1 == 0` (engine.rs:3092) — the fused arm legitimately
  suppresses dedup; dedup keeps its own `dedup_rdone`/worklist and its explicit `rec.barrier(g)`
  for INDIRECT args (engine.rs:3159). Grouped decode (n≥2, default ON) shares the same router call
  site; the fused arm serves it too. Prefill (`gemm_moe`), emu and prof never arm.
- Grid invariant: `grid_x` push word must equal the recorded grid.x (128) — both come from
  `rt.rows()`; any future K-split would have to keep them in lockstep (the K-split recheck showed
  no robust win anyway, report table).
- Wave model: `local_size_x = 64` wave64 pipe via `g.pipe` (not `pipe_w32`); the relay's
  `subgroupElect() && gl_SubgroupID == 0u` covers a 32-wide subgroupSize too (2 subgroups/WG).
  All WGs reach both `barrier()`s on uniform control flow (`b < nb` guards only lane stores).

## 4. Selftest coverage needed

Already present (selftest.rs:4518–4573, `router_fused` block) and **must stay green unchanged**:
n ∈ {1,4,8}, one dispatch vs `mmv(FMT=0,NB)` + live `router.comp`, bitwise over rlog (n·128 f32),
rw (n·8) and ids (n·8 u32 words, bitcast); stale-`rdone` poison (`0xDEAD_BEEF` pre-write) cleared
by the in-CB fill; `push.0.len() == 104` assert. Because the reference lane dispatches the live
`router` pipe, the promoted max8 tail becomes the oracle automatically — no reference rework.

Gaps to add for the tail port (the prototype harness covered these; they must live in the engine
selftest to guard the production shader):

1. **Forced ties**: craft bias (selftest already owns a synthetic bias buffer) with ≥2 equal
   maximal scores so the tie-break-by-index paths (`v1==bv && id1<bi`, `subgroupMin`) are exercised
   and `ids` order is asserted; LCG draws do not hit ties.
2. **NaN**: NaN in the score path (`sigmoid(rlog)+bias` NaN ⇒ `-3.0e38` clamp; e.g. one synthetic
   weight row scaled to inf·0, or bias NaN) plus `-inf` bias — never select the clamped lanes, and
   `rw` must be bit-equal to the reference clamp.
3. **rdone read-back**: assert word 0 reads back 0 after each fused dispatch (currently only the
   pre-write poison is checked, not the exit state; the exit invariant is §3's hard requirement).
4. **Bucket edge n = 3** (nb=4, `nb<n` guard: tail must write only rows < n; outs are sized n —
   over-writes would also corrupt the arena neighbour).
5. Existing `moe_dedup` selftest (selftest.rs:526+) needs no change (dedup is armed only with
   `arms&1==0`), but run it in the same selftest invocation so the pair-exclusivity stays proven.

Verification ladder after the port: `glslc -O --target-env=vulkan1.3 -I$S router_fused.comp` +
`spirv-val --target-env vulkan1.3 --scalar-block-layout` (no GPU); then (GPU window) engine
selftest `router_fused` filter, greedy spec-check widths incl. 0 and 3 (L-012's 2/64-position
sensitivity case), then end-to-end 300-token/W=3 A/B `CHERRY_ROUTER_FUSED=0/1` before touching the
default, plus the cold-pool replay to confirm the report's cold 1.355x survives the real step.

## 5. Risks / open items

- **Win size at step level**: prototype's projected saving is 0.117 ms/step cold / 0.058 hot;
  the report's own caveat stands — it is far from the 0.112 ms/step floor (launch/relay/tail
  latency remains). The +1.4 ms/step L-027 regression must not be assumed gone; re-measure.
- **Tune-cache coupling**: the arm lives or dies by `mmv_eff("router", nb) == 0`; a persisted tune
  entry that moves the router to mmv3 silently disarms it. Expected behavior, but keep the arm
  visible in the ledger/toggle docs so a quiet disarm reads as one.
- Scope discipline: no `.rs` dispatch-site edit, no engine.rs push change, no 96-byte prototype
  push — layout stability is asserted in two places (engine.rs:3123, selftest.rs:4561).
