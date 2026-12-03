# L-025 — Unified Stage 25 Implementation Spec (decode polish: snapshot tax + 80-CU clamp + MoE locality + dspark_attn occupancy)

Status: **ready-to-execute plan** for `omp-beam-worker`, to run **after L-023b lands and after
D-UNION (qsa union-gather / det-sel) lands**. Authored 2026-11-28 by a read-only audit: no GPU,
no `cargo`, no `git` writes, no repo file touched. All anchors below were re-verified against the
tree as of 2026-11-28 ~20:10 (engine.rs = 4073 ln, serve.rs = 1183 ln, kv.rs = 914 ln,
dspark.rs = 633 ln, gpu.rs = 974 ln, tune.rs = 232 ln, attn_pf.comp = 256 ln,
dspark_attn.comp = 128 ln, mmv6.comp = 354 ln).

Unifies and reconciles: `plan-decode-80cu-and-moe-bw.md`, `plan-dspark-deep-speed-and-tdr.md`,
`plan-stage25-draft-roundtrip-and-roofline.md`, `plan-serve-live-32k-tax-fix.md`,
`plan-future-adaptive-draft-w.md` (parked). Where the blueprints disagree with the tree or with
each other, this document wins; §1 records every correction.

---

## 0. Tree state and conflict matrix (read first)

**Mid-edit (D-UNION, mtimes 20:04–20:07 at audit time): `engine/src/engine.rs`,
`engine/src/qsa.rs`, `engine/shaders/qsa_sel.comp`, `engine/shaders/qsa_union.comp`,
`engine/shaders/attn_qsa_u.comp`, `engine/src/selftest.rs`.** engine.rs line numbers have already
drifted (+16..+25) versus the earlier blueprints. **Re-anchor every site by the quoted symbol
text, never by a raw line number.** Do not edit `qsa*.comp`, `attn_qsa_u.comp`, `qsa.rs`, or the
QSA/attn_qsa regions of engine.rs — deterministic tie-break (D-DET) and union selection are
L-024/D-UNION territory, not L-025's.

**Do not touch `engine/shaders/gemm2.comp`**: L-023b (gemm2 f16 re-attempt) owns it, and the
L-023 postmortem (`note-l023-f16-postmortem.md`) binds: `CHERRY_GEMM2_F16` stays OFF, the Xt16
store→math extra `barrier()` is mandatory, never scale/flush with a nonfinite `Xabs` (`ds_max_u32`
orders raw bits; NaN outranks finite). Nothing in L-025 touches that file.

Already landed — do **not** re-implement:
- **Prefill TDR fix (plan-dspark-deep §1, plan-stage22)**: `attn_pf.comp:95` now reads
  `bool ksplit = kvn_fmt(KQ) || (p.window == 0u && khi > 49152u);` with the L-022 comment;
  engine.rs `ATTN_PF_SPLIT_FROM: usize = 49152` (engine.rs:151) and the unified `gz`
  (`if which == 0 && (sp[0] >= 12 || k.maxkeys.0 as usize > ATTN_PF_SPLIT_FROM)`, engine.rs ~2091)
  with `SWA visits stay unsplit`; serve.rs depth-aware chunk cap `if frontier > DEEP_PF_FROM
  { DEEP_PF_CHUNK.min(pf_cap) }` (serve.rs ~470). L-022 LOG entry exists (`engine/LOG.md:2020`).
- **G=36 4-lane split**: `gpu::mmv6_rpw` (gpu.rs:587-602) + shader `RPIO`
  (mmv6.comp constant_id 10, used at ~line 281) shipped in L-004. `moe_down` 1.5 ms figure is dead
  (L-004 measured the stage at 0.11 ms).
- **mmv6 codebook-in-LDS (TLDS) is already autotuned**: choices `3000+w` (LDS codebook) vs
  `3100+w` (cache codebook) are tuned candidates. The roofline "TLDS=1 experiment" is a no-op.

---

## 1. Blueprint reconciliation (evidence-backed corrections)

1. **The ~25 ms "live-only per-round gap" at 32k does not exist.** The serve-live audit
   (`plan-serve-live-32k-tax-fix.md` §1.1) exhaustively inventoried the live spec branch: the
   per-round engine call sequence is byte-for-byte the offline `spec-check` sequence
   (`spec_draft_round` serve.rs:781 → `run_cands_spec` serve.rs:785 → `spec_after_round`
   serve.rs:864); the deployed recipe is non-KVarN so `spec_after_round` seals nothing and
   `spec_rows_cap` returns `usize::MAX`; `qsa_frontier`/`qsa_disarmed` are host `Cell`s. Recorded
   numbers: live 32k W3 41.5–43.5 tok/s vs offline 36.4 tok/s — live is **≥** offline. What is
   real is a **per-turn** snapshot tax (35–60 ms per fresh 32k turn = 3–6, upper 8–14, ms/round
   *amortized over short turns*). Fix = Steps 1–2 below. The stage25 blueprint's gap table rows
   #1–#14 are per-turn or per-token host µs items, not per-round GPU-sync items.
2. **Batching the w draft `lm_head` matvecs is structurally impossible.** `plan-stage25`
   §2B option (iii) claims the w `h_corr` vectors are independent; they are not. In
   `dspark.rs::record_range` group 6 the Markov chain is serial: `chain(rec, g, mode, s)` reads
   `prev = dids_dev[(s-2)*TOPK]` — the *running argmax of step s-1* — and only then produces
   `hcorr[s·D]`, which feeds `ko.mmv(output.weight, ...)` for step s. The w full-vocab matvecs
   (~201024 × IQ3 bytes ≈ 1.3–1.5 ms each, matching the measured +4.5 ms at w=3) are on the
   chain's critical path by design. Their roofline floor (~0.4–0.5 ms each, bandwidth-only) is
   not reachable by any reordering. Killed; see §4 register.
3. **Single-submit draft+verify (device-side BAR verify tick) is a card of its own, not polish.**
   The verify batch rows are *embeddings* of `[anchor, draft_1..w]`; embeddings are gathered
   host-side from GGUF bytes (`Engine::spec_draft` does exactly that for the anchor:
   `model.embed_row` + `token_embd_norm` rmsnorm before `d.cur.write`). A device-side verify tick
   needs a device embedding-gather kernel for the target table plus a re-plumbed
   `run_cands_spec`/`forward` row-source path. Out of scope for L-025 (§4).
4. **`dspark_attn` phase-3 AV removal is bit-exact only with dual accumulators.**
   plan-dspark-deep §2.2A's "accumulate all keys (j=0..nk) into a[24]" changes the f32 summation
   order: today's result is `even_partial + odd_partial`. The bit-exact rewrite keeps the two
   parity partials in one thread (`a_even[24]`, `a_odd[24]`, sequential even-pass then odd-pass,
   final `a_even[pp] + a_odd[pp]`) — same association as today. Step 5 spells this out.
5. **f16 `S` in dspark_attn is lossless-but-acceptance-affecting, not bit-exact.** It changes
   phase-2/3 arithmetic → different draft ids. The target verify path is untouched, so the token
   stream stays identical (G3 `spec-check` must still report 0 mismatches); only acceptance rate
   and timing move. Gate it as its own A/B cell, behind a specialization constant.
6. **The 32k `spec-check --widths 0,3` 27-mismatch cell is D-DET's problem, not L-025's.**
   Mechanism: `qsa_sel.comp` pass-3/pass-4 `atomicAdd(s_out)` tie-bin emission order (per
   serve-live §2, and L-021c records run-to-run drift with 0 mismatches as routine). L-025 must
   *not* touch `qsa_sel.comp`. After D-DET lands, the tightened cells (max |dlogit| `0.00e0` at
   2040/2060/32000/90000, `park-check` with QSA forced) are acceptance work for L-024, and L-025
   gates run on the post-D-DET tree so any residual tie-drift is attributed correctly.
7. **MoE verify runs `mmv6` (`mmv_moe`), never `mmv7`**: engine.rs
   `let grouped = !prefill && k.n >= 2 && k.spec != 2 && !self.emu && …CHERRY_MOE7…` — L-012
   exemption intact (grouped verify measured 2/64 verify mismatches and 14.2 → 16.2 ms/step; do
   not revisit). So the pair-sort and the MoE WAVES clamp both apply at n=1 decode **and** n=4
   verify (`pairs = n·top_k` = 8 / 32).
8. **The dense WAVES clamp does not touch verify rounds.** In `mmv_l` the nb bucket is
   `(self.n - b0).min(16).next_power_of_two()` and `(100..4000).contains(&ch) && nb > 1 → ch = 0`;
   verify dense matvecs go through mmv7/gemm, not mmv6. Clamp condition `nb == 1 && !self.pf()`
   therefore fires only on solo decode steps (where q=48/o=72 WG underfill was measured). Adjust
   the expected verify deltas: verify-round wins come from the MoE half only.
9. **Naming/anchor fixes**: the host helper is `gpu::mmv6_rpw` (not "mmv6_rpw");
   `spec_draft` = engine.rs ~3731 (not 3657), `d.dids.read::<u32>(0, w * TOPK)` ~3796,
   `drafter_snap` ~3855, `submit_rec` ~3981, `spec_draft_round` ~3677, `run_cands_spec` ~2733,
   `spec_after_round` ~3596, `spec_rows_cap` ~3619+, `mmv_l` choice line ~1211, `mmv_moe` choice
   line ~1403, ids buffer `np = NMAX * hp.top_k = 8192` (engine.rs:847, `ids` alloc :881),
   `KVG_GAUGE` thread-local at :534, `ckf_min()` at :28, `ATTN_PF_SPLIT_FROM` at :151;
   serve.rs env scans in hot paths are `CHERRY_DBG_TOP2` at :728 and :825, plus
   `CHERRY_DBG_TOKENS` :916 and `CHERRY_KV_DEBUG` :933 (not "749/752/826"); the dtick word writes
   `dt[8]=nch_full, dt[9]=8, dt[10]=1, dt[12..14]=swa` live in **engine.rs `spec_draft`**
   (~3752–3757), not "dspark.rs 3735–3741"; `kv.rs` dsnap-carried line is `kv.rs:534` (exact);
   subcommands: `BenchDepth { depths, seqs, steps }` (main.rs:34/283), `SpecCheck` (main.rs:193/727).
10. **mmv6 specialization vector length**: `gpu::mmv6_spec_tl` currently returns **11** elements
    (fmt, moe, G, TLDS, waves, WG size, UNR, SGN, XLDS, KO, RPIO) and `mmv6.comp` uses
    constant_id 0..=10 → `SORTED` takes **constant_id = 11**, element index 11. XLDS is element 8
    (1-based 9), currently hard-wired `2`.

---

## 2. Steps (ordered; each independently adoptable/revertible)

Prerequisite for every step: tree contains L-023b + D-UNION; `git status` clean; fresh paired
baseline captured **before** any edit (Step 0).

### Step 0 — paired baseline (owner's GPU, zero code)
`AUX_PROF=1 … BenchDepth --depths 0,32768 --seqs 1 --steps N`, 3×, plus
`spec-check g2/deep32768.tokens --widths 0,3` wall ms/round and a live 32k short-turn cell with
`CHERRY_SERVE_TIME=1` (`tick-to-fwd − fwd` per round). Save the stage table (dense q/o tags via
`rec.tag` in `mmv_l`, `moe_gate_up`/`moe_down` tags set in `mmv_moe`). AUX_PROF absolute scale is
inflated — compare deltas/ratios only.

### Step 1 — F-A: stop riding the drafter snapshot on deep checkpoints (one line + gate)
File: `engine/src/kv.rs`, inside `pub fn checkpoint` (fn at :500), exact current line :534:
```rust
// now:
let dsnap = if e.spec.map_or(false, |sp| sp.res == r && sp.dlen == pos) { e.drafter_snap(pos)? } else { None };
// becomes (depth-gated):
let dsnap = if pos <= dsnap_ckpt_max()
    && e.spec.map_or(false, |sp| sp.res == r && sp.dlen == pos) { e.drafter_snap(pos)? } else { None };
```
`dsnap_ckpt_max()`: file-local `OnceLock<u32>` over `CHERRY_DSNAP_CKPT_MAX_TOKENS`, default
**8192**. Env-name conflict check passed (existing: `CHERRY_DSNAP_TOTAL_MIB` kv.rs:201,
`CHERRY_DSNAP_MAX_MIB` engine.rs `snap_max_bytes` ~3840).

Semantics: a >8192-position fork/takeover from that checkpoint resumes **plain decode** — the
exact today-behavior at ≥ ~60k positions where the 128 MiB `snap_max_bytes` cap already returns
`None` (size comment engine.rs ~3813: ~2.1 KiB/token linear + ~4 MiB rings ≈ 71 MiB at 32k). A
threshold move, not a new failure class. Hot resume (`drafter_state()` hit, serve.rs:351) and the
end-of-turn `set_dsnap_end` snap (serve.rs:895-898) are untouched. `Ckpt.dsnap` is a strictly
optional rider on the fork/detach paths (kv.rs:445-453).
Do **not** extend the gate to `qsa_snapshot` (kv.rs:531): on `--ram-kv` a disarmed next batch
fails the arm check and the job dies; 17.6 MiB ≈ 1.3 ms stays.

Expected: −15…−30 ms per deep turn (the entire prompt-end `drafter_snap`).
Gates: `spec-mt g2/deep131072 --steps 64 --width 3 --draft intuit` 6/6 (its A4 branch sits at
pos ≤ ~500 → unaffected by the gate); `state-check` 8/8; `park-check --ctx 2048,16384` 12/12;
`e2e_stress.py --l021` 64/64; `e2e_stress.py --only 11`; live `"word "*32000` + 32 tok,
`CHERRY_SERVE_TIME=1`, per-turn wall before/after.

### Step 2 — F-C then F-B: hot-path env hoists, then take the end-of-turn snap off the critical path
**F-C (free, land with Step 1):** `src/serve.rs` — replace the per-call `std::env::var(...)`
scans on the per-round/per-token path with file-level `OnceLock<bool>`s: `CHERRY_DBG_TOP2`
(:728, :825), `CHERRY_DBG_TOKENS` (:916), `CHERRY_KV_DEBUG` :933 if it is on the worker loop
path (verify placement while editing).

**F-B (only if Step 0/1 measurement shows the end-of-turn `finish_done` snap is significant):**
split `Engine::drafter_snap` (engine.rs ~3855) into issue/finish:
- `drafter_snap_issue(pos) -> Result<Option<PendingSnap>>`: today's body up to
  `rec.host_barrier(g)` + `gpu::submit(g, g.cq, rec.cb, f)` **without** `submit_rec`'s blocking
  `gpu::wait`; returns `PendingSnap { fence, stage: Slice, total, pos }`. The stage must be a
  **dedicated fresh host slice** (`host_arena.alloc`, power-of-two) instead of the shared
  `dsnap_stage` RefCell (engine.rs :754/:3844) while pending.
- `drafter_snap_finish(&mut PendingSnap) -> Result<DraftSnap>`: wait + `stage.read::<u8>` memcpy,
  destroy fence/free cb.
- `drafter_snap` stays as the wrapper (issue + finish) for all existing callers
  (`kv.checkpoint` path unchanged; `drafter_restore` unchanged).
- Worker: `pending_dsnap: Option<(usize /*seq*/, PendingSnap)>` on the spec worker; drain at the
  top of the loop iteration and unconditionally before (a) any `drafter_restore`, (b) any
  `snap_stage` user, (c) shutdown, then `kv.set_dsnap_end`. DMA+memcpy then overlap the next
  request's GPU-bound prefill.
Risk: staging-ownership state machine — keep it to the single `Option` slot; if it grows, drop
F-B (F-A already keeps ~half).
F-A+F-B combined target: −35…−60 ms/turn on short deep turns.

### Step 3 — dense/MoE decode occupancy clamp (`CHERRY_DENSE_WGS_MIN`)
Bit-identical by construction: `row0 = ((gid.x + gid.y·32768)·WAVES + wave)·RPW` (mmv6.comp:298)
reassigns rows to waves only; each row keeps its `lane/LPR` group ownership, `g = ib; g < G;
g += LPR` order, the `subgroupShuffleXor(4,2,1)` reduction, and identical staged `x`/codebook
values. Lowering WAVES changes nothing per row.

3a. `engine/src/tune.rs` — add next to `pub fn mmv6_choice` (:28):
```rust
/// Lower mmv6 WAVES until the grid has at least `min_wgs` workgroups (pair-multiplied for MoE).
/// Preserves the 3000+/3100+ codebook class and all per-row math.
pub fn mmv6_min_wgs(t: &Tensor, ch: Choice, pairs: u32, min_wgs: u32) -> Choice {
    if min_wgs == 0 || !(3000..4000).contains(&ch) { return ch; }
    let base = if ch >= 3100 { 3100 } else { 3000 };
    let wv = ch - base;
    let rpw = gpu::mmv6_rpw(t.fmt, t.k()) as u32;
    let wgs = |w: u32| (t.rows().div_ceil((rpw * w) as usize) as u32).saturating_mul(pairs);
    if wgs(wv) >= min_wgs { return ch; }
    for w in 1..wv { if wgs(w) >= min_wgs { return base + w; } }
    base + 1
}
```

3b. `engine/src/engine.rs` — knob beside `ckf_min()` (:28): `fn dense_wgs_min() -> u32` reading
`CHERRY_DENSE_WGS_MIN` through a `OnceLock<u32>`, **default 0** (off) during A/B.

3c. `mmv_l` (fn at :1194): immediately after `let ch = if v2 { self.choice(t, false, nb)? } else
{ 0 };` (~:1211) add
```rust
let ch = if nb == 1 && !self.pf() && v2 { crate::tune::mmv6_min_wgs(t, ch, 1, dense_wgs_min()) } else { ch };
```
(head/lm_head is a no-op: ~3.1k WGs already; `nb == 1` ⟺ `self.n == 1` solo decode.)

3d. `mmv_moe` (fn at :1399): after `let ch = if !self.emu { self.choice(t, true, 1)? } else { 0 };`
(~:1403) add
```rust
let ch = if ch >= 3000 { crate::tune::mmv6_min_wgs(t, ch, pairs, dense_wgs_min()) } else { ch };
```
Only occupancy hole fixed: `ffn_down_exps` NVFP4 fmt10 `3008 → 3004` at n=1
(36·8·8=…: rows 2304, RPW 16, wv 8 → 18 WGs × 8 pairs = 144 < 160; wv 4 → 288 WGs).
Gate_up (`3004/3008/3008/3002` → 576/288/288/1152) and fmt11 down (1152) are no-ops; n=4 verify
(pairs=32) is a no-op.

3e. **Do not** bump `CANDIDATES_VERSION` (tune.rs:78, currently 19), touch the tune cache,
`gpu::mmv6_rpw`, or add split-K to mmv6 (`split_k()` engine.rs:542 is gemm/prefill-only; adding
split-K would change reduction order and break G3). Tuning stays authoritative; this is a
decode-time floor on its output.

A/B cells (paired 3×, Step 0 harness): `0` / `80` / `160`. Expected grids at 160: q
`3008→3002` = 192 WGs, o `3004→3001` = 288 WGs, fmt10 down 288 WGs; at 80: q 96, o 144.
160 maximizes CU coverage; 80 pays less per-WG redundant x/codebook staging (o's `XP` ≈ 13 KB/WG;
mmv6.comp:301-319). Adopt the winner only if its target stages (`q`, `o`, `moe_down`) move; a
cell neutral within noise is cancelled and its toggle not deployed.

### Step 4 — MoE expert-stream locality: stable ascending-expert pair order (`CHERRY_MOE_SORTED`)
Both mmv6-MoE consumers (n=1 decode, spec=2 verify) benefit; mmv7 untouched; ids destination
slots untouched — only the *order in which grid.z slices stream experts*.

4a. New shader `engine/shaders/moe_pair_order.comp` (build.rs auto-discovers `shaders/*.comp`;
no build.rs change). 1 WG / 64 threads, push `{ uint64_t ids; uint pairs; }`:
```glsl
// stable ascending permutation by expert id: for slot p < pairs,
// rank = #{q < p : ids[q] < ids[p]} + #{q < p : ids[q] == ids[p] && q < p}; write ids[64 + rank] = p.
```
O(pairs²) ≤ 64². Guard: engine dispatches only when `pairs <= 64` (verify/decode: 8 or 32;
`CHERRY_MOE7=0` fallback n=8 decode: 64). Scratch `ids[64 .. 64+pairs]` is free for every target:
the ids buffer is `np = NMAX·top_k = 8192` u32 (engine.rs:847/:881).

4b. Dispatch site: `engine/src/engine.rs`, the MoE visit block — immediately after the decode
router dispatch (`rec.dispatch(g, &p, &push, (k.n as u32, 1, 1));`, ~:2196) and before the
`let prefill = …` branch (~:2197), gated `!prefill && !grouped && !self.emu && pairs <= 64 &&
moe_sorted()`. Reuse the same `b.ids.addr` and `pairs` values already pushed to `router`/
`mmv_moe` — same recorded `Rec`, so it replays inside the existing visit group. `grouped` is the
local `let grouped = …` (L-012 condition, ~:2207) — read it before the branch or hoist the
dispatch below the `let grouped` line; `mmv_moe` runs in exactly the `!prefill && !grouped`
paths (:2221 and :2231 plus the `!g_gu` inner arm — `g_gu == g_dn == grouped`, so one gate
covers both).

4c. `engine/shaders/mmv6.comp`: add
```glsl
layout(constant_id = 11) const uint SORTED = 0u;   // 1: ids[64+z] holds the stable pair permutation
```
and at the MOE pair mapping (~:289):
```glsl
uint slot = gl_WorkGroupID.z;
pair = SORTED != 0u ? GU32(p.ids).v[64u + slot] : slot;
if (pair >= n) return;
```
`pair` continues to index `ids` (→ `e`, `escale`), `xr = pair / p.xdiv` (:294) and `y[pair]`
(:347). Per-pair dot products and destinations unchanged → bit-identical output.

4d. Plumbing (deliberately avoids touching `selftest.rs`, which D-UNION is editing):
- `gpu::mmv6_spec_tl(fmt, moe, k, waves, tlds, sorted: bool)` → 12th element
  `if moe && sorted {1} else {0}`; the `mmv6_spec` wrapper (gpu.rs) passes `false` →
  selftest call sites (:58/:266/:290/:672) compile unchanged.
- `tune::mmv6_choice(t, moe, c, pairs, sorted)` → forwards to `mmv6_spec_tl`.
- `tune.rs:180` (tune_one replay) passes `sorted = false` — **critical**: tune_one's synthetic
  ids buffer is `64` entries of `i*13 % 128` with no `ids[64+]` scratch; a sorted-spec pipeline
  there reads garbage pair indices.
- `Engine::mmv_pipe(t, moe, nb, ch, pairs, sorted)` (engine.rs :1157): `mmv_l` passes `false`;
  `mmv_moe` passes `pairs <= 64 && moe_sorted()`.
- `fn moe_sorted() -> bool` = `OnceLock` over `CHERRY_MOE_SORTED == "1"`, default **off**.
  Dense mmv6 pipelines keep element 11 = 0 → cached pipelines unaffected.

4e. Optional falsifiable probe (own A/B cell, only if 4a–4d wins): `CHERRY_MOE_XLDS=0` forces
`XLDS` spec element (index 8) to `0` for MoE choices in `mmv6_spec_tl` — at n=1 all 8 pairs share
one x row, so the per-WG padded staging (`XP[G*17]` ≈ 9.8 KB) may be pure overhead. Codebook and
group order untouched → output bit-identical. Keep only on a paired win; else delete.

Gates for Steps 3–4: G1 `selftest` 0 FAIL (add a `moe_pair_order` permutation test to
`selftest.rs` — identity at distinct ids, stable ranks with duplicates — **after** D-UNION's
selftest edits land; rebase this file first); G2 KL short+deep nonfinite 0; G3 `spec-check
ref/long.tokens --widths 0,3` and `multi-check`/`decode-check` **bit-identical** — any diff means
a reduction-order assumption above is wrong → revert that cell (do not re-pin); G4 `state-check`
unchanged. Adopt via paired AUX_PROF deltas on `q`, `o`, `moe_gate_up`, `moe_down` + whole-step
`BenchDepth` at depths 0 and 32768, 3× each.

### Step 5 — dspark_attn occupancy: drop `AV` (bit-exact), then probe f16 `S`
File: `engine/shaders/dspark_attn.comp` (128 ln). Current LDS ≈ 49 KB: `QS[24][32]` vec4
12 KB (:23), `S[24][256]` f32 24 KB (:24), `ML[48]` :25, `AV[24][128]` f32 12 KB (:26). RDNA2
CU = 64 KB LDS → >32 KB per WG pins 1 WG/CU.

5a. **Bit-exact AV removal.** Rewrite phase 3 (:95-122) so threads with `t < 128` own dim
`dd = t` and compute **both parity partials sequentially**:
```glsl
// dd = t (t >= 128 idle in phase 3):
float a_even[24], a_odd[24];   // each: v-load + S[pp][j] * v, same code path as today
for (uint j = 0u; j < nk; j += 2u) { /* v(key k0+j) -> a_even[pp] += S[pp][j] * v */ }
for (uint j = 1u; j < nk; j += 2u) { /* v(key k0+j) -> a_odd[pp]  += S[pp][j] * v */ }
// write: dst.v[130*pp + 2 + dd] = a_even[pp] + a_odd[pp];   // same association as today's a + AV
```
Delete `AV` (:26), the `half_ == 1` store, and the phase-3 `barrier()`. Summation association is
unchanged (even-ascending then odd-ascending partials, added last) → bit-identical. LDS
49 → 37 KB: saves 12 KB + 1 barrier but still 1 WG/CU alone.
Cost: 48 float accumulators in one thread (was 24) — watch for spills (ISA check or occupancy
probe); if spills eat the win, keep the change for the barrier/LDS alone or drop.

5b. **f16 `S` probe (own cell, specialization constant).**
`layout(constant_id = 0) const uint F16S = 0u;` → `shared float16_t S16[24][256]` when 1; phase 1
stores `float16_t(d[pp] * p.scale)`, phase 2 max/exp/sum over converted values (keep `ML` f32),
phase 3 reads `float(S16[pp][j])`. Total LDS → ≈ 25 KB → **2 WGs/CU**. Not bit-exact: changes
draft ids only (chain/topk consume them); the target verify kernels are untouched, so G3
`spec-check` must still report **0 token mismatches** (this is the gate), while acceptance counts
and ms/round may move. Host plumbing: one new spec element on the `dspark_attn` pipe build site in
`dspark.rs::record_range` (the `dispatch_indirect` region), driven by `CHERRY_DSPARK_F16S`.
Adopt only on a measured draft-round win at 32k/131k depths; if neutral, ship 5a only.

Not doing (recorded in §4): hoisting Q out of LDS (bandwidth trade, blueprint D says no),
chunk 512 (incompatible with 2 WG/CU at f32 S, +24 KB; parked), q8_0→f16 drafter KV (attention is
~0.29 ms of a GEMM-bound round), merge-kernel unroll (nch runtime loop).
Verification: `selftest` dspark references (dspark_mix/dspark_bias synth tests at :434-520; the
attention parity check lives in the dspark block of `selftest.rs` — re-anchor after D-UNION),
plus `spec-check` + `spec-mt` per Step 3–4 gate list.

### Step 6 — ledger, deploy, cleanup (repo ground rule 4)
Persist **only winning toggles**: deploy values in the bundle config
(`deploy/` + `configs/shell-cherry-inkling2.toml` flow), new `## L-025` section in
`engine/LOG.md` (measured before/after: per-stage AUX_PROF table, BenchDepth deltas, per-turn live
32k wall, G1–G4 results, adopted `CHERRY_DENSE_WGS_MIN` / `CHERRY_MOE_SORTED` / `CHERRY_DSNAP_*`
/ F16S states), `kernel-kb/records/` entries per changed kernel attempt, cancelled cells
explicitly recorded (with the falsified numbers), and `note-*`-level dead-ends appended to
`kernel-kb/deadends.md` if any cell is rejected. Delete all throwaway harnesses. Commit message
carries the gate one-liners. Deploy via the component's normal `deploy/install.sh` flow; never
touch `/mnt/dura/inkling/lkg-L013/` or its tag.

---

## 3. Verification matrix (owner's GPU; the author ran none)

| Cell | Command | Pass |
|---|---|---|
| G1 kernels | `selftest` (0 FAIL; new pair_order test) | hard |
| G2 KL | short + deep32768 KL, nonfinite 0 | hard |
| G3 bit-exact | `spec-check ref/long.tokens --widths 0,3`, `multi-check`, `decode-check` | bit-identical for Steps 3, 4, 5a; 0 mismatches (acceptance may move) for 5b |
| G4 state | `state-check` 8/8, `park-check --ctx 2048,16384` 12/12 | hard |
| MT | `spec-mt g2/deep131072 --steps 64 --width 3 --draft intuit` 6/6 | hard (Steps 1–2) |
| e2e | `e2e_stress.py --l021` 64/64, `--only 11` | hard |
| Stage timing | `AUX_PROF=1 BenchDepth --depths 0,32768 --seqs 1` 3× per cell; read q/o/moe_gate_up/moe_down/total | adopt only on win |
| Live | `"word "*32000` + 32 tok, `CHERRY_SERVE_TIME=1`: per-turn wall (Steps 1–2); `tick-to-fwd − fwd` per round (expected ≈ 0 per-round carry — that is the serve-live falsification clause: if a ≥256-token live turn *still* shows a 13–14 ms/round gap, the cause is outside serve.rs — next suspects: sdk/serve SSE flush, ram-kv gather variance, scheduler; stop, do not chase kernels) | report |

Reject any cell whose target stage is unchanged within noise; never re-pin a bit-exact gate.

---

## 4. Register: explicitly rejected / deferred (with reasons, so nobody re-litigates)

- **QKV fusion** (one kernel for q/k/v): rejected upstream — three tensors differ in M, format, x
  and norm controls; the three visits already share one dispatch group; zero win over the clamp.
- **split-K in mmv6 / RPW changes**: break per-row reduction order → G3 fail. Never.
- **Grouped MoE verify**: L-012 measured 2/64 verify mismatches + 14.2→16.2 ms/step. Never.
- **Batched w × `lm_head`** (stage25 §2B(iii)): infeasible — serial Markov chain via
  `dids_dev[s-2]` (§1.2). If a future card wants the 4.5 ms back, the only lossless lever is an
  *approximate draft top-k* (drafts may be wrong, never unsafe — verify keeps the stream exact);
  that is a research card with its own acceptance-rate sweep, not L-025.
- **Device-side BAR verify tick / draft+verify single submit**: needs a device embedding-gather
  kernel + row-source re-plumb of `run_cands_spec`; separate card, design first (§1.3).
- **Adaptive draft W / AdaSD stopping** (`plan-future-adaptive-draft-w.md`): stays PARKED,
  default off, documentation only — its C(n) table still carries interpolated n=5..7 values that
  must be re-measured before it even opens. Not L-025.
- **`qsa_sel` deterministic tie-break** and union-gather: D-DET/D-UNION (L-024), in flight now.
- **gemm2 anything** (RAW=1 alignment, v_perm ISA probes, swizzle): L-023b owns the file; L-023
  NaN postmortem constraints apply.
- **mmv7 NB 4→8**: no-op — `mmv_l` chunking already emits the 8-row bucket via
  `next_power_of_two` (mmv7 spec carries `nb`; verify n ≤ 8 = DBLOCK).
- **TLDS=1 experiment**: already autotuned (3000 vs 3100 classes).
- **dspark chunk 512 / drafter KV f16 / Q-hoist / merge unroll**: §2.5 "not doing" reasons.

---

## 5. Five-line summary

1. Live 32k "per-round tax" is a dead premise (serve-live inventory + live ≥ offline in LOG):
   the real cost is the per-turn drafter snapshot — gate it at `kv.rs:534`
   (`CHERRY_DSNAP_CKPT_MAX_TOKENS`, default 8192) and optionally make `drafter_snap`
   issue/finish-async (F-B); hoist the four hot `std::env::var` scans in serve.rs.
2. Dense decode q/o underfill is a tune-choice artifact (`3008`/`3004` = WAVES 8/4 → 48/72 WGs):
   add `mmv6_min_wgs` in tune.rs + `CHERRY_DENSE_WGS_MIN` clamp in `mmv_l` (nb==1, !pf) and
   `mmv_moe` (pairs) — per-row math byte-identical; A/B 80 vs 160, adopt on paired AUX_PROF win.
3. MoE locality: stable ascending-expert permutation in `ids[64..]` via new
   `moe_pair_order.comp` (dispatch right after the decode router, gate `!prefill && !grouped &&
   pairs<=64`), consumed by mmv6 through `SORTED` constant_id 11 + a 12th spec element threaded
   through `mmv6_spec_tl`/`mmv6_choice`/`mmv_pipe` with `tune_one` pinned to `sorted=false`;
   optional `CHERRY_MOE_XLDS=0` probe cell.
4. dspark_attn: delete `AV[24][128]` with dual parity accumulators (bit-exact, −12 KB, −1
   barrier), then f16-`S` behind a spec constant to reach ~25 KB LDS → 2 WGs/CU — acceptance-rate
   effect only, G3 mismatches must stay 0.
5. Everything else from the blueprints is landed (L-022 TDR, G=36 lanes), structurally infeasible
   (batched lm_head, QKV fusion), owned elsewhere (gemm2/L-023b, qsa_sel/D-DET), or parked
   (adaptive W, chunk-512, device-side verify) — the register in §4 is final; land order
   1 → 2(F-C) → 3 → 4 → 2(F-B) → 5, one gated commit each, winners only in the L-025 ledger.
