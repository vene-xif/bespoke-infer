# Phase 3 spec — 4-slot batched DFly2-KV verify (B=4, W=7 → n=32)

Status: design only (read-only review, 2026-12-02). No repo file was modified, no GPU touched.
Scope: `src/serve.rs`, `engine/src/engine.rs`, `engine/src/qsa.rs`, `engine/shaders/qsa_*.comp`,
`engine/shaders/attn_qsa*.comp`, `engine/shaders/dspark_*.comp` (inject only).

All `file:line` anchors are as read today on this core. Claims marked **[V]** were read in source;
**[I]** is inference that needs a GPU/counter measurement.

---

## 0. Executive summary and three findings that change the plan

1. **The "0 B draft KV/conv" assumption is half wrong [V].** DFly2 (DFlash-2) has **0 B conv**
   (`state/frnn/latent/corr/joint_*` are `dummy` for `DraftKind::Dflash2`,
   `engine/src/dspark.rs:480-484`) but **21.9 MiB of per-layer KV per drafter state**:
   `n_layer(5) × 2 × ring_cells(2112) × KV_POS(1088) = 22,978,560 B`, allocated once at
   `dspark.rs:517-521`, `DFLASH2_RING = 2112` at `dspark.rs:24`. Four attached slots therefore need
   **4 ring sets = 87.8 MiB (+65.8 MiB over today)** or the 4 sequences collide in one ring
   (ring index is `pos % ring_cells`, `shaders/dspark_nrq.comp:26-28`). This is the real cost of B=4.
2. **`spec=2` at n ≥ 16 already routes to the prefill kernels [V].** `prefill =
   (k.pf() || n>=2 && pf_fam("moe")) && !emu` (`engine.rs:5036`) and `k.pf() = n >= gemm_min()`
   with `gemm_min() = 16` (`2552-2554`, `1039-1041`). No `spec` check there. What the `spec != 2`
   gates actually do is (a) **strip the fused prefill accelerators** (gu_q8/down-TK64/ctrl arms/
   Tier-2 arm bits) and (b) **hard-fail on a BSOA gate_up layout** (see §3.2, item 1 — this is a
   runtime `ensure!`, not a perf gate). So Part 3 is "lift the arm gates + accept the numerics
   contract change", not "switch kernel families".
3. **The bit-losslessness oracle cannot survive n ≥ 16 [V+proof].** Every shipped spec guarantee
   is "verify rows bit-identical to solo decode" (`main.rs:931-932` `spec-check PASS: greedy
   streams bit-identical`; `engine.rs:4138-4141`). Solo decode at n=1 runs mmv/mmv6/attn3; a
   32-row verify runs gemm_mmq/gemm_moe/attn_pf. Those are different reduction orders by
   construction. Phase 3 must therefore ship behind an explicit opt-in (`CHERRY_SPEC_B4=1`) with a
   new oracle (§3.3) and a documented demotion path. **Do not land it default-on.**

Parts 1 and 2 are independent of (3): they are mechanical and can be validated against the
*current* (decode-kernel) numerics by forcing the prefill family at n=8 with `AUX_GEMM_MIN=2`
(`engine.rs:1039`) — then a 32-row batch must be **bit-identical per row** to 4 separate 8-row
batches (see §4, gate V3). That is the real acceptance test for the batching machinery itself.

---

## 1. `src/serve.rs` — batched round for up to 4 attached slots

### 1.1 What exists (single-slot assumption, all of it)

| site | code | assumption |
|---|---|---|
| `serve.rs:435-443` | `if e.borrow().spec.is_some() { let keep_on = active.len()==1 && active[0].spec && cands_ok(&active[0]); if !keep_on { e.borrow_mut().spec_off()?; for a in active { a.spec=false } } }` | one attached slot; a single global `spec_off` |
| `serve.rs:456` | `if e.borrow().has_draft() && e.borrow().spec.is_none() && o.spec_w > 0 && active.len()==1 && e.borrow().topk` | attach only when alone |
| `serve.rs:510-565` | round gate `e.borrow().spec.is_some() && active[0].spec && active[0].fed >= prompt.len() && tokens.len() >= 64` → `spec_round(&mut e, &mut kv, &mut active[0], sp.res, anchor, pos0, w)` | one verify batch = one slot |
| `serve.rs:929-1045` | `spec_round` | one draft CB, one verify batch, accept/sample/commit/emit inline |
| `serve.rs:1036` | `e.spec_after_round(w+1, k)` | one `Spec` |
| `serve.rs:1075-1080` | `finish_done`: `if e.spec.is_some() { e.spec_off() }` | detaching any slot detaches all |
| `engine.rs:6425-6435` | `if spec != 0 { d.inject(&k, rec, spec==1) }` | **inject runs on verify too**, with one `ctl` block and one drafter KV |
| `engine.rs:7891-7920` | `spec_round_end` reads one 16-word `hand` block | one device handoff |

`spec_round` is otherwise already per-slot-clean: `pos0`, `w`, `kv_cap`, `spec_rows_cap`,
`reserve_or_park`, KV commit, emit, stop handling, `a.pending` all take `a`/`res`/`pos0`.

### 1.2 New shape

Add `const SPEC_B4_MAX: usize = 4;` in serve (or `engine::spec_batch_max()`, §3.2).

* `Active` gains `spec_slot: Option<u8>` (drafter slot 0..3) — `a.spec: bool` stays as the
  fast-path flag and must always equal `spec_slot.is_some()`.
* Gate: batched rounds enabled iff `e.borrow().spec_batch() >= 2 && active.len() <= 4`.
  `active.len() > 4` keeps the current solo attach (slot 0), because a 5th drafter state is not
  budgeted. Concurrency cap 1 in this worker mode makes `active.len() <= 4` the common case.

### 1.3 Exact edits

**(a) Prune (replaces `435-443`).** Per-slot validity, no global teardown:

```rust
// drop only slots whose job/slot state went stale this tick
let detach: Vec<usize> = active.iter().enumerate().filter_map(|(i, a)| {
    if !a.spec { return None; }
    let ok = cands_ok(a) && kv.seq(a.seq).res.is_some() && a.pending.is_some()
        && (a.fed >= a.job.prompt.len());
    (!ok).then_some(i)
}).collect();
for i in detach {                       // i descending not needed: detach by res
    let res = active[i].job_res();      // or kv.seq(a.seq).res
    e.borrow_mut().spec_detach_slot(res)?;   // new: spec_off_slot
    active[i].spec = false; active[i].spec_slot = None;
}
```
Note: today the prune also detaches when `active.len() > 1`; that condition disappears.
`finish_done` (`1075`) becomes `if let Some(res) = a.spec_res { e.spec_off_slot(res)? }` and
**must not** call the global `spec_off` — otherwise a finishing job wipes the other three
slots' drafter state (and their pending conv rewind, `engine.rs:7553+`).

**(b) Attach (replaces the `active.len()==1` condition at `456`).**

```rust
if e.borrow().has_draft() && o.spec_w > 0 && e.borrow().topk {
    for i in 0..active.len() {
        if active[i].spec || e.borrow().spec_slots_full() { break; }
        let a = &active[i];
        // unchanged per-slot preconditions: fed==reused, cands_ok, reused<draft_ctx, res live
        // unchanged hot / snapshot / fresh restore ladder (474-500), but keyed on `a`:
        let slot = e.borrow_mut().spec_attach_slot(res, reused, o.spec_w, 0, Some(sgen))?; // -> u8
        active[i].spec = true; active[i].spec_slot = Some(slot);
    }
}
```
Slot assignment = lowest free index, iterated in `active` order (stable: `active` is admission
ordered). The three-branch ladder (hot state / host snapshot / fresh) stays as-is; only
`drafter_state()` must become `drafter_state_slot(slot)` (§1.5).

**(c) Round selection (replaces `510-528`).** Build the round set first, then either the solo path
(byte-identical to today) or the batched path:

```rust
struct Rd { act: usize, res: usize, anchor: u32, pos0: usize, w: usize }
let mut rds: Vec<Rd> = vec![];
for (i, a) in active.iter_mut().enumerate() {
    if !a.spec || a.fed < a.job.prompt.len() { continue; }
    let Some(anchor) = a.pending else { continue };
    if kv.seq(a.seq).tokens.len() < 64 { continue; }               // unchanged 64-token floor
    let sp = e.borrow().spec_slot_of(kv.seq(a.seq).res.unwrap()).unwrap();
    let pos0 = kv.seq(a.seq).tokens.len();
    let room = a.job.max_tokens.saturating_sub(a.generated.len());
    let kv_cap = (kv.npages*256).min(MAXPAGES*256).min(o.n_ctx);
    let w = sp.w.min(room.saturating_sub(1)).min(e.borrow().spec_rows_cap(pos0)-1)
              .min(kv_cap.saturating_sub(pos0+2));
    if w >= 1 && pos0+w+2 <= e.borrow().draft_ctx() && kv.seq(a.seq).res == Some(sp.res) {
        rds.push(Rd{ act:i, res:sp.res, anchor, pos0, w });
    }
}
if rds.len() >= 2 && e.borrow().spec_batch() >= 2 {
    rds.truncate(4);            // deterministic: first 4 by admission order
    // page reservation for all rounds first; a failure demotes that slot to a plain tick
    for r in &rds { if let Err(err) = reserve_or_park(&e.borrow(), &mut kv, r.res_seq, r.pos0+r.w+2) {
        eprintln!("[serve] {err:#}"); /* detach slot, drop r from rds */ } }
    if rds.len() >= 2 {
        match batched_round(&mut e.borrow_mut(), &mut kv, &mut active, &rds) { ... continue on Ok }
    }
} else if rds.len() == 1 {
    // today's path verbatim (spec_round with the solo engine API) — keeps W<=7 behaviour bit-exact
}
```
Guard: `Σ(r.w+1) <= 32` and `r.w+1 <= 8` (per slot) are automatic (`w <= DBLOCK-1 = 7`,
`rds.len() <= 4`); assert both before dispatch.

**(d) `batched_round` (new fn, next to `spec_round` at `929`).** Two calls + the existing tail:

```rust
fn batched_round(e: &mut Engine, kv: &mut Kv, active: &mut Vec<Active>, rds: &[Rd]) -> Result<()> {
    let rounds: Vec<engine::RoundSlot> = rds.iter().map(|r| engine::RoundSlot{
        slot: active[r.act].spec_slot.unwrap() as usize, res: r.res,
        anchor: r.anchor, pos0: r.pos0, w: r.w }).collect();
    // 1 draft CB per slot + 1 verify CB (cands), host-side accept. No device handoff in phase 3.
    let cands: Vec<Vec<Vec<(u32,f32)>>> = e.spec_round_batch(&rounds)?;   // §1.5
    for (j, r) in rds.iter().enumerate() {
        let a = &mut active[r.act];
        let greedy = a.job.params.temperature <= 0.0;
        // accept loop lifted verbatim from 982-1019 (greedy + spec_accept branches),
        // drafts from e.spec_round_batch's per-slot drafts (returned alongside cands)
        let (drafts, accepted, final_tok) = accept_greedy_or_sampled(a, &cands[j], r.w, greedy, e)?;
        spec_round_commit(e, kv, a, r.res, r.anchor, r.pos0, r.w, &drafts, accepted, final_tok)?;
    }
    Ok(())
}
```
**(e) `spec_round_commit` (extracted from `spec_round:1021-1045`)** — the block from `if a.t1.is_none()`
through `e.spec_after_round(...)` becomes a free function taking `(a, res, pos0, w, drafts,
accepted, final_tok)`, calling `spec_after_round_slot(res, w+1, k)`. `spec_round` then calls it
too, so the solo and batched paths share one commit (and one emit/stop/stat block). Do **not**
duplicate this code — the stop/disconnect/`max_tokens` semantics at `1021-1035` are subtle
(`k` counts emitted drafts, `cont` decides the rewind).

**(f) Timing/telemetry**: `tw` counters (`533-540`) keep the solo semantics; the batched path
adds `tw.4 += rds.len()` and prints "spec rounds / rows / batches" so the accept rate per slot is
observable (`a.draft_n`/`a.draft_acc` already per job).

### 1.4 Failure semantics

* A batched round that errors (`Err` from `spec_round_batch`) must **not** kill all four jobs:
  detach spec on all slots in the round, clear `rewind`, fall through to the plain tick. Reasons:
  a `spec_rows_cap` / KVarN-straddle `ensure!` (`engine.rs:6526-6532`) or a KVarN pool refusal
  will recur until a re-attach, so keep the round off but the jobs alive. Today the solo path
  marks the single job `done` (`serve.rs:552-559`); that becomes "detach, continue".
* `finish_done` is called after each slot's commit (the current caller does this once, `547`); the
  batched path must call it after **all** slots commit so a `done` slot's detach does not take the
  other three slots' drafter state with it (`1075`, see (a)).

### 1.5 Engine API this needs (contract only; implementation in §3)

```rust
pub const SPEC_SLOTS: usize = 4;
pub struct RoundSlot { pub slot: usize, pub res: usize, pub anchor: u32, pub pos0: usize, pub w: usize }
/// Per slot: one draft CB (cached under key (slot, w)), then ONE verify batch
/// rows = concat over slots of [(res,pos0,anchor),(res,pos0+1+j,draft_j)..], outs = every row,
/// spec=2, cands=true, dev=false (host accept). Returns per-slot (drafts, cands).
pub fn spec_round_batch(&mut self, r: &[RoundSlot]) -> Result<Vec<(Vec<u32>, Vec<Vec<(u32,f32)>>)>>;
pub fn spec_attach_slot(&mut self, res: usize, dlen: usize, w: usize, frow: usize, tag: Option<u64>) -> Result<u8>;
pub fn spec_detach_slot(&mut self, res: usize) -> Result<()>;
pub fn spec_batch(&self) -> usize;               // 1 or 4 (CHERRY_SPEC_B4)
pub fn drafter_state_slot(&self, slot: usize) -> Option<(u64, usize)>;
pub fn spec_after_round_slot(&mut self, res: usize, rows: usize, accepted: usize) -> Result<()>;
```
Internals: `Draft` gets `kv[il]` per slot (or one buffer of `SPEC_SLOTS*2*cap*KV_POS` with a
per-slot base in the frozen push — preferred: zero shader change, only the allocation and the
`kvk(il)`/`kvv(il)` accessors take a slot), `ctl: [Slice; 4]`, `dtick: [Slice; 4]` (4 draft CBs
co-issue in one submission, each with its own BAR tick), `reg/ids` stay shared (sequential CBs).
`Engine.spec: Option<Spec>` becomes `spec: [Option<Spec>; SPEC_SLOTS]` + `spec_any()`; `rewind_armed`
becomes `[bool; 4]`; `dseq/ddlen` become per slot. All call sites: `serve.rs` (435/456/510/1075),
`engine.rs` (`spec_off`, `spec_after_round`, `spec_flush_rewind`, `spec_rows_cap` callers,
`spec_round_begin/end`, `has_draft` users), `main.rs` spec-check (single-slot API kept as
`spec_attach`/`spec_off` wrappers on slot 0 so `src/main.rs:750-935` does not change).

**Phase-3 scope cut (deliberate):** the 4-slot round uses the **host** accept path
(`run_cands_spec`, `engine.rs:6467+`) and leaves the device handoff (`dspark_handoff` H1/H2,
`engine.rs:6226`,`6432`, one `hand` block, one `dids_dev`) solo-only. Rationale: H2 publishes one
`(acc, final)` per batch into one 16-word block and reads one `d.ctl`; making it per-slot is a
second shader/ABI change with no measured value at 32 rows (host readback = 32×32×(4+4) B ≈ 8 KB,
one fence the round already pays). Revisit only if the round's CPU/fence time shows up.

### 1.6 What must NOT change in Phase 3

* `DBLOCK-1 = 7` draft width per slot, the 64-token floor (`serve.rs:511`), the `kv_cap`/seal-tile
  cap, `cands_ok` vetoes (logprobs/grammar/penalties) — all stay per slot, unchanged.
* `adaptive_w_select` (`main.rs`/`serve.rs:957-962`) stays; per-slot `w` may differ, which is why
  the verify batch is ragged (n = Σ(1+w_i), 16..32).
* Round ordering: rows must be grouped by `res` and ascending in `pos` within a run — the existing
  `write_tick`/`plan_batch` contract (`engine.rs:6526-6532` KVarN straddle, `6585` nrun,
  `conv.comp` mode-1/2 run walk).

---

## 2. `engine/src/qsa.rs` + `qsa_*.comp` — 8 → 32 rows, per-run union

### 2.1 Why the `same_seq` gate exists (it is load-bearing, not conservative)

`attn_qsa_u.comp` resolves each union entry once and then dots it against every row whose mask bit
is set, but it reads the KV source through **one** representative row:

* `attn_qsa_u.comp:159` `tail_row(row_seq(p.tick, ra), 0u, g, key)` — `ra` = lowest set mask bit;
* `:102` comment: *"host gate - so ra's RowDesc carries every active row's epoch"* (L-041 tag
  lookup, `row_epoch`);
* `:257` same for V; `qsa_union8.comp:16-20` "bm is a set (all eight rows are OR'd)".

So one entry may only cover rows of one sequence. A single global union over 4 sequences would
read sequence A's tail/pool cells for sequence B's rows. **The fix is per-run union metadata, not a
wider mask.**

Cheapest correct form (recommended): **one union dispatch per run, reusing the existing 8-row
kernel and 8-bit mask unchanged**, plus a per-run `uhead`/`qargs` region. No 32-bit masks, no
entry-format change, no bitmap rework. Per-run row count is ≤ 8 by construction (a slot contributes
at most 1+7 rows), so `qsa_union8`'s `p.nrow in 2..=8` guard (`qsa_union8.comp:28`) and the
`rowmask << 16 | block` packing (`:88`) stay valid.

### 2.2 Buffer changes (`engine/src/qsa.rs`)

New constants (qsa.rs, next to `QSA_TAIL`):

```rust
pub const QSA_ROWS: usize = 32;      // batch rows the sel/score/qi rings cover (4 slots x 8)
pub const QSA_RUNS: usize = 4;       // union regions (one per maximal same-seq run)
pub const QSA_UHEAD_RUN: usize = ...; // = uhead_bytes(cfg.kblk), runtime value
```

| buffer | today | line | after | Δ @kblk=512, ctx 128k |
|---|---|---|---|---|
| `qi` | `8 * QSA_NFULL * 512 * 4` | `qsa.rs:218` | `QSA_ROWS * ...` (`512` floats/row/layer) | +393 KB |
| `score` | `8 * QSA_NFULL * nblk * 4` | `219` | `QSA_ROWS * ...` | **+25.2 MB** (nblk 32768) / +50 MB at 256k ctx |
| `sel` | `8 * QSA_NFULL * kblk * 4` | `223-224` | `QSA_ROWS * ...` | +393 KB |
| `uhead` | `uhead_bytes(kblk)` | `229` | `uhead_bytes(kblk) * QSA_RUNS` | +200 KB |
| `qargs` | `12` | `230` | `12 * QSA_RUNS` | +36 B |
| `req` (cache) | `8 * kblk * 12` | `242-243` | `QSA_ROWS * kblk * 12` | +147 KB |
| `kps`, `kc`, `kt` | per (res, slot) | `212-216` | unchanged (per-run `qsa_k` already appends ≤ 3 blocks/run at ≤ 8 rows) | 0 |

Also update `cache_bytes` (`qsa.rs:282-295`) for `qi/score/sel/uhead/qargs`, and `uhead_bytes`'s doc
(`45-51`) to say "per run". `qc_ctl_bytes` (`118-120`): `wl_cap = min(QSA_ROWS * kblk, sets)`, and
`qsa_cache_enq.comp`'s guard becomes `nrow * nsel <= 32 * kblk`.

Decision to record: move `score` out of the BAR-mapped `warena` into `scratch` (DeviceOnly,
`qsa.rs:210` arena). Nothing reads `score` back; +25 MB of pinned BAR is the wrong place for it.
`sel`/`qi`/`uhead`/`qargs` stay in `warena` (probe tooling reads them, `qsa.rs:220-221`).

Alternative if the +25 MB is unacceptable: keep `score` at 8 rows and pipeline `qsa_score(run) →
qsa_sel(run) → enq(run)` per run. It reuses one 8-row score region (saves 25 MB) but reorders the
layer's dispatch/barrier group (`attn_ep` epoch A holds `qsa_q`, `engine.rs:4380-4395`) and forces
`qi` to 8 rows as well. Higher risk, not the baseline.

### 2.3 Shader edits (complete list)

Row stride `(r * 8 + slot)` → `(r * 32 + slot)` in the `sel` addressing — 5 sites, identical text:

| file:line | change |
|---|---|
| `qsa_sel.comp:66` | `(uint64_t(r) * 32u + p.slot)` |
| `qsa_union.comp:46` | `(uint64_t(r) * 32u + p.slot)` (legacy 4-row path, single run ⇒ no `row0`) |
| `qsa_union8.comp:47` | `(uint64_t(p.row0 + r) * 32u + p.slot)` (+ `row0`, below) |
| `qsa_cache_enq.comp:45` | `(uint64_t(r) * 32u + p.slot)` (kept as one global dispatch over n rows) |
| `attn_qsa.comp:180` | `(uint64_t(r) * 32u + p.slot)` |

Per-run union plumbing:

1. `qsa_union8.comp` — add `uint row0;` after `nrow` in `P` (`:12-13`), push 52 → **56 B**
   (`engine.rs:4731` assert). All reads of `p.sel` use `p.row0 + r`. `p.uhead`/`p.qargs` are
   already host-passed pointers ⇒ the host hands the run's region; no shader indexing change.
2. `attn_qsa_u.comp` — add `row0` to `P` (push 164 → **168 B**, `engine.rs:4739`). Replace every
   row index used for tick/q/part with `p.row0 + r` (`:50-52` nrow/nu caps stay; `:63` q staging;
   `:77`/`:352` entry reads keep `p.uhead` = the run's base; `:159` `row_seq(p.tick, p.row0+ra)`).
   Dispatched **once per run** on the run's `qargs` (`engine.rs:4746`), grid.z = run rows.
3. `attn_qsa.comp:161` — per-row window base: `uint64_t uh = p.uhead + uint64_t(row_r0(p.tick, r)) * QSA_UHEAD_RUN;`
   then `wbase = (p.kstride == 0 && p.uhead != 0) ? GU32(uh).v[1] : 0u`. Stays one global dispatch
   over all n rows (grid `(qwin, 8, n)`), `row_r0` exists in `common.glsl:49`.
4. `attn_qsa_merge.comp:25-26` — same one-line per-row `uh` substitution for `nc = nu_r + wch`.
   Stays one global dispatch `(n, 24)`.
5. `qsa_q.comp` — **no shader change.** The host passes `x + row0*2304*4` and
   `qi + i*(QSA_ROWS*512*4) + row0*512*4`, `ncap = run rows`; the shader's 8 unrolled accumulators
   and `n = min(tick_n, ncap)` then cover exactly the run (`qsa_q.comp:36-100`, `qi` write
   `:91-98` at `row*512+slot`).
6. `qsa_score.comp` — **no shader change.** One global dispatch `(nx, n)`, `r` = absolute row;
   `qi`/`score` bases offset by layer only, rows 0..31 (currently `engine.rs:4655-4665` passes
   `qi = base + i*(8*512*4)`, `sco = base + i*(8*nblk*4)`; both stride constants become
   `QSA_ROWS`).

### 2.4 Engine dispatch changes (`engine/src/engine.rs`)

**Gate (`plan_batch`, `6560-6590`)** — replace the `same_seq` + `(2..=8)` union gate:

```rust
let (mut runs, mut maxrun) = (0u32, 0usize);
{ let mut i = 0; while i < n { let mut j = i+1; while j < n && batch.rows[j].0 == batch.rows[i].0 { j += 1; }
  runs += 1; maxrun = maxrun.max(j - i); i = j; } }
let can_union = qsa_chain && runs >= 1 && runs as usize <= QSA_RUNS && maxrun <= 8
    && qs.cfg.kblk <= 2048
    && qsa_union_cap(qs.cfg.kblk, qs.cfg.qw) * 392 * 4 * 8 * n <= PART_BYTES
    && std::env::var("CHERRY_QSA_UNION").map_or(true, |v| v != "0");
let legacy = n <= 4;                       // unchanged: 4-row kernel for n<=4
let wide = qsa_union8_opt() && maxkeys.0 <= 131072 && qs.nblk <= 65536;
if can_union && (legacy || wide) { qsa_union = true; qsa_union8 = wide; }
```
`debug_assert!(n <= QSA_ROWS || !qsa_chain)` replaces `n <= 8` (`6570`); the req-ring assert
becomes `n * kblk * 12` (`6571-6573`). **n ≤ 8 keeps exactly today's single-run dispatch path**
(gate `if n > 8 { per-run } else { legacy }`) so `spec-check` at W ≤ 7 stays byte-identical.

**Visit gate (`4617-4625`)**: `k.qsa_chain && !pf && k.n <= SPARSE_ROWS` →
`k.qsa_chain && (!pf || k.spec == 2) && k.n <= QSA_ROWS`. Note `k.pf()` is true at n ≥ 16, so
without this the whole QSA chain (score/select/gather) is skipped at n=32 and `attn_pf` reads the
full host frontier over PCIe — the `--ram-kv` regression Part 2 exists to prevent. Same lift at
`4717`: `qunion = k.qsa_union && (!pf || k.spec == 2)` and drop the `n <= 8` debug assert.

**Dispatch loop**: wrap the QSA chain in
```rust
let runner: Vec<(u32 /*row0*/, u32 /*rows*/)> = run_spans(batch);   // same walk as nrun
for (ri, &(row0, rows)) in runner.iter().enumerate() {
    let uh = qs.uhead.addr + ri * QSA_UHEAD_RUN;
    let qa = qs.qargs.addr + ri * 12;
    // qsa_q: p.qi = layer_qi + row0*512*4, p.x = nrm[0] + row0*2304*4, ncap = rows
    // qsa_union8: push .u(rows).u(row0) at the tail (56 B), .p(uh).p(qa)
    // attn_qsa_u: push .u(k.n).u(row0) (168 B), .p(uh), dispatch_indirect(.. .p(qa))
}
// global, once: qsa_score(32 rows), qsa_sel(32 rows), qsa_cache_enq(32 rows),
//               attn_qsa window (qwin,8,n) with uhead = base, attn_qsa_merge (n,24) uhead = base
```
Ordering/barrier constraints keep their current relative positions per layer: `qsa_k` (per-run
already, one WG/run) → `qsa_q`/`qsa_score` → `qsa_sel` → `enq` → **`qsa_union8` per run →
`rec.barrier(g)` once after the last run's union** → `attn_qsa_u` per run → `attn_qsa` window →
`attn_qsa_merge`. The single existing `rec.barrier(g)` (`4733,4735`) still covers all four unions
(UHEAD/INDIRECT_COMMAND_READ); the four `attn_qsa_u` dispatches are independent and can share one
group.

**Boot gates**: `2405-2413` `SPARSE_ROWS` → `QSA_ROWS` in the non-union partial bound;
`2402` "K=… union gather ~4x" log line stays (per-run union does not change per-row gather cost).

**`--ram-kv` invariant to keep explicit:** with per-run union the host pool reads stay bounded by
`nsel` blocks per row; add a boot `ensure!` that `QSA_ROWS * kblk * 12 <= qc.req.bytes` and a
`debug_assert` in `plan_batch` that every run's rows are contiguous (the `write_tick` contract).

### 2.5 Invariants (state them in the LOG entry)

* I1: `sel` row = batch row 0..31; `row0 + r` is the only row index any QSA shader may use for
  tick/q/part/masks.
* I2: a union entry's `rmask` bits index rows `row0..row0+nrow` of one run (one `res`).
* I3: `uhead`/`qargs` regions are indexed by run ordinal, in `write_tick` run order; the host and
  `row_r0()` must agree (one source: `row_nseq`/`row_r0` in the tick).
* I4: n ≤ 8 uses the legacy single-run dispatch (bit-identical); n > 8 requires
  `CHERRY_SPEC_B4=1` or a prefill visit's own QSA arms — i.e. no existing workflow changes bytes.

---

## 3. `engine/src/engine.rs` — allow `spec == 2` at n ≥ 16 (16..32)

### 3.1 What already works at n ≥ 16 with `spec=2`

* MoE prefill route: `prefill` (`5036`) has no spec check; `moe_route`/`gemm_moe` run.
  `grouped` (`5047`) is false at spec=2 ⇒ ungrouped mmv6 path never taken at n≥16 (prefill wins).
* `situ_q8` (down-projection XQ source) is gated `!fuse_q8 && prefill && ...` (`5277`) — **no spec
  check** [V]. So the prefill down path is reachable at spec=2 today.
* `attn_pf` / `attn_tick_chunk` already have a deliberate `spec == 2` branch (`579-585`,
  `4138-4141`): exact row count, n-independent chunk size (`ckf`), per-row `RowDesc` key ranges —
  i.e. **heterogeneous multi-run verify batches are already supported by the attention path**, and
  the merge fold order per row is `nch`-independent (the Wave 9 lever, `4140`).
* Conv rollback history: `conv.comp:139-160` mode 2 walks `row_r0/row_nseq` per run and guards
  `ns <= 8u` with `ns` = **run** rows (`conv.comp:157`), writing `hist[seq][3+j]` at
  `hist + seq*11*totc` — per-sequence, already correct for 4 runs of ≤ 8 rows [V].
  `conv_hist` is `[48][nres][11][CONV_C]` (`dspark.rs:453-454`), per resident slot.
* `conv_rungrid` (mode-1 commit grid, `118`, `134 CONV_RUN_CAP=64`, `conv.comp:135-147`) is
  **not** spec-gated: at n=32/`nrun=4` it engages and is correct by construction (one WG per run,
  history re-primed per run). `conv_kv_fused`'s `only==2` commit keeps `gy = n` rows at 4 runs
  (`engine.rs:5822`) and `commit` fires at `i==0` per run (`conv.comp:168-174`).
* `conv_slide`: gate is `pf && spec != 2 && n >= 64` (`977-978`) ⇒ **moot at n ≤ 32**. Leave
  untouched; document "unreachable for B=4/W=7".
* `attn_pf_f16_eff*` pins verify to arm 1 (`852-857`), and `ARM_ATTN_PF_*` bits are `spec != 2`
  (`5911-5922`) — keep: that staging is the verified-numerics arm; no change.

### 3.2 Guard inventory — lift / keep

| # | guard | site | verdict | why |
|---|---|---|---|---|
| 1 | `gu_fuse_q8_arm`: `k.spec != 2` | `5847` | **LIFT (required)** | Not a perf gate: `gemm_moe` hard-fails on BSOA (`3296` `ensure!(!bsoa, "BSOA gate_up must dispatch gemm_mmq_gu_q8")`). With `CHERRY_GU_BSOA=1` a spec=2 round at n≥16 returns `Err` and kills the round. Lifting also keeps `hp.ff % 32`/`top_k`/`xq` contracts (`5236-5245`) — those are already enforced. |
| 2 | `dn_tk64`: `spec != 2 && arms & ARM_PF_MOE_DOWN_OPT` | `3328-3331` | **LIFT (perf)** | Pure tile choice (TK 64 vs 32, KS=1), no history/state dependency. Lifting requires #7 to set the arm bit, else the dispatch continues on TK=32 (correct, slower). |
| 3 | `pf_arm = k.pf() && k.spec != 2` | `5929` | **LIFT** (single predicate for all Tier-2/Tier-2b arms below) | Without it the arms bits are 0 ⇒ `dense_tk32/rn4/q5k/iq2/iq4nl/regx/moe_down_opt/ctrl*/conv_slide/mix_fused/router_mrow` all off for the verify batch. Correctness unaffected **except** that `ARM_MMQ_IQ2` also gates the IQ2 tile (`1128`, `3312`, `moe_gu_rows`→`moe_route` row tiles must agree with `gemm_moe`'s predicate — they do, both read `k.arms`). |
| 4 | `pf_ctrl = k.pf() && k.spec != 2 && ...` | `5401` | **LIFT (perf)** | Fallback already exists and is exercised by `CHERRY_PF_CTRL_GF_FUSED=0` A/B at prefill. No conv state in the ctrl block (searched `5400-5700`: no `conv*` call) ⇒ **no conv-history coupling** [V]. |
| 5 | `pf_ctrl_io_gate`: `pf && spec != 2 && ...` | `965-967` (`711-713` same for norm) | **LIFT with #4** (+ update unit tests `8901-8963` which currently assert `spec==2 ⇒ false`) | Fused gain/forget/gate (`gemm2_gf_post`) is documented bit-identical to the pair (L-069); no conv, no history. |
| 6 | `pf_ctrl_norm_gate` (`ARM_PF_CTRL_NORM`) | `711-713`, `5940-5941` | **LIFT with #4** | `gemm2` NORM_PROLOGUE only changes the ctrl_down staging; same shape/tile, same destination. |
| 7 | `K::regx_on`: `self.spec != 2` | `2578-2581` | **LIFT iff #3 lifts and `dense_q8_regx()` is on** | Must move together with `pf_arm`, or the arm bit (24) is set while `gemm_inner` takes the non-REGX path — replay identity mismatch, not a wrong answer. Boring fix: one helper `fn spec_prefill(&self) -> bool { self.spec != 2 || (self.spec == 2 && crate::engine::spec_b4()) }` used by all sites. |
| 8 | `ARM_PF_NO_KVQ` / `src32`: `pf_visit && spec != 2` | `4351`, `5905-5907` | **KEEP** | Correctness: verify rows must carry the same f16 tail-ring bits as plain decode (comment at `1516-1518`: "in-flight rows (spec=2) sit in bkv and must carry the SAME bits as the f16 tail ring cells … 0.00e0 spec=2 drift"). |
| 9 | `qkvr_rows`/`qkvr_trim_arm`: `spec != 2` | `3935`, `3943` | **KEEP** (out of scope) | 4-row qkvr + grid.y=48 trim are decode/prefill perf arms; leaving them off keeps the verify's qkvr path identical to the current spec=2 geometry. Nothing blocks; revisit after #1/#3 land. |
| 10 | `attn_pf_f16_eff*` arm 1 pin + `ARM_ATTN_PF_PV16/I8QK/PKFMA` | `852-857`, `5911-5922` | **KEEP** | Deliberate numerics pin, not a gate to widen. |
| 11 | `conv_slide` gate `n >= 64` | `977-978` | **KEEP** | Unreachable at n ≤ 32. |
| 12 | `ks8` (`!k.pf()`) | `5386-5394` | no change | Already off at n ≥ 16; the prefill arms (#4-#6) take over. |
| 13 | `grouped` (`!prefill && n>=2 && spec != 2`) | `5047` | no change | Unreachable at n≥16 (prefill route); still needed for the solo 8-row verify. |
| 14 | `dedup` (2..=8 rows, `spec != 2` via `!grouped`) | `5056` | no change | Off at n=32; `mmv6` ungrouped is not used on the prefill route. |
| 15 | KVarN straddle `ensure!` (`6526-6532`) + `spec_rows_cap` | `7700-7736` | **KEEP** | Still the per-run correctness gate for KVarN pools; a 4-run batch must satisfy it per run (it does: compare only adjacent same-`res` rows). |

Implementation: one predicate, no scattered edits —

```rust
/// Phase 3: verify batches at n >= 16 run the prefill kernel family. Opt-in; see spec §3.3.
pub(crate) fn spec_b4() -> bool { static V: LazyLock<bool> = LazyLock::new(|| cfg01_default("CHERRY_SPEC_B4", false)); *V }
fn spec_prefill(spec: u8) -> bool { spec != 2 || spec_b4() }
```
then `pf_arm = k.pf() && spec_prefill(k.spec)`, `gu_fuse_q8_arm`/`dn_tk64`/`pf_ctrl`/`pf_ctrl_*_gate(spec,…)`
use it, `K::regx_on` uses it. `spec_batch() = if spec_b4() { 4 } else { 1 }` for serve (§1.5).

### 3.3 Numerics contract (the part that needs the owner's explicit acceptance)

**Proof that bit-identity is impossible at n ≥ 16 [V]:** solo decode (n=1) runs `mmv6`/`mmv_moe`/
`attn3` (per-row dot products, `engine.rs:2552-2554` with `n < gemm_min()`); a 32-row batch runs
`gemm_mmq`/`gemm_moe`/`attn_pf` (tile-based K reduction). Different accumulation orders, therefore
different last bits, therefore different argmax near ties — exactly the failure mode L-012 documents
for grouped-vs-per-row MoE (`5042-5050`: "2/64 positions" flipped). `main.rs:931` decides
`spec-check` on **stream equality**, so it will fail by construction.

Consequences and required artefacts:

1. **Opt-in gate** `CHERRY_SPEC_B4=0` default (§3.2). No bundle regenerates onto it by accident.
2. **New oracle mode** `spec-check --batch4 W` (in `src/main.rs`, next to `Cmd::SpecCheck` at
   `750`): 4 independent sequences prefilled side by side, and
   (a) *machinery gate*: one W=7 batched round (n=32) must produce **per-row bit-identical cands**
       to 4 separate n=8 verify passes of the same rows with the prefill family forced
       (`AUX_GEMM_MIN=2`, `AUX_PF_FAM=attn,dense,moe`). This isolates batching bugs from the
       kernel-family change and is the gate Parts 1+2 must pass;
   (b) *end-to-end measure*: 4-slot speculative stream vs 4-slot plain stream (both at n=4 decode),
       report per-slot token-agreement % and the max per-row `dlogit` vs solo decode. **Do not
       gate "=="; report the numbers and let the owner set the band** (the repo already accepts a
       band for chunk-size changes, L-022 "acceptance band, not bit-equality").
3. **Demotion path** documented in the LOG: `CHERRY_SPEC_B4=0` returns to the current bit-lossless
   8-row rounds with zero code churn (the per-run QSA path then only runs on prefill visits, which
   is the `qsa_chain && !pf` branch as today).

[I] If the owner rejects (2b) at any band, Phase 3 is still shippable as *batched draft + solo
verify*: the 4 draft passes and the per-slot QSA/inject plumbing are independent of the combined
verify batch. Say so in the plan before implementing, not after.

### 3.4 Per-run side effects inside one verify CB (required for correctness, not optional)

`inject` runs on `spec != 0` (`engine.rs:6425-6435`) — i.e. on the verify pass. One inject over 32
rows of 4 sequences writes 4 sequences' rows into one drafter KV ring at ring index `pos %
ring_cells` (`dspark_nrq.comp:26-28`) ⇒ silent cross-sequence contamination. With per-slot drafter
state (§1.5) the fix is structural: **one inject dispatch group per run**, each with its own
`ctl` (anchor/pos0/frow/keep/rewind/slot) and its run's ring base, and absolute row indexing:

* `dspark_mix.comp` mode 2: grid.x = run rows; `taps` base host-offset by `row0*D*4` (planar
  stride `p.taprows` unchanged, `dspark_mix.comp:28`), output row = run row (own scratch) or
  `+row0` if `xn_ctx` is shared across runs — use `xn_ctx[row0+r]` (already `NMAX*D`,
  `dspark.rs:469`), so add `row0` to the push.
* `dspark_nrq.comp`: add `row0`; `pos = row_pos(tick, row0+r)`, `x`/`kv` row from `r`.
* `dspark_chain`/`dspark_handoff`: unchanged (H1/H2 stay solo-only, §1.5).
* `conv_rewind` (`conv_rewind.comp:17-35`) already takes `slot` from `gl_WorkGroupID.y` and
  `keep`/guard from `GU32(spec)[3..4]` ⇒ with 4 `ctl` blocks, issue **4 rewinds** (or one per
  attached slot with its own push). Today one call (`engine.rs:7553`, `dspark.rs:600-606`).

Tap capture (`tap_cap`, `engine.rs:6194`) is per-row and NMAX-sized (`dspark.rs:451`,
`taps[4][NMAX][D]`) ⇒ works for 32 rows unchanged; the draft pass reads its run's tap rows via
`frow`/row base.

---

## 4. Verification plan (ordered; each gate is pass/fail, no "looks fine")

| # | gate | how | pass criterion |
|---|---|---|---|
| V0 | build + unit | `cargo test -p bespoke-cherry-inkling2` (qsa sizing tests `qsa.rs:394-399`, `pf_ctrl_*_gate` tests `8901-8963`) | compiles, updated assertions |
| V1 | QSA sel/ring self-test | existing `qsa-cache` CPU unit tests + a new one asserting `sel` stride 32 at n=32/4 runs (`qc_hash`/`qc_tag_lo` unchanged) | unit pass |
| V2 | **n≤8 byte-identity** | `spec-check --widths 0,1,3,7` on `deep.tokens` (unchanged CLI) | 0 mismatching positions (today's pass line) |
| V3 | batched machinery | spec-check `--batch4` (a): 32-row round vs 4×8-row rounds, prefill family forced on both | per-row cands bit-identical |
| V4 | QSA at n=32 | `--qsa --ram-kv` serve with 4 concurrent jobs, `CHERRY_SPEC_B4=1`; assert dispatch counters: `qsa_union8` ×4/layer, `attn_qsa_u` ×4, `enq` worklist `≤32*kblk`; read `KCACHE_STATS` hit rate | no `ensure!` errors, hit rate ≥ solo, no dense-refusal (pool is host-resident) |
| V5 | end-to-end agreement | spec-check `--batch4` (b): token agreement per slot + dlogit table | numbers reported to the owner (not auto-pass) |
| V6 | perf | paired ABBA: 4 slots, W=7 vs W=0, interleaved, medians; report fwd ms/round, tokens/s, and the roofline delta of the verify pass | report only |

Do **not** run V3/V4 before V1/V2 (V2 must stay green at every step; it is the regression net for
"the legacy path did not move").

---

## 5. Risks, rollback, open questions

* R1 **Numerics** (§3.3) — accepted tradeoff, gated by `CHERRY_SPEC_B4`, measured not assumed.
  Rollback = flag off; no code revert needed.
* R2 **QSA per-run union bloat**: with 4 runs the visit issues 4 union + 4 attn_qsa_u indirect
  dispatches per full layer (+~72 dispatches/verify pass [I]). Measure with `AUX_PROF=1`; if the
  CPU record cost dominates, the fallback is one 64-bit entry `{res, block, mask32}` (single
  dispatch) — explicitly rejected here for LDS/register cost and the bitmap-per-res problem
  (`qsa_union8.comp:21` `bm[8][1024]` ORs across rows).
* R3 **VRAM**: +26 MB at 128k ctx (dominated by `score` ×4 rows). Mitigations: move `score` to
  `scratch`, or the 8-row pipelined alternative (§2.2). Pool-fit arithmetic
  (`qsa::cache_bytes`, `engine.rs:2390+`) must be updated in the same commit or the bundle's
  page count changes silently.
* R4 **BSOA**: if the shipped bundle uses `CHERRY_GU_BSOA=1`, item 1 of §3.2 is a hard prerequisite
  (runtime `ensure!`), not a perf nicety. Confirm the deploy env before scheduling.
* R5 **Missed per-slot state**: `rewind_armed`, `dseq/ddlen`, `handoff_active`, `pending_seal`,
  `dsnap_*` are all single-slot today (`engine.rs:1932-1980`). Each must become per slot or be
  asserted single-slot for the batched path; the seal path (`spec_after_round`, `7700-7730`)
  appends one CB to `pending_seal` — with 4 slots committing in sequence that is still one CB per
  slot (fine), but the `handoff_active` gate must not let slot A's seal be prepended to slot B's
  round.

Open questions for the owner:
1. Accept §3.3(2b) any-agreement-band, or land "batched draft + solo verify" first?
2. Is `CHERRY_GU_BSOA=1` in the deployed bundle (decides whether #1 is a blocker or a perf item)?
3. `score` in BAR-mapped `warena` vs `scratch` — approve moving it (needed for the +25 MB figure)?
