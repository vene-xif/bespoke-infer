# DFly2-KV B1/B4/B5/B6 — patch-ready design (red-team pass)

Repo root for paths below: `bespoke-infer/cores/cherry-inkling2-vulkan/`.
Read-only design; no repo files were modified.

## 0. Verdict table

| Bug | Root cause (confirmed) | Fix | Behaviour delta |
|---|---|---|---|
| **B1** | `dfly2kv_attn` indexes `sel[frow]` with the *tap* row `frow`; after a prefill `frow = last_rows-1` (up to 2047) but `sel` has only `QSA_ROWS = 32` rows. A normal multi-row prefill chunk has `multi=true` (hence `pf=true`) and never runs the QSA score/select chain, so even a last chunk with `frow < 32` is stale/unwritten. | New per-resident `sel_row` (or `u32::MAX`) in `Card`, written by the same pass that decides whether the QSA chain ran; carried to the shader in **ctl word 8**; `dfly2kv_attn` uses it instead of `frow` and forces `nsel = 0` (window-only, exact recent QW) when invalid. Keep `frow` only for the tap ring. | Long-prefill round 0: OOB read/crash → safe window-only draft for one round. Every valid pass keeps byte-identical selection. No new GPU work, no extra submissions, no perf cost. |
| **B4** | `dfly2kv_corr.comp` never applies the target L22 ring's qkvr `rot_mask`. Stage B does (K: `ROT&1`, V: `ROT&4`); Stage C does not. Low-bit SWA rings (`swa=q5_0/q6_0/...`) store `H*K`, `H*V`. | Add spec constant `ROT` (id 8) to Stage C; build `H*Q` in LDS for context K dots; inverse-FWHT the context V sum in place. Host passes `rot_swa`; forces `DSPLIT = 1` when `rot_swa & 4` (the inverse transform is cross-dim). | `ROT == 0` recipes: identical SPIR-V path (dead branches), +512 B static LDS only. Rotated recipes: correctness fix. |
| **B5** | Python oracle uses an inclusive 1024-key local window (`p0+s-WIN`); GPU uses `max(0, p0-(WIN-1))` + `dist >= WIN → -1e30` (Stage B) and `p0+slot-(WIN-1)`, `nc = p0-cstart` (Stage C). | `WIN` → `WIN-1` at `dfly2kv_ref.py:324,358`. Line 416 is already correct and is the precedent. | Oracle now includes exactly distances `1..WIN-1`, matching the kernels. |
| **B6** | `dfly2kv.glsl::df_wget/df_dot` are unreferenced and mix two weight layouts (F32 `[in,out]`, quantized output-row) in one signature — a transpose landmine. Stale comment: `engine.rs:8120` says `LAYER_IDX 37/39/7`; the constants are `17 / 3 / 19`. | Delete `df_wget` + `df_dot` (and the header claim); fix the stale comment. Three more helpers (`df_rms`, `df_silu`, `df_clip_factor`) are also unreferenced (grep-verified). | No functional change; removes a class of silent transpose bug. |

---

## 1. B1 — `sel[frow]` OOB / stale after prefill

### 1.1 Confirmed mechanics (what actually happens)

`sel` layout: `[QSA_ROWS=32][QSA_NFULL=8][cfg.kblk]` i32
(`engine/src/qsa.rs:37`, allocation `qsa.rs:242`, stride `qsa.rs:59-68`).

`dfly2kv_attn.comp`:
```glsl
135:    uint frow = GU32(p.ctl).v[DF_CTL_FROW];
139:    uint64_t selb = p.sel + (uint64_t(frow) * 8u + LAYER_IDX) * uint64_t(KBLK) * 4ul;
```
`frow` has **two unrelated meanings**:
* tap row for `dfly2kv_mtp.comp:25-26` → `taps[3*DF_NMAX + frow]`, capacity `NMAX=2048`;
* sel row for Stage B → capacity **32**.

`engine.rs:7763-7769` (`spec_note_pass_batch`) sets `sp.frow = last_rows - 1` after every
committed pass, including a 512/2048-row prefill chunk (`src/main.rs:830`,
`src/serve.rs:1021`). Therefore after a long prefill `frow` is 511..2047 → `selb` points far
past the 32-row allocation: **OOB read**, and the bytes are interpreted as block ids.

The second half of the bug is the important one:

* `engine.rs:4671-4672` runs the score/select chain only when
  `k.qsa_chain && (!pf || k.spec == 2) && k.n <= QSA_ROWS`.
* `K::pf()` (`engine.rs:2565-2567`) is `n >= gemm_min() (16) || multi`; `pf_visit`
  (`engine.rs:3941-3943`) ors in `n >= 2 && AUX_PF_FAM` (default unset). A prefill chunk of one
  sequence has `multi == true` (`engine.rs:6604`), so every chunk of 2+ rows is `pf == true`
  with `spec == 0/1`: the chain is skipped. (A 1-row final chunk is the decode shape:
  `pf == false`, and it *does* write `sel[0]`; the new state preserves that.)
* `qsa_q` / `qsa_score` / `qsa_sel` write `qi[]`, `score[]`, `sel[]` only inside that same gate
  (`engine.rs:4514`, `4671-4705`). `qsa_k` (block keys) still runs, but no selection is written.

Conclusion: **a multi-row prefill chunk writes no `sel` row at all**, not even for a final
chunk with `last_rows-1 ≤ 31`. Any such `frow < 32` after prefill is in-bounds but stale
(boot-garbage or a previous sequence's row); `frow > 31` is the OOB read. Only the degenerate
1-row chunk (and a 1-row decode tick) writes row 0, and the new state keeps that valid.
A single row's worth of sel cannot be retro-indexed because `qsa_score.comp:58,65` takes the
position from the **tick row index** (`row_pos(p.tick, r)`), not from an absolute row offset;
writing "the last prefill row" would require a synthetic one-row tick plus a new dispatch path
(adds prefill work and a replay-key surface).

### 1.2 Fix: separate, explicit selection-row validity

Do **not** clamp `frow` in the shader (that keeps stale ids) and do **not** change `Spec::frow`
(taps would break). Add a per-resident `sel_row` state that is *only* set by a pass that actually
wrote `sel`, and make the shader fall back to window-only when it is invalid.

#### 1.2.1 Rust state and accessors (`engine/src/engine.rs`)

`Card` fields, after `qsa_disarmed` (`~1887`):
```rust
/// Per resident slot: the sel[] row of the last committed target row, or u32::MAX when that
/// pass did not run the QSA score/select chain (prefill, short-dense, disarmed). dfly2kv_attn
/// reads this through ctl[8]; it must never use Spec::frow (tap row, up to NMAX-1 after a
/// long prefill - B1).
pub sel_row: Vec<std::cell::Cell<u32>>,
/// Whether the most recent committed pass wrote sel rows 0..n-1 (consumed by the round settle).
pub last_sel: std::cell::Cell<bool>,
```
Card literal (`~2496`, next to `qsa_frontier`):
```rust
sel_row: (0..nres).map(|_| std::cell::Cell::new(u32::MAX)).collect(),
last_sel: std::cell::Cell::new(false),
```

`RoundPlan` (`engine.rs:1905-1917`) gains one field:
```rust
/// The pass ran qsa_score/qsa_sel and therefore wrote sel rows 0..n-1.
sel: bool,
```

`plan_batch` (`engine.rs:6594-6675`), immediately before `Ok(RoundPlan { .. })`:
```rust
// Same predicate segment_cb uses for `pf` (engine.rs:6059) and the QSA chain (4671-4672):
// K::pf = n >= gemm_min() || multi; pf_visit adds n >= 2 && PF_FAM=attn, minus emu/off.
let pf_pass = (n >= gemm_min() || multi || (n >= 2 && pf_fam("attn")))
    && !self.emu && !attn_pf_off();
let sel = qsa_chain && (!pf_pass || spec == 2) && n <= QSA_ROWS;
```
and include `sel` in the returned `RoundPlan`.

New helper next to `qsa_advance` (`~6748`):
```rust
fn note_sel_rows(&self, batch: &Batch, spec: u8, wrote: bool) {
    self.card.last_sel.set(wrote);
    let n = batch.rows.len();
    let mut i = 0;
    // Per-resident valid row: plain passes commit their last row; a verify pass (spec 2) is
    // settled later with the ACCEPTED row, so provisionally invalidate and let the round
    // driver call set_sel_row(res, row0+accepted).
    while i < n {
        let res = batch.rows[i].0;
        let mut j = i + 1;
        while j < n && batch.rows[j].0 == res { j += 1; }
        if res < self.card.nres {
            let row = if wrote && spec != 2 { (j - 1) as u32 } else { u32::MAX };
            self.card.sel_row[res].set(row);
        }
        i = j;
    }
    if wrote {
        // Rows [0, n) of sel were overwritten regardless of sequence: a resident whose stored
        // row lies in that window and is not part of this pass is stale.
        for r in 0..self.card.nres {
            let in_batch = batch.rows.iter().any(|x| x.0 == r);
            if !in_batch && self.card.sel_row[r].get() < n as u32 {
                self.card.sel_row[r].set(u32::MAX);
            }
        }
    }
}

pub fn set_sel_row(&self, res: usize, row: Option<u32>) {
    if res < self.card.nres {
        self.card.sel_row[res].set(row.unwrap_or(u32::MAX));
    }
}
pub fn last_sel_wrote(&self) -> bool { self.card.last_sel.get() }
```

Call sites:
* `run_cb` (`engine.rs:6678-6741`): destructure `sel` from `pl`; after the successful
  `gpu::wait` (after `~6686`) call `self.note_sel_rows(batch, spec, sel);`.
* `spec_round_begin` (`engine.rs:7925-7994`): the verify pass is recorded directly, not through
  `run_cb`. It already has `pl` (`~7942`). After `wr?` (`~7981`) call
  `self.note_sel_rows(&batch, 2, pl.sel);`.
* `spec_after_round` (`engine.rs:7784-7798`): after `sp.frow = accepted`, set
  `self.set_sel_row(res, self.last_sel_wrote().then_some(accepted as u32));`
  (solo and handoff path; `accepted` is the same value that becomes `frow`, including the
  early-stop `k < accepted` case).
* `spec_note_pass_batch` (`engine.rs:7763-7769`): after `sp.frow = last_rows - 1`, set
  `self.set_sel_row(sp.res, self.last_sel_wrote().then_some((last_rows - 1) as u32));`
  (plain solo tick; `run_cb` already set it, this pins the `last_rows` semantic).
* `write_draft_ctl` (`engine.rs:8116`): compute **before** `let res = res as u32;`
  ```rust
  let srow = self.card.sel_row.get(res).map_or(u32::MAX, |c| c.get());
  ```
  and write it at index 8:
  ```rust
  d.ctl.write(0, &[anchor, frow as u32, pos0 as u32, rewind as u32, keep as u32,
                   nch5 as u32, nch6 as u32, res, srow, 0, 0, 0, 0, 0, 0, 0]);
  ```
  (`SPEC_WORDS = 16`, words 8..15 are free; verified no other writer touches word 8.)

Invalidate on state replacement (all `&self`-compatible):
* `reset_res` (`engine.rs:4038-4047`): `self.set_sel_row(res, None)` beside the frontier reset.
* `qsa_restore` (`engine.rs:6908-6912`): invalidate after re-arm.
* `qsa_disarm` (`engine.rs:6977-6983`): invalidate.
* `spec_attach` (`engine.rs:7733-7753`): invalidate `res` (conservative one-round window-only
  after a detach/re-attach; correctness unaffected).
* `Kv::truncate` (`engine/src/kv.rs:655-660`): add `e.set_sel_row(r, None);` beside
  `qsa_advance`.
Do **not** invalidate in `qsa_advance` (the settle path calls it for valid rows) or `spec_off`.

Batched commit (`src/serve.rs:1262-1281`, `spec_round_commit`): every slot must get its own
absolute verify row (the combined verify wrote rows `0..n-1`; Stage B must read the *accepted*
row, not the ghost tail):
```rust
let srow = e.last_sel_wrote().then_some((row0 + accepted) as u32);
e.set_sel_row(res, srow);
```
Add this next to the `sp.frow = st.frow` block. `BRd` snapshots `Spec` before the round; no
new per-slot field is needed because `write_draft_ctl` reads the engine map by `res`.

#### 1.2.2 Shader (`engine/shaders/dfly2kv.glsl`, `dfly2kv_attn.comp`)

`dfly2kv.glsl:27-35`:
```glsl
#define DF_CTL_FROW   1u   // tap row only (dfly2kv_mtp); NOT the sel row
#define DF_CTL_SELROW 8u   // sel[] row of the last committed target row, or 0xFFFFFFFF
const uint DF_QSA_ROWS = 32u; // == engine/src/qsa.rs QSA_ROWS (B1; keep the Rust const in sync)
```

`dfly2kv_attn.comp` replace lines 135/139 (delete the `frow` read; it is unused afterwards):
```glsl
uint srow = GU32(p.ctl).v[DF_CTL_SELROW];
bool ssel = srow < DF_QSA_ROWS;
// sel is [DF_QSA_ROWS][8][KBLK]; point at row 0 when invalid so the address is in-bounds even
// though no lane may read it (nsel is forced to 0 below).
uint64_t selb = p.sel + (uint64_t(ssel ? srow : 0u) * 8u + LAYER_IDX)
                * uint64_t(KBLK) * 4ul;
```
`t == 0` walk (`attn.comp:181-196`):
```glsl
if (kme != 0u && ssel) {
    for (uint i = 0u; i < KBLK; ++i) { ... }
}
NSEL = min(n, KBLK);   // n stays 0 when the guard above is false
```
Phases 1/3 need no further change: both are gated by `gs < 4u * nsel`, and `nsel == 0` means
no `selb` dereference. Update the file header line 8 (`row-0 sel[]` → `last committed row's
sel[]`) and the comment at 137-139.

#### 1.2.3 Invariants this establishes

1. `selb` is always inside `[0, 32*8*kblk)` — independent of prompt length, W, and batch shape.
2. `srow != MAX` ⇒ the row was written by the **last committed target pass**, for the exact
   position `pos0-1` that the next draft mirrors:
   * plain pass: last row of the pass (position `pos0-1`);
   * verify: accepted row (`pos0-1` after commit);
   * batched: `row0 + accepted` of that slot's run.
3. Any pass that rewrites `sel[0..n)` invalidates every other resident whose saved row falls in
   that window (B4 microbatch overwrite hazard, already handled for taps by
   `b4_plain_frow`, now also for sel).
4. `frow` keeps its tap meaning (`0..NMAX-1`); no tap consumer changes.

#### 1.2.4 Edge cases checklist

| Case | `sel_row` | Stage B result |
|---|---|---|
| prefill 512 / 2048 rows, solo | MAX | `nsel=0`, window `[kme,p0)`; no OOB |
| multi-row prefill chunk 2..15 rows (no crash before, but stale) | MAX | window-only instead of boot garbage |
| 1-row final prefill chunk / 1-row decode tick | row 0 | valid, unchanged |
| first decode tick after prefill, `pos0 <= QW` (`kme=0`) | MAX | `nsel=0` (same as today's `kme==0` guard) |
| verify, all drafts rejected (`accepted=0`) | row 0 (anchor pos0) | valid row, written by the verify |
| verify, partial/full accept | row `accepted` | byte-identical to today |
| `CHERRY_SPEC_B4=1`, 2–4 runs | `row0+accepted` per slot (rows disjoint, ≤31) | valid |
| plain batched tick, slot last row in an earlier microbatch | MAX (invalidated by the final mb) | window-only; `slot_frow` already suppresses the round |
| `qsa_chain == false` (short-dense / < 4*kblk keys) | MAX (plan `sel=false`) | window-only; previously stale |
| `QSA` disarmed / no `--qsa` | MAX | DFly2-KV already refuses without QSA |
| rollback / truncate / checkpoint re-arm | MAX | window-only until the next committed pass |

Host grid bound: `dfly2kv_nch_qsa` (`dspark.rs:63-67`) is an **upper** bound built from
`4*ncand + (p0-kme)`; `nsel=0` only removes keys, never adds, so the dispatch still covers
every key. No host count change needed. Update its doc comment (`dspark.rs:57-62`) to name the
explicit sentinel instead of "a shallow target pass never rewrites sel[]".

#### 1.2.5 Verification

* Unit (pure, no GPU):
  * `plan_batch` truth table: `(n=512, spec=1, same seq → multi/pf) → sel=false`;
    `(n=8, spec=2) → sel=true`; `(n=32, spec=2, n>=gemm_min so pf) → sel=true` (the
    `|| spec == 2` arm); `(n=1, spec=1) → sel=true`; `(n=2, spec=1, distinct res,
    pf=false) → sel=true`; `(n=2, spec=1, same seq → multi) → sel=false`.
  * `note_sel_rows`: per-run last row; spec-2 → MAX; wrote=false leaves other residents
    untouched; wrote=true invalidates another resident with `sel_row < n`.
  * compile-time: `const _: () = assert!(crate::qsa::QSA_ROWS == 32);` (or a `#[test]`) so the
    GLSL `DF_QSA_ROWS` cannot drift.
* GPU smoke (implementer): prompt 512 and 2048, `CHERRY_SPEC_B4=0` and `=1`; round 0 must not
  fault and the greedy stream must equal W=0 (existing `main.rs` spec-check).
* Debug aid (optional, env-gated): print `(res, frow, sel_row)` in `write_draft_ctl` under
  `CHERRY_DFLY2KV_DEBUG`; round 0 after prefill must show `sel_row = 0xffffffff`.

### 1.3 Rejected alternatives (red-team)

* **Clamp `min(frow, 31)` in the shader**: removes OOB but silently attends another
  position's selection. Rejected: stale semantics, and it hides the host bug.
* **Run the score/select chain for the last 32 prefill rows**: `qsa_score/qsa_sel` derive the
  position from the tick row index (`row_pos(tick, r)`); a tail slice needs a synthetic tick
  and a separate dispatch path, adds prefill work on every chunk, and adds replay-key surface.
  Correct but not "minimal/zero-cost".
* **One plain decode tick after prefill to prime `sel`**: restores full draft quality at the
  cost of one non-speculative step per turn. Deferred quality option, not a bug fix.
* **Write prefill sel into `sel[frow & 31]`**: implicit collision with other rows/slots; any
  reviewer should reject.
* **Change `Spec::frow` to <32**: breaks `dfly2kv_mtp`'s tap lookup.

---

## 2. B4 — Stage C missing FWHT `ROT`

### 2.1 Confirmed mechanics

Stage B (`dfly2kv_attn.comp`):
* `ROT` is spec constant 18 (`:21`), host-computed as `rot_full`/`rot_swa`
  (`dspark.rs:1412-1420`).
* K side: if `ROT & 1`, transform the staged Q (`:149-171`) because the stored context K is
  `H*K` and `H` is symmetric orthonormal (`q·K == (Hq)·(HK)`). Intra-block K is the draft's own
  unrotated KV, hence the `!intra` guard.
* V side: if `ROT & 4`, the weighted context sum is in the `H*V` basis; stage and apply the
  inverse FWHT after the key loop (`:364-398`). Block/intra V is unrotated.

Stage C (`dfly2kv_corr.comp`):
* Reads the target L22 SWA ring with `LAYER_IDX 19` (`:17,189-192`).
* `cspec` (`dspark.rs:1503-1516`) fills ids 0..7, 9, 10 — **id 8 (`ROT`) stays 0**.
* Context K dot at `corr.comp:194-226` uses the clipped Q (`QS`) directly.
* Context V sum at `:242-281` is written straight to `A_CTX`; then the unrotated block read is
  added (`:297-305`) and `attn_o` consumes it.
So for any recipe where `rot_swa != 0` (e.g. `CHERRY_KV="...;swa=q6_0:q6_0"`, `rot_mask`
`engine.rs:1541-1553` sets bit0+bit1 for K, bit2 for V), Stage C computes scores against
`H*K` with unrotated Q and leaves `A_CTX` in the `H*V` basis → wrong draft context.

### 2.2 Fix

#### 2.2.1 Host (`engine/src/dspark.rs`)

After `let rot_swa = ...` (`:1413`):
```rust
// The inverse V FWHT spans all 128 dims; DSPLIT partitions dims across WGs, so a rotated V
// ring must use the single-WG geometry. K-side rotation is per-WG and works at any DSPLIT.
let dspl = if rot_swa & 4u32 != 0 { 1 } else { DFLY2KV_CORR_DSPLIT };
debug_assert!(rot_swa & 4 == 0 || dspl == 1);
```
`cspec` (`:1503-1516`):
```rust
s[7] = dspl as u32;
s[8] = rot_swa;          // was left 0: Stage C K/V rotation (B4)
```
`corr_grid` (`:1519-1523`): use `dspl != 1` / `dspl` instead of `DFLY2KV_CORR_DSPLIT`.
Update the `rot_swa` comment (`:1413`): "SWA rings are f16 in the shipped recipe; a low-bit
recipe (`swa=q5_0:q6_0`, ...) rotates them and Stage C must apply the same mask".

#### 2.2.2 Shader (`engine/shaders/dfly2kv_corr.comp`)

Constants:
```glsl
layout(constant_id = 8) const uint ROT = 0u; // target L22 ring qkvr mask (bit0 K, bit2 V)
shared float QH[DF_DH];  // H*QS for rotated context K; never read when (ROT & 1) == 0
```

After the QS clip barrier (`:167`), before the rel projection / context loop:
```glsl
if ((ROT & 1u) != 0u) {
    // Same normalized FWHT as dfly2kv_attn.comp:149-171 / qkvr::fwht: 64 lanes own (d, d+64).
    if (t < 64u) {
        float x0 = QS[t], x1 = QS[64u + t];
        float s0 = x0 + x1, s1 = x0 - x1;
        x0 = s0; x1 = s1;
        [[unroll]] for (uint st = 32u; st > 0u; st >>= 1u) {
            float o0 = subgroupShuffleXor(x0, st), o1 = subgroupShuffleXor(x1, st);
            bool hi = (t & st) != 0u;
            x0 = hi ? o0 - x0 : x0 + o0;
            x1 = hi ? o1 - x1 : x1 + o1;
        }
        const float nrm = 0.08838834764831845; // 1/sqrt(128), same constant as Stage B
        QH[t] = x0 * nrm;
        QH[64u + t] = x1 * nrm;
    }
    barrier();
}
```
Context K dot (`:194-226`): inside the unrolled `l` loop, select the rotated Q:
```glsl
if ((ROT & 1u) != 0u) {
    d0 += dot(a, vec4(QH[8u*l], QH[8u*l+1u], QH[8u*l+2u], QH[8u*l+3u]));
    d0 += dot(b, vec4(QH[8u*l+4u], QH[8u*l+5u], QH[8u*l+6u], QH[8u*l+7u]));
} else {
    d0 += dot(a, vec4(QS[8u*l], ...));
    d0 += dot(b, vec4(QS[8u*l+4u], ...));
}
```
(Keep the `VVB == 7` and generic arms otherwise byte-identical; the Q indices are the only
change.)

After the context V accumulation loop (`:242-281`) and before the gated block read (`:283`):
```glsl
if ((ROT & 4u) != 0u) {
    // DSPLIT == 1 is enforced by the host: H spans all 128 dims of d.ctx[h]. H*(sum w H*V)
    // = sum w V because H is orthonormal; the block read below is unrotated and must stay so.
    barrier();
    if (t < 64u) {
        float x0 = ldf(ad(A_CTX), uint64_t(h) * DF_DH + t);
        float x1 = ldf(ad(A_CTX), uint64_t(h) * DF_DH + 64u + t);
        float s0 = x0 + x1, s1 = x0 - x1;
        x0 = s0; x1 = s1;
        [[unroll]] for (uint st = 32u; st > 0u; st >>= 1u) {
            float o0 = subgroupShuffleXor(x0, st), o1 = subgroupShuffleXor(x1, st);
            bool hi = (t & st) != 0u;
            x0 = hi ? o0 - x0 : x0 + o0;
            x1 = hi ? o1 - x1 : x1 + o1;
        }
        const float nrm = 0.08838834764831845;
        stf(ad(A_CTX), uint64_t(h) * DF_DH + t, x0 * nrm);
        stf(ad(A_CTX), uint64_t(h) * DF_DH + 64u + t, x1 * nrm);
    }
    barrier();
}
```
Do **not** touch `A_BLK_K/A_BLK_V` or the block-read QS dot: those rows come from the draft's
own `corr.attn_k_blk/v_blk` projections and are unrotated.

### 2.3 Invariants / edge cases

1. `ROT == 0`: both new branches are specialization-dead; no ALU, no barriers, no changed
   float association. Static cost: `QH` = 512 B LDS (unused). Existing `QS/PR/RR` ~4.7 KiB,
   so occupancy is unchanged.
2. Bit-exactness when `ROT&1`: `QH` uses the **same** butterfly order, `subgroupShuffleXor`
   tree and `1/sqrt(128)` constant as Stage B; do not reorder.
3. `ROT&4` requires `DSPLIT == 1`; the host forces it. A `DSPLIT=4` build with a rotated V
   would be wrong because the FWHT crosses WG boundaries (this is the trap in the obvious
   "apply FWHT where `acc` is written" patch).
4. mask bits: bit0 = stored K rotated → rotate Q for **context** dots; bit2 = stored V rotated
   → inverse-transform **context** V sum. Bit1 (stored Q rotation) is irrelevant: Stage C uses
   its own projected Q. Follow Stage B, not qkvr's stored-Q bit.
5. The rel bias / gate / sink are basis-independent; only K-dot and V-sum change.
6. wave64 requirement: the `if (t < 64)` FWHT assumes 64-lane subgroups, exactly like
   `dfly2kv_attn.comp`; preserve that existing precondition (do not run these shaders on a
   wave32 pipeline).

### 2.4 Verification

* `ROT==0` A/B: `CHERRY_KV=full=kvarn6:kvarn6...;swa=f16:f16` before/after — SPIR-V must show
  the branches specialized away; logits bit-identical.
* `ROT&4` path: `CHERRY_KV="...;swa=q6_0:q6_0"` (rot_swa = 5) or `CHERRY_KV_ROT=5`; compare the
  draft's Stage B/C output and end-to-end greedy stream against the f16 ring. The oracle is
  basis-agnostic in exact math, so `dfly2kv_ref.py` still applies; the kernel must inverse the
  transform or its `corr` stage will diverge first.
* `ROT&1 only` (`CHERRY_KV_ROT=3`): verify scores change only for the context part; block
  read unchanged.
* Assert at boot (debug): `rot_swa & 4 == 0 || dspl == 1`.

---

## 3. B5 — oracle local window off-by-one

`engine/tools/dfly2kv_ref.py`:

```diff
-324:        lo = max(0, p0 + s - (WIN if local else 1 << 30))
+324:        lo = max(0, p0 + s - ((WIN - 1) if local else 1 << 30))
```
```diff
-358:        lo = max(0, p0 + s - WIN) if i in (0, 2) else 0
+358:        lo = max(0, p0 + s - (WIN - 1)) if i in (0, 2) else 0
```

`correction_slot` already uses `WIN - 1` (`:416`) and is the precedent; **do not change it**.

Why this is exact:
* Stage B GPU: `key0 = p0 > DF_WIN-1 ? p0-(DF_WIN-1) : 0` (`dfly2kv_attn.comp:176`), context
  keys `< p0` (`:238`), and any `dist >= DF_WIN` is masked to `-1e30` (`:292-296`).
  Per row `s`, the surviving set is exactly `{k : 0 <= p0+s-k <= WIN-1}` — the Python set with
  `lo = p0+s-(WIN-1)` and `hi = p0` (the fixture's `ctx_len = max(p0,1)` already clamps
  `hi = p0+s` to `p0`; see `main()` `:645`).
* Stage C GPU: `cstart = p0+SLOT-(DF_WIN-1)` and `nc = p0-cstart` (`corr.comp:187-188,222`);
  Python `correction_slot:416` matches.
* The old Python bound included the distance-`WIN` key, which the kernel suppresses. At
  `p0 >= WIN` the oracle therefore added one finite-bias term the GPU discards → `ao`, `lse`
  and later `corr` stages drift.

Verification: `python3 engine/tools/dfly2kv_ref.py --synthetic --ctx 0,7,1023,1024,8191,8192`
(sanity), and with `--check-upstream` (CPU torch) the stage `ao`/`logits` comparison must still
pass; the bug is only visible against the GPU at depths ≥ WIN.

---

## 4. B6 — dead `df_wget` + stale comment

### 4.1 `engine/shaders/dfly2kv.glsl`

`df_wget` (`:59-68`) and its only caller `df_dot` (`:71-75`) are unreferenced (grep across
`engine/shaders/**`: only the definitions themselves). The landmine: the F32 arm uses
`(i*nout + o)` (`[in,out]`, contiguous `o`) while the Q8_0/IQ4_NL arms are output-row major
(`o*nb + i/32`). One signature silently means two layouts; a future caller copying a matvec
idiom gets a transposed read with no compile error.

Patch:
* delete `df_wget` and `df_dot` (lines 56-75, including their comment);
* header lines 4-6: replace "df_wget is the one decoder for all three formats" with
  "Weight decoders live in the matvec kernels (mmv); this header carries only the shared
  shape/rotation helpers and the Q4_K embedding decoder.";
* (same sweep, grep-verified unreferenced) `df_rms` (`:77-96`), `df_silu` (`:98`),
  `df_clip_factor` (`:100-101`) may be deleted too. `df_q4k` (`:103-129`) **stays**: used by
  `dfly2kv_corr.comp:86`; `df_tau` stays (used by `dfly2kv_prep.comp:23`).

### 4.2 `engine/src/engine.rs` stale comment

Current line 8120-8121:
```rust
// Target-slot proof: the shader's LAYER_IDX 37/39/7 are asserted against the resident
// visit map and the target's own sliding-window pattern, never assumed from the draft GGUF.
```
Replace with the real constants (`dspark.rs:35-37`):
```rust
// Target-slot proof: LAYER_IDX 17 (SWA ring of visit 20), 3 (full slot of visit 23) and
// 19 (SWA ring of visit 22) are asserted against the resident visit map and the target's
// SWA/full/SWA pattern, never assumed from the draft GGUF.
```
Note for the red-teamer: the tally says "engine.rs:8110"; the current tree's wrong ids are at
**8120**. Lines 8108-8110 (the `nctx_qsa` upper-bound check) are accurate as written and should
not be edited for B6.

Also update `dfly2kv.glsl:27-29`'s SPEC_WORDS list to mention word 8 (`SELROW`) from B1, and
`dfly2kv_attn.comp:8` (`row-0 sel[]` → `last committed row's sel[]`).

---

## 5. Cross-cutting: LOG/SPEC + red-team checklist

Per component rules this is a behaviour change in `dfly2kv`:
* Add `engine/LOG.md` entries with measured results (B1: spec-check stream + no fault for
  `CHERRY_SPEC_B4=0/1`, prompts 512/2048; B4: `swa=q6_0` acceptance/KL; B5: oracle vs GPU
  stage error; B6: no-op).
* If a `SPEC.md` exists for the drafter, bump it for the new ctl word 8 contract and the
  Stage C `ROT` constant.
* Record B1/B4 attempts in `kernel-kb/` per the kernel-work rule (failure modes included).

Questions a reviewer should attack (answers are in the design):
1. Can `sel_row` ever be `> 31`? No: every writer clamps/uses `j-1 < n` with `sel=true` only
   when `n <= QSA_ROWS`; the sentinel is `u32::MAX`.
2. Does `note_sel_rows` run before the draft in the same submission? No: the draft CB reads
   BAR ctl at execution; the host writes `ctl[8]` before submit, and the verify pass (which
   overwrites sel) executes *after* the draft in the same CB. Proven by the round order in
   `spec_round_begin` (`draft_cb` then `verify_cb`, `engine.rs:7962-7970`) and `spec_round`
   (`spec_draft_round` then `run_cands_spec(...,2)`).
3. Is `last_sel` still the verify's value when `spec_round_commit` runs? Yes: no pass runs
   between `run_cands_spec`/`spec_round_begin` completion and the commit loop; no other code
   writes `last_sel`.
4. Does the fallback drop keys the host grid expects? No: `dfly2kv_nch_qsa` is an upper bound;
   `nsel=0` only shrinks the walked set.
5. Is the Stage C V transform legal under `DSPLIT=4`? No; host forces 1 when `rot_swa & 4`.
6. Does B5 change non-local layers? No: the `1 << 30` branch is untouched.
7. Does deleting `df_wget` remove the only F32 decoder? It was dead; F32 weights are consumed
   by `mmv`/`df_q4k` paths, not by this header. Grep evidence included.
