# `CHERRY_SPEC_B4` throughput: make 4-slot speculation beat plain `n=4`

Read-only design. No repo file edited, no GPU binary run. Line numbers are the working tree as read
2026-12-03 (`src/serve.rs` 1807, `engine/src/engine.rs` 9309, `engine/src/dspark.rs` 1994). Re-read before
patching; every anchor below is a grep target, not a stable number.

Tags: **[MEASURED]** = a number already in `engine/LOG.md` / `README.md` / `kernel-kb/`; **[DERIVED]** = exact
arithmetic over the code, the GGUF inventory or a measured anchor; **[INFERENCE]** = estimate, no measurement.

---

## 0. Verdict

`CHERRY_SPEC_B4=1` is correct (L-091) and structurally wrong for throughput. Three things, in order of cost:

1. **The round is not one submission.** Each slot's draft is its own `submit` + `fence wait`
   (`engine.rs:8312-8316`), *and* every slot's settle does another submit+wait for the KVarN seal
   (`spec_settle` → `seal_upto_tagged`, `engine.rs:7886-7910`, `7165-7181`). A 4-slot round is therefore up to
   **9 GPU round trips** for 4 drafts + 1 verify.
2. **The width budget is per slot, never per round.** `serve.rs:646-654` caps each slot at
   `sp.w ≤ 7` and `spec_b4()` lifts the row cap to 32, so a `--draft-max 7` round can enter the
   `n ≥ 16` prefill family (all-or-nothing `pf()` switch at `gemm_min()=16`, `engine.rs:1052,2604`) for 4
   independent sequences. That is the worst shape in the whole engine: `gemm_mmq`'s 128-row dense tile and
   `gemm_moe`'s 64-token expert tile are ~25-50 % occupied, and `attn_pf` scans the context twice at n=32.
3. **The drafter work is 4× redundant** (4× 205 MiB of draft weights) and mostly latency-bound, because the
   DFly2-KV draft is 3 short layers + a 7-deep correction chain per slot.

What fixes it, in order of effect per unit of risk:

| Fix | Effect on the 4-slot round | Cost |
|---|---|---|
| **B**: round-level row budget `Σ(1+W_i) ≤ 8` (the measured knee), allocator inside it | removes the n≥9 dead zone and the n≥16 prefill cliff | tuning only |
| **A**: one CB chain per round (`[draft s0..s3][H1][verify]`, one fence), seals queued into the next CB, per-slot BAR tables | ~7 GPU round trips removed | host-side, no shader edits (R1) |
| **C**: one 32-row draft pass instead of 4×8 rows | draft weight traffic 820 → 205 MiB, 4× fewer draft dispatches | 4× draft scratch + row→slot in 12 shaders (R2) |
| **D**: verify-side kernel work (row-exact MoE verify, decode family to n=32, QSA chain past 8) | t(8) −3.5 ms, unlocks B=16 | kernels (phase B only) |

Expected, DFly2-KV Q4_K + 32K Q5_K head, `--ram-kv`, 4 slots × 128 tokens (the exact Gate C harness):

| Config | Verified rows | Round | A/slot | Aggregate | vs 134.8 |
|---|---|---:|---:|---:|---:|
| Today (Gate C) | ≤32, ~7-18 | 69 ms [DERIVED] | 1.51 | 87.2 [MEASURED] | −35 % |
| **A+B, DFly2-KV** (`B=8`, W=1) | 8 | 39.5-41.5 ms | 1.60 | **154-162** | **+14…+20 %** |
| **A+B+C, DFly2-KV** | 8 | 38.1 ms | 1.60 | **168** | **+25 %** |
| **A+B, DFlash-2** (`B=8`, W=1) | 8 | 39.5-41.5 ms | 1.75 | **169-177** | **+25…+31 %** |
| A+B+C, DFlash-2 | 8 | 38.1 ms | 1.75 | **184** | **+36 %** |
| A+B+C+D, DFlash-2, `B=16`, W=3 | 16 | 39.7 ms | 2.63 | **~265** | **+97 %** |
| A+B+C+D, DFly2-KV, `B=16`, W=3 | 16 | 39.7 ms | 2.03 | **~204** | **+52 %** |

The single decision number is **Δt = t(8) − t(4)** in the Gate C environment (measured 29.7 ms at n=4). Every
row of that table assumes Δt = 7.0 ms **[DERIVED]** from the L-019b n=4→n=8 marginal (523 GB/s);
Δt = 4 ms moves the A+B rows to ~175 (DFly2-KV) / ~192 (DFlash-2), Δt = 9 ms to ~154 / ~169. R0 measures it
before any code lands.

---

## 1. Cost model

### 1.1 The target's bytes (from the GGUF, exact)

`Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`: 11,111.6 MiB of tensors, 48 visited slots (24 layers × loop 3),
8 full-attention slots, 40 SWA-1024, 128 experts / top-8.

```
base   = dense(1307.69) + loop_ctrl(216.84) + head/norms(303.70) = 1828.23 MiB / step   [DERIVED]
expert = U(n) x 154.88 MiB,  U(n) = 128 (1 - (15/16)^n)
```

| n | 4 | 5 | 6 | 7 | 8 | 12 | 16 | 24 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U(n) | 29.12 | 35.29 | 41.13 | 46.47 | 51.62 | 68.99 | 82.42 | 100.80 | 111.77 |
| GB | 6.647 | 7.651 | 8.593 | 9.470 | 10.300 | 13.13 | 15.306 | 18.292 | 20.074 |
| ms @ 507 GB/s | 13.11 | 15.09 | 16.95 | 18.68 | 20.31 | 25.90 | 30.19 | 36.08 | 39.60 |

Decode is weight-bandwidth bound at these shapes (39 GFLOP at n=4 = 0.61 ms at the 64.2 TOPS dot4 peak) until
n≥24, where compute reaches ~50 % of the memory time **[DERIVED, audit_4slot_kernels_roofline §2.1]**.

### 1.2 Measured anchors (all on the 6900 XT)

| Anchor | ms | Source |
|---|---:|---|
| plain `n=1` tick | 11.8 (depth 0) / 13.4 (8k) | README / L-012 **[MEASURED]** |
| plain `n=4` tick | 24.96 (8k, no `--ram-kv`) | L-019b **[MEASURED]** |
| plain `n=4` tick | **29.7** (Gate C env: `--ram-kv`, kvarn_hi, 4 slots) | 134.8 tok/s ÷ 4 **[MEASURED]** |
| plain `n=8` tick | 31.94 (8k) | L-019b **[MEASURED]** |
| spec round, 1 seq, W=3 (n=4 rows) | 34.4 | README **[MEASURED]** |
| spec round, 1 seq, W=7 (n=8 rows) | 36.4 | README **[MEASURED]** |
| solo DFly2-KV IQ4 round, W=1 | ~20.1 | 12.7 ms/token × 1.58 tok/round, L-088 **[DERIVED]** |
| batched 4-slot round (Gate C) | **~69** | 5.87 s, 512 tok, 173 accepted **[DERIVED]** |

Interpolated `t(n)` used everywhere below: anchored at t(4)=29.7 and extended with the measured 523 GB/s
marginal from L-019b's n=4→n=8 step:

| n | 4 | 5 | 6 | 7 | 8 | 9-15 | 16 | 24 | 32 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| t(n) ms | **29.7** | 31.6 | 33.4 | 35.1 | **36.7** | n/a — dead zone | 46.3 | 52.0 | 55.4 |

Decomposing the 69 ms round with t(n≈7.4)=35.6: drafts+seals+host ≈ 33 ms for four slots. A solo DFly2-KV
W=1 round is 20.1 ms against a ~16 ms two-row verify, i.e. one draft ≈ 4 ms of GPU work; 4 × 4 = 16 ms, so
**~17 ms of the batched round is pure serialization** (3 extra draft fences, 4 seal submits at ~0.3-1 ms each,
plus the GPU idling between CBs). That number is the design's first target and it is not a kernel problem.
*Caveat:* the alternative reading of the Gate C counters (256 of the 512 tokens came from the per-slot plain
pre-64 floor, i.e. ~21 batched rounds of ~141 ms at ΣW ≈ 13.7, n ≈ 18) makes the verify, not the
serialization, dominant. Either way the round must reach ≤ 42 ms at n = 8 and both defects must go; R0's
per-phase timestamps decide the order (§10 q2).

### 1.3 Where the verify cost per row jumps (the knee — this is the whole point of B)

Every row-count gate in the engine switches at exactly 8, then again at 16:

| Gate | Site | n ≤ 8 | 9..15 | ≥ 16 |
|---|---|---|---|---|
| dense projections: Q8_1 dot4 (`v_dot4_i32_i8`) | `engine.rs:2794-2800`, `2950`, `3036`, `5079`, `6447` (`(1..=8).contains(&self.n)`) | **dot4** | mmv7 `nb=16` (2× row waste) | `gemm_mmq` |
| QSA score/select/gather chain | `plan_batch` `engine.rs:6659-6672` (`n <= SPARSE_ROWS`, `SPARSE_ROWS=8` @1785) + `segment_cb` @4445 | **sparse gather** | **dense `attn3` scan** (12 rows × 377 MB at 32k) | dense `attn_pf` |
| QSA union bitmap | `engine.rs:6699` (`run_count <= QSA_RUNS(4) && maxrun <= 8`), `qsa.rs:39-40` | 1 bitmap/run | ✗ | ✗ |
| MoE down dedup | `engine.rs:5056,5079` (`(2..=8)`) | **dedup** | ✗ (reads n·8) | implicit |
| MoE `mmv7_moe` rows/expert | `MOE7_ROWS = 8` `engine.rs:1597,3281` | 1 item | split items, weights re-read | `gemm_moe` 64-tok items |
| conv verify history | `conv.comp:157-161` (11-row history ⇒ `ns <= 8`) | ✓ | ✗ (silent no-rewind) | ✗ |
| kernel family (all stages, `pf()`) | `engine.rs:1052,2604` (`n >= gemm_min()`) | decode | decode | **prefill family** (`gemm_mmq`, `gemm_moe`, `attn_pf`) |

Two consequences:

* **n = 8 is the last cheap row.** 9-15 is a hole: no dot4, no QSA chain, no dedup, 2× mmv7 row buckets. Any
  allocator that can produce 9..15 must be prevented from doing so.
* **4 slots × W=1 is exactly n = 8.** The batched path's best shape today is therefore W=1 for all four slots,
  which needs no kernel work at all.

### 1.4 Why n=8 still wins even though it reads more bytes

n=8 reads 10.30 GB against 6.65 GB at n=4 (+55 % **[DERIVED]**) but produces 1.6 tokens/slot instead of 1.0
(+60 %). The byte ratio alone is a wash; the win is amortizing the *fixed* per-tick cost (≈1,600 dispatches,
the dense half at 141-266 GB/s, the `--ram-kv` QSA plumbing). Measured efficiency: n=4 reaches 44 % of its
byte roofline in the Gate C env (52 % in L-019b), n=8 reaches 63 % (L-019b) — the wider batch is *more*
efficient per byte, which is the second reason n=8 wins. Break-even is `A > t(8)/t(4) = 1.24`; DFly2-KV's measured per-draft acceptance
is 57-60 % ⇒ A = 1.57-1.60, DFlash-2's is 75 % ⇒ A = 1.75 (L-088/L-090). Both clear it, but by only 25-40 %,
which is why the *marginal* Δt is the number to measure and why the draft must become nearly free.

---

## 2. Root causes, ranked, with the exact sites

### RC1 — 9 GPU round trips per round (biggest)

* `serve.rs:1305-1354` `batched_round`: the loop calls `e.spec_draft_for(...)` per slot; that function
  (`engine.rs:8266-8323`) does host `embed_row` + rmsnorm + a 9 KB BAR write, a 106 KB `dtick` write (all 26,640 words), a
  `dcache` lookup, `submit`, `wait(500 ms)`, then reads `dids` over BAR and retires `ctl[3]`.
* `serve.rs:1225-1303` `spec_round_commit` → `e.spec_after_round_at` → `spec_settle` → for a KVarN slot
  `seal_upto_tagged` (`engine.rs:7165-7181`) = another `submit` + `wait` **per slot per round**.
* `flush_batched_rewinds` (`serve.rs:493-506`) adds up to 4 more synchronous rewind submits whenever a plain
  tick follows a partial round.

The solo handoff path already solved exactly this (`spec_round_begin`, `engine.rs:8003-8080`: `[seal][draft]
[verify]` in one `submit_many` + one fence, with `pending_seal` queued). The batched path never got it.

### RC2 — the row budget is per slot, so the round lands in the worst kernel band

`serve.rs:646-654`: `w = sp.w.min(room-1).min(spec_rows_cap-1).min(kv_cap-pos0-2)` — no Σ across slots.
`serve.rs:657` asserts only `rows <= 32 && slots <= 4`. `CHERRY_ADAPTIVE_W=0.60` trims each slot *after* its
draft but the sum still reached ~18 rows in Gate C [DERIVED from 287 drafts / 83 slot-rounds].

### RC3 — 4× redundant draft work

`Draft` scratch is one 8-row block (`DBLOCK=8`, `dspark.rs:26`; `cur/xn/q/k/v/gu/gup/act` at `dspark.rs:211-224`).
Four drafts therefore read the DFly2-KV weights four times: 205 MiB each
(Q8_0 70.6 + IQ4_NL 134.4 + F32 0.4 MiB, exact GGUF inventory of
`dfly2kv-Inkling-2-Mini-IQ4_NL.gguf`, 215.5 MB / 205.5 MiB) = 820 MiB = 1.7 ms of pure duplication, plus 4× the
dispatch chain (~100 commands each) at ~1.3 µs/command. (The Gate C drafter was the Q4_K surgical build,
188.3 MB / 179.6 MiB, so this estimate is conservative by ~10 %.)

### RC4 — `spec_prefill()` is not row-aware (latent correctness, not speed)

`engine.rs:687-690` is `spec != 2 || spec_b4()`. Several arms read it with a gate that is *not* `k.pf()`:
`gu_fuse_q8_arm` (`5946`: `(k.pf() || (k.n >= 2 && pf_fam("moe"))) && spec_prefill(k.spec)`) and `dn_tk64`
(`3382`). Under `CHERRY_SPEC_B4=1` + `CHERRY_PF_FAM=moe` an **n ≤ 8** verify would take a prefill-family
fusion and lose per-row bit-identity against solo decode, silently. Gate C did not set `PF_FAM`, so it was not
hit; with B ≤ 8 it must be impossible by construction.

### RC5 — `spec_after_round_at` refuses non-DFly2-KV drafters

`engine.rs:7880-7884` `ensure!(draft_kind() == Dfly2Kv)`. Necessary only because the *target-side* settle used
to be routed through the single-slot `Engine.spec` mirror; the seal/QSA logic in `spec_settle` is
drafter-agnostic. DFlash-2 needs its own per-slot state (RC3's `Draft.kv` and `inject`), not this gate.

---

## 3. Design

### 3.1 B — round-level row budget and per-slot allocator

New knob **`CHERRY_B4_ROWS`** (strict integer, default `8`; allowed `4..=32`, but the allocator refuses 9..15
and >16 until phase D lands: `9..=15` and `17..=32` are clamped to 8/16 with one boot warning).

Allocator (`serve.rs`, pure function so it is unit-testable without an engine):

```rust
/// Rows = sum over ready slots of (1 + W_i). Every ready slot contributes its anchor row.
/// Give each slot its base row first, then hand out the remaining budget one row at a time to the slot
/// with the largest marginal probability prod_{j<k} p[s][j] (greedy is optimal for a fixed row count
/// because every extra row costs exactly one row and yields prod_j p).
fn b4_alloc(rows_budget: usize, ready: &[Ready]) -> Vec<usize>;  // W_i, 0 allowed
struct Ready { w_max: usize, cap: usize, p: [f32; 8] }         // per-slot caps already min()-ed
```

Rules:

1. `Σ (1 + W_i) ≤ B`; `W_i ≤ min(spec_rows_cap(pos0)-1, room-1, kv_cap-pos0-2, w_max, 7)`.
2. `p[s][j]` is a per-slot, per-position acceptance EMA (α = 0.5, initialised to 0.60 DFly2-KV / 0.75
   DFlash-2 from L-088), updated after every round from `accepted`: positions `< accepted` observed 1,
   position `== accepted` observed 0, the rest decay. No device read-back is needed before the draft, which
   is what keeps the round to one fence.
3. A slot whose EMA(accept at j=0) < 0.15 for 8 consecutive rounds gets `W_i = 0`: it stays *in* the verify
   batch (one anchor row) and advances one token — the "fallback to plain decode" without a second tick.
   `W_i = 0` is already a legal round on the host side: `accept_cands(w=0)` returns `cands[0]` and
   `b4_verify_state(row0, 0, 0)` yields `keep = 1`, `rewind = false`.
4. If a slot is not ready (no `pending`, `pos0 < 64`, seal-tile straddle), it simply contributes no row.
5. Deterministic tie-break by `res` so the CU/stream shape is reproducible.

With `B = 8` and four ready slots this yields exactly `W = [1,1,1,1]`, n = 8. With `B = 6` and three ready
slots, `[1,1,1]`, n = 6. With `B = 8` and two slots, `[3,3]`, n = 8 (the DFlash-2 configuration: A ≈ 2.63).
Consequence for tuning: with four ready slots `B` binds and `--draft-max` is inert (W is capped at 1 whatever
the flag says); `--draft-max` only matters when fewer slots are ready. Log the allocator's `[W_i]` and the
chosen `n` once per 50 rounds next to the existing `b4.1/b4.0` line (`serve.rs:672-680`) — the whole design is
unverifiable without that line.

### 3.2 A — one submission per round

Round = `submit_many([draft_s0, draft_s1, draft_s2, draft_s3, h1, verify])` → one fence. (CBs on one queue are
ordered, so the split into CBs costs nothing; it avoids merging six `Rec`s into one command buffer and keeps
the `dcache` per-slot keys intact. If a single CB is preferred, `Rec` concat already exists via the handoff
path.)

Ordering inside the queue, and why:

1. **draft_s** — begins with its own guarded `conv_rewind` (`Draft::rewind`, `dspark.rs:1114-1118`) reading
   *that slot's* `ctl[s]` words 3/4/7, then H0 (anchor embedding for slot s, `dspark_handoff` MODE 0), then
   the block forward + Stage C for `W_s`.
2. **h1** — one dispatch, grid `(n_rows, 1, 1)` over the verify rows: `id = (row == r0) ? ctl[s].anchor :
   dids[s][(row-r0-1)*32]`, `emb[row] = raw Q4_K dequant(id)`. This is the existing `dspark_handoff` MODE 1
   generalized from one run to `QSA_RUNS` runs (`dspark_handoff.comp:108-117`). The run index `s` needs one new
   host word: the tick row block is `ROWD = 12` words (`engine.rs:1217`) with 0..9 used
   (`res/pos/pos0/r0/nseq/pt/pt/res/epoch/clk`, `engine.rs:4175-4188`), so **word 10 becomes the descriptor
   slot index** for batched rows (0 otherwise) and `row_r0`/`row_nseq` stay authoritative for the run bounds.
3. **verify** — the existing `segment_cb(.., spec=2, dev=true, ..)` over the host-planned batch of
   `Σ(1+W_i)` rows. `plan_batch` is called *before* the submit: it depends only on `(res, pos)` tuples, which
   the host knows (draft token ids are not in the tick; embeddings are `mb.emb`, written by h1).

Host work per round, all before the submit: 4 × `write_draft_ctl` (BAR), `b4_alloc`, `plan_batch`,
`segment_cb`. Note the drafter tick is allocated `TICK_WORDS = 16 + 2048*12 + 2048 = 26,640` words
(`engine.rs:1216-1220`) and `write_draft_ctl` rewrites **all of it** for every draft (`dspark.rs:8211`), i.e.
4 × 106 KB of BAR traffic per round for words the drafter never reads (it uses 0..15 and 32..59). Shrink the
drafter's `dtick`/`otick` to 64 words (D8) — a 4× 106 KB → 4× 256 B saving per round and a 106 KB `Vec` alloc
per draft removed. After the single fence: read 4 lanes of (`dids`, `cands`, `out_q`, `confidences`) and run the
per-slot accept/commit loop unchanged (`accept_cands` + `spec_round_commit`, `serve.rs:1192-1303`).

**Seals.** `spec_settle`'s KVarN seal becomes non-blocking for the batch: `pending_seal: Option<Rec>` →
`Vec<Rec>` (`engine.rs:7165-7181` already has `seal_upto_record` + `keep_pending`), and the next round's
`submit_many` prepends all pending seal CBs, exactly like `spec_round_begin:8058-8070`. Zero extra fences.
If the next action is a plain tick, `drain_seal` submits the whole Vec once.

**Rewinds.** Same mechanism: `Draft::rewind` is one dispatch per slot CB guarded by `ctl[s][3]`, so a pending
partial round is consumed by the slot's own next draft with no separate submit. `conv_rewind.comp` needs the
per-slot table only for the *plain-tick* case: today it reads guard/keep from `spec[3]`/`spec[4]` and keeps only
the row whose resident `seq == spec[7]`; the table form reads `ctl[seq][3]`/`ctl[seq][4]` per resident
(`seq` is already the resident index, and the target's conv state is `[conv-slot][seq][3][totC]`, so the
`seq != spec[7]` filter becomes "this resident's own guard", one line), which lets a single dispatch
(`grid.y = 48`, `dspark.rs:1114-1118`) flush all four slots' pending rewinds. `flush_batched_rewinds`
(`serve.rs:493-506`) then becomes that one dispatch folded into the plain tick's CB via the existing
`spec_rewind_merge` arm rather than four submits.

**Deferred: device-side accept (H2).** Not required. The host accept loop is needed for T>0 anyway
(`spec_accept` with the draft's `q`), and the only thing H2 would save is one 12 KB D2H readback, which rides
the same fence. Greedy batches can opt in later.

### 3.3 C — one 32-row draft pass (R2)

R1 (above) already removes the round trips but still reads the draft weights 4× (820 MiB). R2 fuses the four
slots' 8 rows into 32:

* `Draft` scratch ×4: `cur/xn/xn2/opre [4*8][D]`, `q [4*8][3072]`, `k/v [4*8][1024]`, `gu/gup/act
  [4*8][8192]`, `hcorr [4*8][D]`, `inp [4*8][4608]`, `bk/bv [4*8][8][128]`, `part [4][nchunks][8][8·QH][130]`,
  `desc [4][35]`. Total +~20 MiB, against 435 MiB free at 4 slots (Gate C peak 15,933/16,368).
* Row→slot: `s = row >> 3`, `j = row & 7`. Every draft kernel already indexes rows by
  `gl_GlobalInvocationID.y` (`dfly2kv_qk (24, DBLOCK, 4)`, `dfly2kv_merge (24, DBLOCK, 1)`,
  `dspark_attn (DBLOCK, 8·QH, 1)`, …); the change is `grid.y = 32` and a per-row `s` used to select
  `ctl[s]`, `dtick[s]`, `desc[s]`, `dids[s]`, `qraw[s]`, … i.e. `base + s*stride`.
* Stage C becomes per **depth**, not per (slot, depth): `for d in 1..=max W: dispatch 4 rows (one per slot)`,
  then one 4-row head GEMV + one `topk` over 4 rows + per-slot `dfly2kv_sample` with that slot's draws.
  Weight reads drop from `ΣW × 110 MiB` to `maxW × 110 MiB`.
* Estimated: 205 MiB (0.42 ms) + maxW × 0.23 ms + ~0.4 ms dispatch/latency ≈ **1.1 ms** for the whole batch,
  against ~4 ms GPU for one solo draft today.

R2 is optional for the go/no-go (R1 should already clear it) and is a pure bucket-brigade: shader edits only,
bit-exact by construction (each row's dot order is unchanged; the only cross-row change is *which* lane reads
which weight block, and each output is still one thread's ascending sum).

### 3.4 Per-slot BAR tables (R1 requirement)

`ctl`: `[4][16] u32` (grow the allocation at `dspark.rs:827-828,955-956`; `SPEC_WORDS` stays 16, add
`SPEC_SLOTS = 4`). `dtick`/`otick`: `[4][64]` (D8). `sel_ctl`: `[4][16]`. `dids`, `cand_rb`, `out_q_rb`:
`[4][…]`. `write_draft_ctl(…, s)` writes at `s*SPEC_WORDS`; the per-slot `record` pushes `ctl.addr +
s*SPEC_WORDS*4` (and `dtick + s*TICK_WORDS*4`) as its `p.ctl`/`p.tick`, so **no shader change** for R1 and the
`dcache` key becomes `(w, slot, dev_bit)`.

### 3.5 DFlash-2 multi-slot (the default live drafter)

DFlash-2 is not zero-state: `inject` (`dspark.rs:1132-1160`) appends each committed pass's K/V into the
drafter's own rings, and `record_dflash2` attends `[pos0-win, pos0)` of them (`dspark_attn.comp:6-7,40-41`).
The state is per **sequence**, and `Draft.kv[il]` holds exactly one set (5 layers × 2 planes × 2112 cells ×
1088 B = 21.9 MiB, `dspark.rs:881-895`).

Changes:

1. **Rings ×`spec_batch()`**: `ring_bytes = n_ring * 2 * ring_cells * KV_POS * slots`; `kvk/kvv(il, s)`
   (`dspark.rs:1093-1103`). Budget: DFlash-2's drafter is 346 MiB vs DFly2-KV's 229 (+117) and the 4 ring
   sets add 87.6 ⇒ **+205 MiB**, leaving ~230 MiB of Gate C's 435 MiB margin (R2's +20 MiB included).
2. **Injection per slot**: the committed tick carries one row per resident slot; `dspark_nrq` gains a
   `ring_base[QSA_RUNS]` table and selects by the row's `res` (tick row word 7 already carries it). 5 layers ×
   2 planes × 4 slots of dispatches collapse into 10 dispatches over the tick's rows.
3. **Draft instance per slot**: the block forward reads its own ring base, so R1's per-slot CB is enough; no
   new shader logic beyond the base address.
4. **No drafter rewind needed**: ghost K/V written by a verify batch sits at positions `>= pos0'` and the next
   draft only reads `key < pos0'`; every position is rewritten exactly once by the round that commits it.
   (This is why the solo path never needed one.)
5. **Coverage claims**: `drafter_state()` (`engine.rs:8326-8329`) must return `None` when `spec_batch() >= 2`
   (4 sequences, one `dseq`/`ddlen` cannot describe it), and `drafter_snap_issue/snap_regions` must refuse the
   batch mode — the 4-slot path always prefills at least one row per resume, which re-injects the ring.
6. `spec_after_round_at`'s `ensure!(Dfly2Kv)` (`engine.rs:7881-7882`) is dropped; the target-side settle is
   already drafter-agnostic, and DFlash-2 needs no per-slot target state.

Acceptance is the prize: DFlash-2 measured 70-81 % per draft with avgW 2.3-3.2 at `CHERRY_ADAPTIVE_W=1`
(L-088) ⇒ A(1)=1.75, A(3)=2.63, A(7)=3.58. With B=16 in phase D, W=3 gives ~260 tok/s.

### 3.6 D — verify-side kernels (phase B, needed only for B=16)

From the audit, in the order that pays:

* **O2 row-exact MoE verify** (`mmv7_moe` item = expert × ≤32 rows instead of `n·8` scalar reads, per-row
  ascending accumulation → bit-exact): −2.5 ms at n=8, −3.5 ms at n=12.
* **O1 decode family to n=32**: extend the dot4 gate (`(1..=8)` → `<= 16`/`32` with a bigger `NB` bucket) and
  `MOE7_ROWS` (8 → 32; today an expert with >8 pairs is split and re-read). Target t(16) 46.3 → 38-40.
* **O3 QSA chain to n=16** (`SPARSE_ROWS` and the union bitmap): restores sparse decode attention for the
  9-16 band. Only needed once B > 8.
* Already done and *not* a cliff: verify is deliberately ungrouped at `spec=2` (`grouped &&= k.spec != 2`,
  L-012) and **faster** that way (W=3 stream 14.1 vs 16.2 ms/step [MEASURED]) — do not "fix" it. `mix_conv_fuse`
  does not apply (each run has >1 row when W ≥ 1).

### 3.7 Numerics contract: bit-lossless per row at B ≤ 8

At `n ≤ 8` every kernel on the verify path is row-independent: dot4's `NB = next_pow2(n)` only widens the row
bucket (the prototype's "row0 bit-identical n=1..8"), `mmv7` likewise, MoE is ungrouped (per-row `mmv_moe`),
dedup is per (expert, row), the QSA union is one bitmap **per run**, `attn3` is one row per WG, conv mode 2 keeps
one 11-row history **per run**. Therefore:

> **With `Σ(1+W_i) ≤ 8`, each slot's committed stream must be bit-identical to that slot's solo W=1 stream.**

This is a stronger and cheaper gate than L-080's "n≥16 reduction order differs", and it is what makes
`CHERRY_SPEC_B4=1` a default candidate at all. The gate is `spec-check`-style: drive 4 slots through the batched
path and 4 separate `Engine::spec_round` runs on the same prompts/anchors, compare per-slot tokens. RC4's
`spec_prefill` row-gating is required for this to hold.

---

## 4. Exact code changes

### 4.1 `src/serve.rs`

| # | Site | Change |
|---|---|---|
| S1 | `batched_round` (1305-1354) | Replace the per-slot `spec_draft_for` + `draft_sampled_q` loop with: allocator → 4 × `write_draft_ctl` + 4 × `draft_cb_for(slot,w)` + `b4_emb_rows()` + `run_cands_spec_dev(batch, 2)`; one `submit_many` + one fence; then the existing per-slot `accept_cands`/`spec_round_commit` on the landed readbacks. |
| S2 | new `fn b4_alloc` (§3.1) | Pure; unit-tested for Σ ≤ B, the greedy marginal order, `W=0`, and the "never 9..15" clamp. |
| S3 | `Active` (20-58) | Add `acc_ema: [f32; DBLOCK]`, `low_streak: u8`; drop `draft_acc/draft_n` into the round stats (keep the counters for the log line). |
| S4 | attach block (591-631) + readiness gate (640-655) | One slot rejected → it contributes no row, the others keep their round (no whole-round abort). Keep `pos0 >= 64`, add the per-slot seal-tile check here instead of inside the allocator. |
| S5 | `flush_batched_rewinds` (493-506) | One `spec_flush_rewind_table(&[(res,keep);4])` call (single dispatch, folded into the next CB); no per-slot submits. |
| S6 | `spec_round_commit` (1225-1303) | No fence-producing calls: `spec_after_round_at` must only record the seal (`pending_seal` Vec) — see E5. |
| S7 | `finish_done` (1421-1470) | Detach flushes the slot's rewind through the table dispatch, once for all finished slots. |
| S8 | plain-tick path (757-1040) | Unchanged. A `W = 0` slot is still forwarded by its anchor row inside the verify batch (spec=2), so it never needs a spec=0 tick of its own; the plain path keeps serving unattached/low-context slots. |

### 4.2 `engine/src/engine.rs`

| # | Site | Change |
|---|---|---|
| E1 | `spec_b4()` / `spec_batch()` (681-684, 7620-7623) | `spec_batch()` = `4` for **DFly2-KV and DFlash-2** when `spec_b4()`; add `b4_rows()` reading `CHERRY_B4_ROWS` with the 9..15/17..32 clamp + boot warning. |
| E2 | `spec_prefill(spec)` (687-690) | → `spec_prefill(spec, n)`: `spec != 2 \|\| (spec_b4() && n >= gemm_min())`; update the 6 call sites (725, 979, 2632, 3382, 5502, 5946) so an n≤8 verify can never take a prefill arm. **Numerics invariant.** |
| E3 | new `spec_draft_batch(&mut self, reqs: &[DraftReq], out: &mut Rec)` | Writes all four ctl/tick/sel blocks, resolves `dcache[(w,slot,dev)]`, records the four draft CBs, returns them (no submit). `DraftReq { res, anchor, pos0, frow, keep, rewind, w }`. |
| E4 | `spec_draft_for` (8266-8323) | Becomes the 1-slot wrapper of E3 (keeps the solo/handoff path and its tests untouched). |
| E5 | `spec_settle` (7886-7910) | For `nres > 1` use `seal_upto_record` + push into `pending_seal: Vec<Rec>`; drain on the next submit or plain tick. |
| E6 | `spec_after_round_at` (7880-7884) | Drop the `Dfly2Kv` ensure; add `rows == w+1` and `accepted <= w` asserts. |
| E7 | new `b4_emb_rows(&self, rows: &[(usize,u32,u32)], dev_emb) -> Result<()>` | One `dspark_handoff` MODE 1 dispatch over `n_rows` with the per-row `(slot, r0, draft index)` from the tick. |
| E8 | `write_draft_ctl` (8171-8257) | Gains `slot: usize`; every write at `slot*SPEC_WORDS` / `slot*64` (D8); anchor/frow/pos0/res/srow/flags stay per call. |
| E9 | `spec_rewind_flush` / `spec_flush_rewind_for` (8116-8153) | Table form: one dispatch, grid.y over the target conv slots, per-res `rewind/keep` from `ctl[s]`; retire all four `ctl[s][3]` after the fence. |
| E10 | `drafter_state` (8326) / `snap_regions` (8331) | Return `None` / refuse when `spec_batch() >= 2`. |
| E11 | `new` batch entry `run_cands_spec_dev(batch, 2)` | `run_cands_spec` with `dev_emb = true` (the handoff path's `plan_batch(batch, 2, true)` at 8012 already does this); the readback stays `cands` + `dids` + `out_q`. |
| E12 | per-round profiling | Reuse `Rec::profile`: record the three phases as tags `b4_draft_s0..3`, `b4_emb`, `b4_verify` under `AUX_PROF=1`, print one table per 50 rounds (the `serve.rs:672-680` `b4.1/b4.0` block already prints slots/round and fwd ms). **R0 deliverable.** |
| E13 | `write_tick` (4141-4190) | Row word 10 (`ROWD = 12`, words 0..9 used) = the descriptor slot index for a batched round, 0 otherwise. It is read at replay time from the BAR tick, so no replay-key change. |

### 4.3 `engine/src/dspark.rs`

| # | Site | Change |
|---|---|---|
| D1 | `SPEC_SLOTS`, `SEL_SLOTS` (129-151) | New consts; slice allocations ×4 (827-831, 955-960, 987-988). |
| D2 | `Draft` (196-260) | `ctl/dtick/otick/sel_ctl/dids/cand_rb/out_q_rb` sized `[SPEC_SLOTS][…]`; R2 adds the 4× scratch of §3.3. |
| D3 | `record` (1239) / `record_dfly2kv` (1403) / `record_dflash2` (1680) | Take `slot: usize`; all `self.ctl.addr`/`self.dtick.addr`/`self.sel_ctl.addr` pushes become `+ slot*stride`; `dids` copy destination `+ slot*DBLOCK*TOPK*4`. No math changes. |
| D4 | `rewind` (1114-1118) | Reads the per-slot table (guard `spec[slot*16 + 3]`); the `seq` filter stays (target slot's own seq). |
| D5 | `kvk/kvv` (1093-1103) + `Draft::load` (881-895) | `kvk(il, s)`, rings ×`spec_batch()`; refuses when VRAM headroom is short of the reserve. |
| D6 | `inject` (1132-1160) | `ring_base[QSA_RUNS]` push + per-row `res` selection; 10 dispatches for a 4-slot committed tick instead of 40. |
| D7 | `slot_confs` / `sampled_pairs` | Per-slot `out_q` base `slot*(7*32+8)`; unchanged logic. |
| D8 | `Draft::load` tick allocs (827-832, 955-960) | `dtick`/`otick` from `TICK_WORDS` (26,640 words = 106.6 KB each) to 64 words: the drafter reads only 0..15 and 32..59 (`write_draft_ctl` writes `dt[0..3]`, `dt[8..15]`, `otick[0/2]`; `dfly2kv_attn/merge` read the `sub(32,12)`/`sub(48,12)` indirect blocks). Grep every `dtick.sub(`/`otick` index first and assert the bound at boot. Removes 4 × 106 KB of BAR writes per round. |

### 4.4 Shaders

| Shader | Why | R1 | R2 |
|---|---|---|---|
| `conv_rewind.comp` | per-slot guard table | ✔ | ✔ |
| `dspark_handoff.comp` | MODE 1 over `QSA_RUNS` runs (`:108-117`) | ✔ | ✔ |
| `dspark_nrq.comp` | `ring_base[4]` for DFlash-2 injection | ✔ | ✔ |
| `dfly2kv_prep/qk/rel/attn/merge/corr/mtp/sample`, `dspark_nr/attn/merge`, `dflash2_conv/select` | `s = row >> 3` selecting `ctl[s]`/`desc[s]` bases | – | ✔ |
| `topk.comp` | already `NOUT`-row; only the Stage-C grid changes | – | ✔ |

---

## 5. Invariants (each one is a test)

1. `Σ (1 + W_i) ≤ b4_rows()`; `W_i ≤ 7`; never 9..15 or 17..32 (clamped at boot).
2. Per-run verify width `≤ 8` (`conv.comp:157-161` writes rows `3 + j`, `j < ns ≤ 8`, into an 11-row history;
   the QSA run bitmap covers 8 rows) and `run_count ≤ QSA_RUNS = 4`; rows grouped by `res`, ascending in
   position inside a run. `d.taps` itself is `[plane][NMAX=2048][D]`, so it is not the binding limit — the
   history and the union bitmap are.
3. `keep = accepted + 1` is a **per-run** row, never `row0 + accepted + 1` (L-091 R1).
4. `frow = row0 + accepted` is an **absolute verify row** for the slot that owns it; a plain tick stamps only
   the slot whose last row is in the final microbatch (`b4_plain_frow`).
5. Every verify row's `(res, pos, r0, nseq, slot)` is host-written **before** the submit; token ids/embeddings
   are device-written by h1 from `ctl[s].anchor` / `dids[s]`. No host read of a draft between submit and fence.
6. `spec_prefill(spec, n)` is false for every `spec == 2` pass with `n < gemm_min()` — no prefill arm on a
   decode-shaped verify.
7. Per-slot BAR state is stable across a whole submit; nothing writes a `ctl` word after `submit` and before the
   fence (that is the bug class the 4-submit design was hiding by accident).
8. A pending per-slot rewind survives until a CB consumes its guard; `spec_off`/detach never clears it without
   a dispatch.
9. At most one barrier (`drain_seal`) per tick; per-round seals ride the next submit.
10. `drafter_state()`/snapshots are `None` while `spec_batch() >= 2`.
11. DFlash-2: a ring set belongs to exactly one sequence; a draft reads only `key < pos0` of its own set.
12. At `B ≤ 8`, each slot's stream equals its solo W=1 stream byte-for-byte.

---

## 6. Expected throughput, with the decision numbers

`round = t(Σ(1+W_i)) + draft_batch + seal/host(≈0.3 ms)`; `agg = 4·A/round`.

DFly2-KV IQ4 (p₁ = 0.60, A(W=1) = 1.60); DFlash-2 (p₁ = 0.75, A = 1.75):

| Scenario | t(n) | draft | round | DFly2 | DFlash-2 |
|---|---:|---:|---:|---:|---:|
| Today | (n≈18, prefill) | 4×4 ms + 4 seals | 69 | 87 | n/a (not wired) |
| A+B, worst Δt=9 | 38.7 | 2.5 | 41.5 | **154** (+14 %) | **169** (+25 %) |
| **A+B, Δt=7 (default model)** | 36.7 | 2.5 | 39.5 | **162** (+20 %) | **177** (+31 %) |
| A+B+C (32-row draft) | 36.7 | 1.1 | 38.1 | **168** (+25 %) | **184** (+36 %) |
| A+B+C+O2 (verify −2.5) | 34.2 | 1.1 | 35.6 | **180** (+33 %) | **197** (+46 %) |
| A..D, B=16, W=3 | 38.0 | 1.4 | 39.7 | **204** (+51 %) | **265** (+97 %) |

Every DFly2-KV number uses A=1.6, i.e. W=1 for all four slots. Bigger W for DFly2-KV is *not* the lever: A
saturates at ~2.1 (no round in L-088 accepted 4+ drafts) while t(n) grows 1.0 ms/row; W=3 only pays in phase D
and only for DFlash-2.

At the kernel floor (`A·t(4)/t(n)` with perfect kernels, t(8)=20.3): 4×1.6/0.0203 = 315 tok/s — the ceiling is
2.3× the current plain rate, not 5×. Speculation on this machine is a 1.2-2× lever, and that is a *bandwidth*
statement, not a tuning one.

---

## 7. Milestones and gates

**M0 / R0 — calibrate (no code).** Instrument `batched_round` (E12) and run the exact Gate C table plus:
`CHERRY_SPEC_B4=1 CHERRY_ADAPTIVE_W=0 --draft-max 1 CHERRY_SERVE_TIME=1`, 4 × 128 tokens, T=0.0 and T=0.7.
Report per round: `slots`, `rows`, `draft_sum_ms`, `verify_ms`, `seal_ms`, `host_ms`, and the accepted/round
histogram. **Decision numbers:** (a) Δt = t(8) − 29.7, (b) the four-fence cost, (c) whether Gate C's ΣW really
reached ~18 rows (it decides whether RC1 or RC2 dominates). Abort the phase-B order if Δt > 9 ms.

**M1 — one submission (R1, no shaders).** E3/E4/E8/E9/E11, D1-D3, S1-S6, E5(seals), D4, `conv_rewind`
table, `dspark_handoff` MODE 1 multi-run, all four allocator invariants. Gate: per-row bit-identity of 4 batched
rounds vs 4 solo rounds (`spec-check`-style, widths 0/1/2/3, prompts 300/2100/10000); 4/4 coherent; aggregate
> 134.8 with `--draft-max 1`.

**M2 — allocator on (B).** S2/S3/S4, `CHERRY_B4_ROWS=8` default under the flag, `W=0` ride-along. Gate: the
Gate C table again, plus a 2-slot `B=8` (W=3) lane.

**M3 — 32-row draft (R2).** D2 scratch, the 12 shaders' `s = row>>3`, Stage-C-by-depth, 4-row head + `topk`.
Gate: per-row `dids`/`cand`/`out_q` equality against the R1 build (bit-exact claim), then tok/s.

**M4 — DFlash-2.** D5-D7, E6/E10, `dspark_nrq` ring table. Gate: rings 4/4 non-aliasing (each slot's draft
stream equals its solo stream), VRAM peak < 16,368 MiB with the 384 MiB reserve, 4/4 coherent.

**M5 — phase D kernels** (only if B=16 is wanted): O2 → O1 → O3, each with its own `spec-check` + ABBA.

**Rollback:** `CHERRY_SPEC_B4=0` must restore today's byte-identical solo path at every milestone; the flag is
the only switch, and `spec_prefill(spec, n)` must keep `B4=0` output byte-identical for all n.

---

## 8. Red-team checklist

**Structure / fences**
1. No BAR write to any per-slot ctl/dtick/sel block between `submit_many` and the fence. (Grep the round for
   `ctl.write`, `tick.write`, `sel.write`.)
2. `dcache` key includes `(w, slot, dev, prof/emu, arms, replay bits)` — a stale 8-row CB replaying with a
   different slot's pointers is silent corruption. `spec_round_begin`'s `(0,1)/(w,1)` precedent (`:8026`).
3. `submit_many` failure path: a partially submitted CB list must retire nothing and keep `pending_seal`
   pending (the `spec_round_begin:8058-8070` peek-then-take pattern).
4. The fence waits once; `gpu::wait`'s 500 ms timeout must abort the round and detach, never read stale
   readbacks.

**Rows / numerics**
5. `n ≤ 8` keeps dot4, `mmv7 nb≤8`, the QSA chain, dedup and conv mode 2 — assert the chosen `K` arms, do not
   trust the row budget alone (a bug in `b4_alloc` must fail the assert, not silently select `nb=16`).
6. `spec_prefill(spec, n)` is `n`-gated at every one of the six call sites (E2). Grep for `spec_prefill(`.
7. Row grouping: each run contiguous and ascending; `run_count ≤ 4`; `maxrun ≤ 8`; a slot with `W=0` still has
   `ns = 1` and `keep = 1`.
8. `frow`/`keep`/`srow` are per slot and per run (invariants 3/4) — re-run the L-091 unit tests, and add
   `row0 ∈ {0,1,2,3,4,5,6,7}` (a W=0 slot makes subsequent offsets 1-aligned, not 8-aligned).
9. H1's row mapping: `row == r0 ? anchor : dids[s][(row-r0-1)*32]`; a `W=0` slot must have no draft row.
10. `dids` read index: DFly2-KV row `e = slot-1` (L-086 part 5), DFlash-2 `e+1` — per slot, unchanged.
11. Sampled rounds: `q` must come from the same (slot, depth) as the draft (`slot_confs`/`sampled_pairs`
    bases D7). T=0.7 Gate C is the only arm that exercises it.

**Rewind / seal**
12. Partial round at slot with `row0 > 0`: `conv_hist[(res, keep..keep+2)]` equals the solo fixture; `keep+2 ≤ 10`.
13. A pending rewind is consumed by the slot's *own* next CB (draft or plain tick), never by a sibling's.
14. Seals: one `drain_seal` per tick; `pending_seal` is emptied on detach/shutdown; a failed seal retries.
15. KVarN straddle: per slot `seal_grid(pos0) == seal_grid(pos0 + W_i)`; a straddling slot drops to `W_i = 0`
    or out of the round (never silently).
16. `spec_rows_cap` is consulted per slot *after* the allocator (the allocator may hand a slot 3 rows at a
    position that only allows 1).

**Lifecycle**
17. Job end mid-round, stop token at index `k < accepted`, `max_tokens` reached inside the accepted prefix,
    client disconnect: the per-slot commit path must emit ≤ accepted and detach cleanly (existing code, but the
    batched loop now runs it for 4 jobs in one pass — the `cont`/`done` flags are per slot).
18. A slot evicted/parked between rounds (`res` changed): the BAR table entry is stale; check
    `kv.seq(seq).res == Some(sp.res)` before the submit (already at `serve.rs:654`), and drop, do not draft.
19. Prompt < 64 tokens or a non-resident slot: cannot contribute a row; the round runs with the rest.
20. `--ram-kv`: the verify is unchanged (host pool), but 4 × 32-row QSA rings must stay within `PART_BYTES`
    (`plan_batch:6700` gate) — assert, do not assume.
21. `cands_ok` (grammar/logprobs) slots must not enter the batch at all (`serve.rs:1094`); a slot with
    `n_probs > 0` needs the full logits row, not top-32.
22. VRAM: 4 slots + DFlash-2 rings + R2 scratch, measured under `CHERRY_RESERVE_MIB=384`; the peak must stay
    under 16,368 MiB with the live 262k pool (Gate C peak was 15,933).

**Physics (do not paper over)**
23. `b4_alloc` must never produce a row count in 9..15 (assert in the function, not the caller).
24. The acceptance EMA must not be able to *raise* W above `--draft-max` or above the per-slot caps.
25. If `Δt measured > 9 ms`, cap `B = 8` and ship M1+M2 only; do not chase B=16 on kernel work that the
    roofline says is worth ≤ 8 ms.

---

## 9. Why "overlap draft with verify" is not available (and what is)

The next round's drafts need this round's `frow` (a verify row) and `sel_row` (written by the verify), so they
cannot start before the verify completes. The alternative — draft next round's tokens from the verify's *last*
row assuming full acceptance, then discard the draft when acceptance was partial — throws away
`1 − P(full accept)` of the draft (40 % at W=1, ~90 % at W=3 for DFly2-KV) to save one fence (≤ 2.5 ms), and
nothing in the code does it today. What the single-CB round gives instead is the important half: the draft and
the verify never leave the GPU idle between them, and there is exactly one host round trip per round (the
readback) instead of nine. It is the pattern `spec_round_begin` already uses for one slot
(`[seal][draft][verify]` + device accept); the batched path just has to inherit it.

---

## 10. Open questions the measurements must answer

1. **Δt = t(8) − t(4)** in the Gate C environment (29.7 ms baseline). Decides 154 vs ~175 tok/s
   (DFly2-KV) and ~169 vs ~192 (DFlash-2) at `B = 8`.
2. **Gate C's real ΣW per round** (287 drafts / 83 slot-rounds suggests ~18 rows [DERIVED] but the counters are
   ambiguous). It decides whether RC1 or RC2 is the dominant defect and therefore the milestone order.
3. **The four-fence cost**: is a solo draft 4 ms of GPU work (L-088 arithmetic) or mostly fence latency? R0's
   per-phase timestamps settle it; it changes R2's expected gain from 1.4 ms to 3 ms.
4. **DFlash-2 rings at 4 slots** fit (87.6 MiB + drafter delta under a 435 MiB margin) — needs one VRAM
   measurement, not an argument.
5. **Whether `n=8` verify is really at 55 % of its byte roofline** in the `--ram-kv` recipe; O2's −2.5 ms is the
   audit's estimate, not this recipe's measurement.
