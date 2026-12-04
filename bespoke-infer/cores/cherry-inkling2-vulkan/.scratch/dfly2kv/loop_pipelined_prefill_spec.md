# 3-Stage Loop-Pipelined Prefill — architecture & feasibility audit

Date: 2026-11-30. Mode: **read-only, zero GPU**. No repo file was edited, no GPU command was run.
Sources (all read in full where relevant):

- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs` (5,668 lines)
- `bespoke-infer/cores/cherry-inkling2-vulkan/src/serve.rs` (1,311 lines)
- `engine/src/model.rs`, `engine/src/kv.rs` (KvCfg/tail/seal), `engine/src/qsa.rs`, `engine/src/dspark.rs`
- shaders: `attn_pf.comp`, `attn2.comp`, `attn3.comp`, `attn_merge.comp`, `kv.glsl`, `kvq.comp`,
  `kv_commit.comp`, `kv_tail.comp`, `conv.comp`, `mix_a/b.comp`, `ctrl*.comp`, `moe_route.comp`,
  `gemm_mmq_v5.comp`, `x_quant.comp`, `qsa_k.comp`, `dspark_mix.comp`
- `engine/LOG.md`, `engine/SPEC.md`, `README.md`, kernel-kb records
  (`2026-11-30_nmax2048-ring-wrap`, `2026-11-30_mmq-v5-moe-tn128`, `2026-11-30_attn-pf-vec4-partial-store`)
- `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-roofline-audit.md`, `…-90pct-prefill-playbook.md`
- the GGUF tensor table, parsed directly from `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`
  (header + tensor offsets; exact per-layer/tensor byte sizes from the offset deltas)

---

## 0. Verdict first (the part that changes the plan)

The 3-stage pipeline is **mathematically sound and implementable**, and a tolerance-0 equivalence with the
current chunked prefill is achievable — but only with the six conditions E1–E6 in §2 (per-slot sealing, QSA
frontier rework, deferred drafter injection, flat tick for merged ops, checkpoint-bounded groups, sparse off).
Those are real work, not polish.

**It is also dominated.** Prefill on this engine is not DRAM-byte-bound; it is dequant/instruction-bound
(§3.1). The only thing row-batching buys is fewer expert-item weight-decodes, and that count depends on
`tokens/expert = rows/16` vs the MoE tile width `TN` (64 by default, 128 under `CHERRY_MOE_TN128=1`). Concretely:

| config (4k prompt) | expert-item passes | vs base C1024 |
|---|---:|---:|
| base chunk 1024, TN64/128 (current measured) | 24,576 | 1.00× |
| **base chunk 2048, TN128** | **12,288** | **2.00× fewer** |
| pipeline 3×1024, TN128 | 18,432 | 1.33× fewer |
| pipeline 3×512, TN64 | 36,864 | 1.50× **more** |

- `chunk=2048` already exists (`NMAX=2048`, `RING=2080`, verified deterministic in the NMAX wave record) and is
  what `serve` already selects when idle. `CHERRY_MOE_TN128=1` is already implemented and **bit-exact vs TN64**
  (verified at 181/1024/2048 rows). This pair is a **config-only experiment** and captures at least as much as
  the pipeline at 4k/16k.
- At deep contexts the same holds: a 2048-row chunk (with attention row sub-groups only where the TDR budget
  requires it) gives 4× fewer expert-item passes than the production 512-row deep chunk; the 3×512 pipeline gives
  1.98×. `3×1024 = 3072` rows is *worse per token* than 2048 with TN128 (192 vs 128 tokens/expert → 2 vs 1 item); as a
  single long chunk it would also force `RING > 3072` and a larger tail ring (the pipeline avoids that by
  committing per stage).
- The pipeline's `K+2` fill/drain and its un-amortised prelude/coda (25 % of layer passes) work against it,
  while the big chunk amortises all 48 visits.

**Recommended order:** (0) quiet-card A/B of `chunk 1024/2048 × TN64/128` (no code); (1) if deep prefill is the
target, “long chunk + attention row sub-groups” (~200–400 lines, §4.2); (2) only if both fail and bit-exact
chunk semantics are truly required, the 3-stage pipeline (§4.3, detailed as requested). The pipeline's detailed
plan is included so this is a decision document, not a rejection.

The hinge is `TN=128`'s latency, which is **unmeasured** (the kernel-kb A/B was contended; one noisy point was
13.20 s vs 9.44 s). §3.6 states exactly what falsifies the whole premise.

---

## 1. The object under audit

`slot_layer()` (engine.rs:818) maps 48 chronological visits to physical layers:

```
visits 0..17   = prelude 0..5 + loop pass 1 over 6..17
visits 18..23  = coda 18..23               (once)
visits 24..35  = loop pass 2 over 6..17
visits 36..47  = loop pass 3 over 6..17
```

The GGUF fixes `loop.start=6, loop.end=18, loop.count=3` (model.rs:87-99). Weight bytes (exact, offset deltas):

| slice | MiB | visits |
|---|---:|---|
| prelude 0..5 | 2,444.74 | 6 |
| loop 6..17 | 5,449.13 | 36 (75 %) |
| coda 18..23 | 2,665.53 | 6 |
| head `output.weight` | 303.67 | once per prompt (1 logit row) |

Every KV/conv slot is **per visit**, not per physical layer: 8 full-attention slots (physical full layers are
5, 11, 17, 23 → visits layer5/prelude, layer11×3, layer17×3, layer23/coda = 8) and 40 SWA rings; `Visit.conv`
is a separate 48-entry conv-state space (`conv_state()`, engine.rs:2127). Two chunks in different loop passes
therefore never share a KV slot, a tail ring, a QSA indexer slot or a conv state. That is the structural reason
the pipeline can exist at all.

**Steady state.** With chunks `c` (pass 3), `c+1` (pass 2), `c+2` (pass 1), column `L` runs the three visits at
physical layer L: `slot 36+L`, `slot 24+L`, `slot 6+L`. All three read the *same* weight tensors — the layer's
`attn_q/rel/gate/sink/k/v/k_conv_proj/v_conv_proj/o`, `ffn_gate_inp`, `ffn_gate_up_exps`, `ffn_down_exps`, the
loop-control matrices and the norm gains. They differ only in row data, per-visit KV/conv/QSA slots, and the
per-visit tick.

---

## 2. Exact-equivalence proof (per dependency)

Claim under test: *for the same chunk size C, the pipeline's per-token result is bit-identical (tolerance 0) to
the current sequential chunked prefill, when conditions E1–E6 below hold.*

**Conditions for tolerance 0 (referenced below as E1–E6).**

- **E1** seal each KVarN full slot to its own chunk end after the cycle that committed it (new `seal_slots`).
- **E2** skip the per-batch QSA arming guard and the per-batch frontier advance; set `qsa_frontier` at each coda.
- **E3** buffer a chunk's 3+1 taps in `d.taps` at its row slot and run `inject` once at its coda (or forbid spec).
- **E4** use a flat tick (`w[0]=N`, rows unused) for merged ops, and a per-stage tick with `base = chunk start`,
  `r0 = 0`, `n = C` for attention/conv/QSA/commit; `part` and `bkv` are stage-local.
- **E5** a group ends at a checkpoint and is drained before the state copy; no checkpoint inside a group.
- **E6** `CHERRY_SPARSE` refused for groups (its metadata update is per batch/position).

The proof is by “same op, same operands, same order”. The engine already guarantees row invariance for all
prefill kernels: every reduction is over K (row-local); `split_k(t.rows(), t.k())` depends on tensor shape only
(engine.rs:805); MoE items are grouped per (expert, ≤TN tokens) and each pair is computed once, with the
top-k combine order fixed by rank; `attn_chunk(n, maxkeys, min)` depends on the row count `n` (which is the same
C per stage as in sequential chunking) and on the stage's position end. No kernel in the merged path reads
`row_pos` except attention/conv/QSA/commit, all of which are dispatched per stage with a stage tick.

### 2.1 Shared state inventory and scope

| state | scope | writer | reader | cross-chunk? |
|---|---|---|---|---|
| full K/V pool + page table | (res, full slot, pos) | `kv_commit` (block fmts) / `kvarn_seal` (KVarN) | attention | **yes, and required** |
| SWA rings (40) | (res, slot, pos mod RING) | `kv_commit` | attention | **yes, and required** |
| KVarN f16 tail | (res, tslot, tail_idx(pos)) | `kv_tail` | attention, `kvarn_seal` | **yes, and required** |
| `sealed[res][slot]` | (res, full slot) | host (`seal_upto_record`) | attention | yes (frontier) |
| conv K/V state + post convs | (visit, res) → `[3][CONV_C]` | `conv` mode 1/2 | `conv` mode 0/2 | yes (per visit) |
| residual blocks `b[0..4]` | per row | conv/mix | mix, final | no (row-local) |
| `b.x`, `pre_out`, `bank_b12`, `bank_out` | per row | visit ops / pass boundary | mix | no (row-local) |
| depth-mix partials `mixp`, `msgs`, `inp/nrm/mx/xn` | per row | mix/ctrl | next op | no (row-local) |
| ctrl scratch `ctl[0..2]` | per row (and 3 controls) | ctrl | ctrl_down/post | no |
| QSA `qi/kc/kt/sel/kps` | (slot, block/pos); qi/sel per row | `qsa_k/qsa_q/qsa_sel` | same | **yes, per slot stream** |
| `qsa_frontier[res]`, `qsa_disarmed[res]` | per resident seq | host | arming | host guard only |
| drafter `d.taps`, `d.kv/rings`, `d.ctl` | per row / per drafter position | `tap_cap`, `inject` | `inject`, draft | **yes, in position order** |
| router ids/rw, gu/act/dn, xq, gsplit, part, hg/logits | per batch | various | same batch | no |
| `bkv` batch planes | per batch | `kvq` | attention (keys ≥ base) | within the batch |

### 2.2 Causal K/V (full pool + SWA rings + KVarN tail)

**Full pool.** For slot `i` (a fixed visit), chunk `k` writes positions `[p_k, p_k+C)` and later reads only
positions `< p_k` from the pool (positions `≥ p_k` are served from `bkv`, `attn_pf.comp:184-185`,
`attn3.comp:101-103`). In the pipeline, `p_k` values for a slot are strictly increasing one chunk per loop
cycle; the write of chunk `k` happened in cycle `k`’s column for that layer, and the read by chunk `k+1` happens
in cycle `k+1` — 12 columns later, after the write’s command buffer completed. **Order safe, values identical**
(`kv_commit` copies the same `bkv` bytes by `pos`; the pool cell for a position is written once and never
rewritten inside a group).

**SWA rings.** Per slot, ring cell = `pos mod RING`, `RING = 2080` (engine.rs:349). One chunk per slot per
cycle; chunk `k`'s attention reads `[p_k - 1024, p_k)` and writes `[p_k, p_k + C)`. The live span that must not
alias is `1024 + C`; for `C ≤ 1024` that is `≤ 2048 < 2080`. The existing no-barrier gate
`kind == 0 || k.n + 1024 <= RING` therefore remains exactly as today (per-stage `n = C`), and the next chunk's
read of the previous chunk's cells is safe — as it already is in sequential chunking. **Order and bytes
identical.**

**KVarN tail + seal frontier.** This is the one dependency that is *not* automatically exact. The tail ring is
per (res, tslot) with `tail_cap = 2688` (tail 2304 + 128 pinned + padding; `KvCfg::tail_cap`,
`KvCfg::from_env`). Attention reads keys `< sealed` from the pool, `[sealed, base)` from the tail, `≥ base` from
`bkv`. The `sealed` frontier is a host buffer, advanced by `seal_after(batch)` after every committed batch
(engine.rs:4358) to `(committed − seal_lag)/128*128` per KVarN slot.

Sequential semantics for a slot: chunk `k` commits; the batch ends; the slot is sealed to `p_{k+1}`; chunk
`k+1` reads positions `< p_{k+1}` with that frontier. In a single-column-per-cycle pipeline, the **only** later
reader of slot `i` is the next cycle's visit, so the pipeline must seal slot `i` to `p_{k+1}` after the cycle in
which chunk `k+1` commits it, i.e. **per slot, per cycle** (E1). Then the frontier seen by every read is exactly
the sequential one, and because no other write touches that slot between the commit and the seal, the seal
sources (tail cells `[prev_frontier, hi)`) are the same bytes. Capacity: the seal needs `C + seal_lag + 127 ≤
tail_cap − 128`, i.e. `C ≤ 2177` (C=512: 895, C=1024: 1407 — both fine; this is the existing invariant
“`tail_cap-128 ≥ 127 + NMAX + 256`” at NMAX 2048).

Do **not** call the existing `seal_after(batch)` on a cycle batch: it seals all 8 slots to the batch's maximum
row, which (a) advances slots whose visits this cycle did not run, (b) can read stale tail cells and write stale
data into the pool, and (c) breaks the sequential frontier. This is a *correctness* issue, not a quality one.
Deferring the seal to the end of the whole pipeline is also wrong at C=1024: the pass-1 slot advances
`2C = 2048` positions before chunk `k`'s rows are sealed, and `2048 + 256 + 127 > 2560 = ring_cap` once the
next chunk’s commits land — `seal_upto_record` would either read overwritten cells or bail
(“ring window … cannot cover the gap”). **Blocker unless E1 is implemented.**

### 2.3 Depth-mix history bank (`h_0..h_5`)

The bank is not a cross-row structure. `Mix.states` is a pointer list (up to 6) of `[NMAX][D]` buffers; `mix_a`
indexes each state by the row (`mix_a.comp:15-22`, `mix_b.comp:51` writes `dst + qi*ostride + r*D`). The states a
`Mix` reads are up to 6 drawn from `{b[0..4], b.x}` (the loop-message mix reads the two bank buffers); `pre_out` is
never a mix state — it is copied into `b.x` at the start of passes 2/3. In a batched column every stage's rows live
in a disjoint row range of the same buffers, so each row reads **its own** state slice. There is no broadcast and
no cross-row read. The per-chunk banks (`bank_b12`, `bank_out`) and `pre_out` are likewise row slices; the
pass-boundary saves (`record_into` before passes 2/3, engine.rs:3885-3910) become row-sliced copies at the
cycle boundary for the stage that is transitioning. **Exact by construction; no extra buffers, no copies of
cross-row state.**

The four `b[j]` block-start copies (`ip % 6 == 0`) are row-wise and the same `ip` applies to all three stages, so
one batched copy over the active row run is correct for every stage (each row gets its own `b.x`).

### 2.4 Short conv (`conv` + dynamic taps; `mix_a_conv`)

`conv` state is addressed `(visit.conv, res)` (`conv_state()`, engine.rs:2127), i.e. per visit, and advanced in
row order; the stage tick supplies `r0 = 0`, `nseq = C`, so `i = r` and `past()` reads the previous chunk's
state exactly as in sequential chunking (`conv.comp:33-66`). Only one chunk per visit writes per cycle → single
writer, ascending positions. The **dynamic taps** (`kdyn/vdyn`) are per-row projections and per-row conv inputs.

`mix_a_conv` is decode-only (`fuse` requires `!k.pf() && k.n <= 8` and a spec-1/runs1 shape, engine.rs:2555-2560),
so it never participates in a prefill pipeline. If someone tried to enable it for pipelined prefill stages it
would be a silent semantic change (the fusion is bit-identical only on its verified shapes); keep it gated off.

### 2.5 Loop controls (`ctrl`)

Control weights are per physical layer and identical across passes; the control scratch `ctl[0..2]`, `cg`,
`cgate`, `cgain`, `cforget`, `msgs`, `nrm` are row-indexed. Passes 2 and 3 differ only in their `cur`/`msg`
pointers and bank rows. A pipeline may run the controls per stage (recommended) or batch the contiguous pass-2+3
run; both are row-local. `ctrl_down_ks8`/`ctrl_post_w4` have fixed reduction orders (`cgate` slice sum in
ascending order) independent of the batch composition (engine.rs:3350-3400). Exact.

One nuance: `control_stages` groups the three attention controls only for `k.n <= CTL_GROUP_ROWS = 64`
(engine.rs:3277). At C ≥ 512 it already runs them one by one; a pipeline does not change that.

### 2.6 QSA indexer

The append (`qsa_k`, engine.rs:2695-2740) runs per full-attention visit with the stage tick; it writes
completed 4-token blocks from the visit's own `nrm[1]` rows, reads the slot's old `kt` tail, and `KT` appends the
last 16 rows of the run. Because a slot is visited once per cycle and chunks are position-ascending per slot,
the block stream and the `kt` tail are byte-identical to sequential chunking. `qsa_k`’s prefill shape
(`b = pos0/4 + wy*2 + t>>7`) has no `n ≤ 116` limit; a 2048-row visit is fine (and is already exercised at
NMAX 2048).

The **host guard** must change (E2): `plan_batch` arms QSA only when every run starts at `qsa_frontier[res]`
and advances the frontier to the batch's last position after a batch (`run_cb`, engine.rs:4172-4188). A cycle
batch contains three different chunks of one sequence, so it is neither “starting at the frontier” nor a
completed pass. Set `frontier = chunk_end` only when that chunk's coda completes (the sequential value), skip
the arming guard for pipeline batches, and never set `qsa_disarmed` from them. The `sel/qi/kps` decode-side
buffers are not used during prefill.

### 2.7 DFlash-2 taps

`tap_slots` for DFlash-2 are slots **5, 29, 47** (`dspark.rs:152-167`; logical visits 5/23/41), i.e. the
pre-visit residual at layer 5 of the prelude, layer 11 of pass 2, layer 17 of pass 3, plus plane 3 = the
final-norm `b.hn` at the coda. In the pipeline these four captures happen in **four different batches**. The
current `inject` (`dspark.rs:612-690`) consumes `n` tap rows per batch and advances the drafter's context KV in
position order, and `run_cb` records it at the end of every spec-1 batch. That is incompatible with 3-stage
batch boundaries: chunk `c+1`’s plane-0 tap exists before chunk `c`’s plane-1/2 taps, and the taps buffer rows
would be overwritten.

Two ways out:

- **E3a (recommended if spec must stay on):** capture a stage's three planes at its own row slot inside the
  existing `d.taps` (`[plane][row][D]`, plane stride `NMAX*D`; `dspark_mix.comp:49-53` takes `taps`, `taprows`
  and a row index, so passing `taps + slot*C*D*4` with `taprows = NMAX` addresses the slot's rows exactly).
  Then run `inject` once at that chunk's coda, with the chunk's tick and the shifted tap base. Chunk order at
  codas is position order, so the drafter's context is byte-identical to sequential. Requires NMAX ≥ 3C
  (C=512 with NMAX 2048: 1536 ✓; C=1024 needs NMAX 3072 ✓) and `spec_note_pass`/`ddlen` must advance per
  injected chunk, not per cycle batch.
- **E3b (simplest):** forbid `spec != 0` for a pipelined group. That is a product regression: `serve` attaches
  the drafter before the first prefill chunk precisely so a fresh sequence can speculate on its first turn
  (`serve.rs:400-440`), and after a plain prefill there is no way to rebuild the drafter's context without
  re-running the prompt. Do not pick this without an owner decision.

Until E3 is implemented, any pipeline branch must hard-error under `spec.is_some()`, not silently skip taps.

### 2.8 Checkpoints, turn starts, and the group boundary

`serve` cuts chunks at `prev_turn_start`/`turn_start` (`serve.rs:552-570`) so the ring/conv/QSA state can be
snapshotted after that chunk. The pipeline advances every visit's ring/conv to the **newest** chunk; a checkpoint
at an intermediate chunk's end is therefore not recoverable once later chunks have run. Consequence (E5): a
group must end at the checkpoint (the checkpoint chunk must be the group's last chunk), groups are drained
before the state copy, and no checkpoint may sit strictly inside a group. This is compatible with the current
chunker (chunks already end at checkpoints), but it caps the effective K per group.

The prelude output, banks, conv state, QSA frontier and `sealed` at the group end are then exactly the sequential
state at that position, because every visit's stream ended at the group's last chunk.

### 2.9 Row-locality lemma (why merged rows cannot interact)

For a stage occupying rows `[sC, (s+1)C)`, every kernel in its visit reads and writes only those rows:

- `mix`, `rmsnorm`, `ctrl*`, `router`, `situ`, `qkvr`, `x_quant`, all GEMMs: index by the workgroup's row;
- `conv`: `x[r0 + j]` for `j = i-k ≥ 0`, i.e. rows of the same run, and its per-visit `state`;
- attention: `bkv` rows `r0 + (key - base)` with `key < pos ≤ stage end`, i.e. `< C` stage-local rows;
- `kvq`, `kv_commit`, `kv_tail`: row `r` of the stage tick only;
- `qsa_k`: rows of the tick's run;
- `gather`: rows listed in the tick's `outs`.

No kernel takes a cross-row reduction, a shared broadcast along rows, or a row-count-dependent reduction order
(`split_k` is shape-only; `attn_chunk` uses the stage `n=C`; MoE item width depends on the item's own count).
Therefore a merged dispatch over a contiguous run of stage rows is a pure concatenation of independent row
computations, and reordering/merging rows cannot change any row's bits — provided the per-stage pointers and
ticks are correct (E4).

### 2.10 What is *not* exact, and the size of the error

If any of E1–E6 is skipped, the pipeline still computes a plausible prefill but is no longer tolerance-0 vs
sequential:

| skipped condition | deviation |
|---|---|
| E1 per-slot seal | reads sealed-pool keys where sequential reads f16 tail (or worse, stale tail cells → corruption). KVarN recipe deep KL is `1.18e-3`, so this alone is ~1e-3 KL class, **not** <1e-5. |
| E2 QSA frontier | host may disarm/arm wrongly; indexer stream can silently skip → decode quality loss with no logit symptom in prefill. |
| E3 taps | drafter context diverges from the target; spec acceptance collapses or, worse, wrong accepted tokens (spec-check gate). |
| E5 checkpoint mid-group | saved prefix ring/conv state is from a later position → every later turn on that prefix is wrong (the L-019a bug class). |
| E6 sparse metadata (`CHERRY_SPARSE`) | `sparse_meta_after` per batch uses the batch's max position; must be disabled for groups. Sparse is off in the deployed recipe; gate it off. |
| `mix_a_conv` enabled for stages | silently changes numerics; keep `!pf` gate. |
| `part`/`bkv` address changes | values identical; only addresses differ (the shader contract is `cap`-relative). Bit-exactness survives. |

Batching rows does **not** by itself change any per-token reduction order: `split_k` is shape-only, the MoE item
split changes only which lane holds which pair, and attention chunking uses the stage `n = C`, exactly as
sequential. So with E1–E6 the byte-level claim is defensible.

---

## 3. Budgets

### 3.1 Is prefill weight-bound? No.

Measured: 4,096 tokens in 2.56 s (1,600 tok/s), 16,384 in 11.06 s (1,481 tok/s) at chunk 1024 (`README.md`).
Exact weight traffic for the current sequential chunk-1024 run at 4k: **83.82 GiB** (`§3.3`). At the measured
507 GB/s streaming ceiling that is **177.5 ms**, i.e. **6.9 % of the 2.56 s wall**. The roofline audit’s
arithmetic-intensity figure is 374 FLOP/B (8.2× compute-bound). The isolated `attn_pf` inventory is 138 ms at 4k
and 1,464 ms at 16k (5.4 % / 13.2 % of wall; kernel-kb vec4 record). The remaining ~80 % is dense/MoE GEMM
issue and dequant.

Therefore “DRAM weight-read reduction” is the wrong success metric for this feature. The metric that moves is
**expert-item weight-decode passes** (gate_up is explicitly IQ-decode-bound: `engine.rs:257-260`), plus small
dense-GEMM occupancy effects. A 2× reduction of expert-item passes is worth roughly 10–20 % wall, not 2×.

### 3.2 Exact tokens-per-expert and tile utilisation

Uniform-routing model (the router is load-balanced; measured per-expert skew is second-order):
`t_e = 8N/128 = N/16`; expert-item passes per layer-visit `= 128·ceil(t_e/TN)`.

| rows in the dispatch N | t_e | TN=64 items | TN=128 items |
|---:|---:|---:|---:|
| 512 | 32 | 1 (50 % slot use) | 1 (25 %) |
| 1024 | 64 | 1 (100 %) | 1 (50 %) |
| 1536 (3×512) | 96 | 2 (75 %) | 1 (75 %) |
| 2048 | 128 | 2 (100 %) | **1 (100 %)** |
| 3072 (3×1024) | 192 | 3 (100 %) | 2 (75 %) |

Two immediate consequences:

1. With TN64, batching 512-row chunks helps (32 → 96 tokens/expert); batching 1024-row chunks does **not**
   (64 is already a perfect TN64 tile; 3072 → 3 items for 3 chunks is exactly neutral). The pipeline therefore
   has **no TN64 premise at chunk ≥ 1024**.
2. TN128 makes 2048 rows the sweet spot. 3072 rows is *worse* per token than 2048 (2 items/3072 = 1 per 1536 vs
   1 per 2048). A raw 3072-row chunk would additionally need `RING > 3072` and a larger tail ring; the pipeline
   avoids that by committing per stage at `n = 1024`, which is one of its few genuine structural advantages — but
   it buys nothing on item passes.

### 3.3 Exact per-prompt weight traffic and item passes

Exact per-tensor bytes from the GGUF offset table; the dense part is the layer minus `ffn_gate_up_exps`/`ffn_down_exps`;
the MoE part is `Σ_experts ceil(N/16/TN) · expert_bytes`. Head excluded (one logit row per prompt).
DRAM ms is at 507 GB/s (shown only to demonstrate it is not the constraint).

**4,096 tokens**

| config | K | dense GiB | MoE GiB | total GiB | @507 | visits | expert-item passes |
|---|---:|---:|---:|---:|---:|---:|---:|
| base C1024 TN64/128 | 4 | 6.38 | 77.44 | 83.82 | 177.5 ms | 192 | 24,576 |
| base C2048 TN64 | 2 | 3.19 | 77.44 | 80.63 | 170.8 ms | 96 | 24,576 |
| **base C2048 TN128** | 2 | 3.19 | 38.72 | **41.91** | 88.8 ms | 96 | **12,288** |
| pipe3 C1024 TN64 | 4 | 3.76 | 77.44 | 81.20 | 172.0 ms | 120 | 24,576 |
| pipe3 C1024 TN128 | 4 | 3.76 | 57.90 | 61.66 | 130.6 ms | 120 | 18,432 |
| pipe3 C512 TN64 | 8 | 6.64 | 115.80 | 122.45 | 259.3 ms | 216 | 36,864 |
| pipe3 C512 TN128 | 8 | 6.64 | 86.50 | 93.14 | 197.3 ms | 216 | 27,648 |

**16,384 tokens**

| config | K | dense GiB | MoE GiB | total GiB | @507 | visits | expert-item passes |
|---|---:|---:|---:|---:|---:|---:|---:|
| base C1024 TN64/128 | 16 | 25.51 | 309.76 | 335.28 | 710 ms | 768 | 98,304 |
| base C2048 TN64 | 8 | 12.76 | 309.76 | 322.52 | 683 ms | 384 | 98,304 |
| **base C2048 TN128** | 8 | 12.76 | 154.88 | **167.64** | 355 ms | 384 | **49,152** |
| pipe3 C1024 TN128 | 16 | 12.41 | 231.61 | 244.02 | 517 ms | 408 | 73,728 |
| pipe3 C512 TN128 | 32 | 23.94 | 316.68 | 340.62 | 721 ms | 792 | 101,376 |

**65,536 tokens** (deep; production serve caps chunks at 512 from a 32k frontier)

| config | K | total GiB | @507 | visits | expert-item passes |
|---|---:|---:|---:|---:|---:|
| base C512 (TN irrelevant) | 128 | 2682.21 | 5,680 ms | 6,144 | 786,432 |
| base C1024 (serve caps 512 past 32k; per-dispatch product is still under budget) | 64 | 1341.10 | 2,840 ms | 3,072 | 393,216 |
| pipe3 C512 TN128 | 128 | 1330.57 | 2,818 ms | 3,096 | 396,288 |
| base/„long" C2048 TN128 (attention row-split) | 32 | 670.55 | 1,420 ms | 1,536 | **196,608** |

The **total layer-pass count** (“weight streams”, one pass over a layer's tensors per dispatch) for the pipeline
is `12(K+2)` loop + `12K` prelude/coda = `24K+24`, vs `48K` sequential — a 1.6× / 1.78× / 1.88× reduction at
K=4/8/16. That is real, but it is a reduction of ~6 % of wall (§3.1), and it is the *only* place the pipeline's
`K+2` fill/drain appears (prelude and coda are outside the pipeline and are **not** amortised — the pipeline's
75 % loop share is why its best-case stream reduction is 1.6–1.9×, not 3×).

**Fill/drain, exactly.** Column `j = 0..K+1` has `v_j = 1(j<K) + 1(0≤j-1<K) + 1(0≤j-2<K)` active stages
(1,2,3,…,3,2,1). Expert-item passes for the loop are
`Σ_j 128·ceil(v_j·C/16/TN)`; this is what the tables above use (not the crude `(K+2)` approximation). Note that
fill/drain does **not** waste dense/attention FLOPs (they scale with rows); the waste is (a) the fixed
per-dispatch cost at low row counts and (b) the expert-item granularity (a 1-stage column at C=1024 still pays a
full 64-token tile).

### 3.4 Scratch VRAM (exact, code-derived)

`NMAX=2048`, `RING=2080`, `PART_BYTES=256 MiB`, `tail=2304 → tail_cap=2688`, `nres=2`, `--ram-kv` (pool in
host RAM), QSA at `--ctx 262144` (`nblk=65536`), DFlash-2 drafter. Formula-level components ≥ 8 MiB:

| component | NMAX 2048 | NMAX 3072 |
|---|---:|---:|
| `gu` (=`dn`) `np·max(2ff,D)·4` | 144.0 | 216.0 |
| `act` `np·ff·4` | 72.0 | 108.0 |
| `q`+`att` `n·3072·4` | 24.0 | 36.0 |
| `x` (1 plane) + `opre`,`mx`,`xn`,`hn` (4 planes) | 90.0 | 135.0 |
| `inp`,`nrm` (6×) | 108.0 | 162.0 |
| `msgs` 4 planes | 72.0 | 108.0 |
| `ctl` (set0 + 2×64-row sets) | 77.1 | 113.3 |
| `k/v/kpre/vpre` | 32.0 | 48.0 |
| `gte` | 24.0 | 36.0 |
| `mixp` 2× | 8.4 | 12.7 |
| `part` (fixed) | 256.0 | 256.0 |
| `gsplit` | 16.0 | 24.0 |
| `xq` (exact-fit at 3072, see below) | 22.5 | 33.8 |
| `bkv` `NMAX·8·512` | 8.0 | 12.0 |
| `logits`+`logits_dev` (readback+VRAM) | 98.2 | 98.2 |
| `emb`+`b[4]`+`banks`+`pre_out` (8 planes) | 144.0 | 216.0 |
| 40 f16 rings ×2 res (RING 2080) | 650.0 | 650.0 |
| KVarN tail ×2 res ×8 tslots | 168.0 | 168.0 |
| conv (48 visits ×2 res) | 7.3 | 7.3 |
| QSA (weights 22.5 + kc 256.0 + score 16.0 + kps 4.0 + rest) | 301.0 | 301.0 |
| DFlash-2 drafter (346 weights + rings 11.8 + taps 75.5 + tapcat 75.5 + scratch) | 505.3 | 577.3 |
| **total above weights** | **2,834.6** | **3,327.9** |

Weights are 10,863 MiB (`LOG.md:38`); total engine footprint ≈ 13.4–13.9 GiB by this accounting, vs the
README's measured ~12.85 GiB live / 16.37 GiB (the code-derived number is ~4 % conservative; the deployed
config keeps `CHERRY_RESERVE_MIB=384`). **Headroom ≈ 2.2–2.7 GiB at NMAX 2048 (the deployed build reports
~3.5 GiB free).** A NMAX bump costs **+493 MiB**; still fits above the 384 MiB reserve.

Pipeline-specific extra (beyond the NMAX change):

- 3 stage ticks + 1 flat tick: `4·TICK_WORDS·4` ≈ 0.4 MiB (at NMAX 3072).
- Drafter taps: **no new buffer** — use the existing `d.taps[plane][NMAX][D]` at row offset `slot·C` (needs
  `3C ≤ NMAX`; C=512 with NMAX 2048, C=1024 with NMAX 3072).
- `part`: **must be reused sequentially**; at 16k one stage needs 196 MiB (C=512 or C=1024; 245 MiB for a
  single 2048-row dispatch) and three stages would need ~590 MiB > 256 MiB. Reuse is free (attention for the three stages is serialised anyway on one queue), but it
  forces a barrier between `attn_merge` of stage `i` and `attn_pf` of stage `i+1`.
- `bkv`: re-carve the existing allocation into three stage regions (`[stage][K plane][V plane]`, `cap=C`);
  total `3·C·8·(kmax+vmax) = NMAX·8·(…)` at `3C = NMAX`, i.e. zero extra. At C=512 (`3C=1536`) there is
  25 % unused; at C=1024 (`3C=3072`) it is exact.
- `xq`: three hoisted norm regions at `N=3C` need `3·N·72·40` = 13.3 MiB at 1536 and 26.5 MiB at 3072; the
  allocation is 22.5 / 33.8 MiB → fits. The MoE-down `x_quant` at N=3072 is **exactly** the allocation
  (`24576·36·40 = 35,389,440 B`); leave that margin in mind if the allocation formula changes.
- `moe_route` `pitems`: capacity `(4+3(128+NMAX·8/32))` words; worst-case items `128+NMAX·8/32`; at NMAX 2048
  that is exactly 640 items, at 3072 exactly 896. No change needed.
- `split_k`/`gsplit`: prefill merges use `rows = tensor rows`, not `N`, so the split count is unchanged; the
  `gsplit` allocation already scales with NMAX.
- Per-stage `part` grid: `attn_chunk(n=C, maxkeys)` at 16k gives `ck=512,nch=32` (C=512) or `ck=1024,nch=16`
  (C=1024); the actual `part` region is 196 MiB at both C=512 and C=1024, 245 MiB for a single 2048-row
  dispatch — still one region in every case.

### 3.5 Attention TDR budget (why “just use chunk 3072” is worse than it looks)

`attn_chunk` caps the partials by `PART_BYTES`; the practical TDR budget is the per-dispatch row-key product
(`L-022`: proven-clean ≈ 7.3 M; proven-safe ceiling ≈ 50 M for the unsplit scan). With KVarN (production
recipe) the key range is always split, so the per-dispatch product is `rows · ck`:

| rows | 4k keys | 16k | 32k | 65k | 131k |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.26 M | 0.26 M | 0.52 M | 0.92 M | 1.70 M |
| 1024 | 0.52 | 1.05 | 1.84 | 3.41 | 6.82 |
| 2048 | 1.05 | 3.67 | 6.82 | **13.63** | **27.26** |

So a 2048-row chunk is 2× under the proven budget at 16k and ~1.4× under at 24k; past ~32k it needs attention
row sub-groups (1024 rows → 3.41 M at 65k, 6.82 M at 131k at the bottom of the proven-clean band; 512 rows →
0.92/1.70 M gives real margin). A 3072-row chunk is already ~8.7 M at 16k and would also require `RING > 3072`
and a bigger tail ring.

### 3.6 Projection (parametric, [INFERENCE])

Let `D` be the fraction of prefill wall that is **expert-item weight-decode** (the part that scales with item
passes), and `r` the item-pass reduction. Then `speedup = 1 / (1 − D(1 − 1/r))`.

Calibration anchors: attention is 5.4 % of wall at 4k and 13.2 % at 16k (isolated inventory). Linear part is
94.6 % / 86.8 %. MoE is 69.2 % of linear FLOPs; gate_up alone is 46.1 % of linear FLOPs and is the IQ-decode-bound
kernel. Plausible `D` = 0.25–0.35 at 4k, 0.22–0.32 at 16k (the down projection is FMA-bound with `wskip` and does
not scale with item count; only gate_up's decode does).

| config | r (item passes) | D=0.25 | D=0.30 | D=0.35 |
|---|---|---|---|---|
| _(4k/16k rows: r vs base C1024; 65k rows: r vs base C512)_ | | | | |
| 4k, base C2048 TN128 | 2.00 | 1.14× | 1.18× | 1.21× |
| 4k, pipe3 C1024 TN128 | 1.33 | 1.06× | 1.08× | 1.09× |
| 4k, pipe3 C512 TN128 | 0.89 | <1 | <1 | <1 |
| 16k, base C2048 TN128 | 2.00 | 1.14× | 1.18× | 1.21× |
| 16k, pipe3 C1024 TN128 | 1.33 | 1.06× | 1.08× | 1.09× |
| 65k, long C2048 TN128 vs C512 | 4.00 | 1.23× | 1.30× | 1.36× |
| 65k, pipe3 C512 TN128 vs C512 | 1.98 | 1.14× | 1.17× | 1.21× |

Projected absolutes (from 1,600 @4k, 1,481 @16k, 648 @107k live):

- base C2048 + TN128: **≈ 1,820–1,940 tok/s @4k**, **≈ 1,690–1,790 @16k**.
- pipe3 C1024 + TN128: ≈ 1,700–1,745 @4k, ≈ 1,570–1,615 @16k (not worth the code).
- deep (107k, baseline 648): long C2048 ≈ 800–880; pipe3 C512 ≈ 740–785.

These are *ceilings under the uniform-routing model*; the real number must be measured. Note also that the
pipeline's extra batch boundaries, per-cycle seal submits, and part serialisation are not in the model and can
eat 1–3 percentage points.

### 3.7 The dominance argument, stated plainly

For every group of consecutive chunks that a pipeline could combine, the same rows can be submitted as **one
long chunk** of `3C` rows, because:

- rows × keys can be kept under the TDR budget by splitting only the attention/merge dispatches into row
  sub-groups (the pipeline splits them at chunk boundaries for exactly the same reason);
- the ring wrap is avoided because a long chunk of 2048 rows is ≤ `RING = 2080` (and the existing no-barrier gate
  becomes the barrier branch at n > 1056, which is already safe);
- the tail window `3C + 256 + 127 ≤ 2560` holds for `3C ≤ 2177`;
- the MoE sees one dispatch of `3C` rows (better than three stage dispatches or `K+2` columns), with no
  fill/drain and with the prelude/coda also at `3C` rows (the pipeline cannot amortise those);
- spec/taps, QSA frontier, seal schedule and checkpoints all stay exactly as they are today.

`3C = 3072` is not needed: with TN128, 2048 rows is the optimal item width and 3072 is strictly worse per token
plus RING/tail growth. Hence the pipeline is dominated by “use the largest long chunk that `NMAX`, `RING`, the
tail window and the TDR budget allow; split attention rows only where the TDR budget demands it”.

---

## 4. Implementation plans

### 4.1 Step 0 — the zero-code experiment that decides everything

On a quiet card (stop `inkling2-bespoke.service`; no co-resident benchmark), same fixtures and `--stride 32`
bit-comparison as the NMAX/TN128 records:

```
BIN=…/target/release/cherry-inkling2-vulkan
ENV="CHERRY_KV='full=kvarn6:kvarn6,kvarn6:kvarn6,kvarn6:kvarn6,kvarn5:kvarn5,kvarn5:kvarn5,kvarn5:kvarn4,kvarn5:kvarn4,kvarn4:kvarn4;swa=f16:f16' CHERRY_MMQ=1 CHERRY_ATTN_PF_F16=1"

# 4 cells x 2 depths (chunk 1024/2048, TN64/128), 3 reps, median
for C in 1024 2048; do for TN in 0 1; do
  env $ENV CHERRY_MOE_TN128=$TN $BIN --model … --qsa … forward ref/short.tokens /tmp/o.bin --chunk $C
done; done
```

Read: (a) wall time/median, (b) `cmp` TN64 vs TN128 output at C=2048 (must be byte-identical — the record says
it is), (c) determinism pairs (`cmp` two runs), (d) `RADV_DEBUG=shaderstats` on the TN128 arm if it is slower
(occupancy/VGPR), (e) the MoE-only microbench (`selftest --filter gemm_mmq`, `bench-mmv`-style shape sweep at
1536/2048 rows).

Also measure the *deployed* binary's actual chunk: `serve` with `NMAX=2048` already picks 2048-row chunks when
idle, so “current 1,600 tok/s” may be a chunk-1024 offline number; log the tick n from the served binary.

Decision rule:
- TN128 at C=2048 is faster by ≥ 8 % → deploy the flag in `configs/shell-cherry-inkling2.toml` (it is absent
  today); do 4.2 only for the deep regime. The pipeline cannot beat either.
- TN128 is neutral/slower → the dequant-amortisation premise is dead for TN64 too at C≥1024; the only remaining
  win is deep C512 (32 tokens/expert); do 4.2 for deep, not the pipeline.

### 4.2 Recommended: long-chunk prefill with attention row sub-groups

Purpose: get the item amortisation of 2048 rows while respecting TDR/tail/ring at any depth. Zero change at
≤32k if the experiment says 2048 rows is safe (it is at 4k/16k: 1.05/3.67 M row-key per dispatch).

Step 1 (no code at all at 4k/16k): `serve` already selects 2048-row chunks when idle (`pf_cap = NMAX`; source —
confirm the deployed binary carries the 2026-11-30 NMAX wave);
`attn_chunk` already splits KVarN keys, so a 2048-row dispatch is 1.05 M / 3.67 M row-key at 4k/16k — 2× under the
proven-clean budget. The only missing piece at 4k/16k is the TN128 flag (and TN64 remains neutral either way).
Do **not** raise `DEEP_PF_FROM=32768` yet: past ~30k a 2048-row dispatch approaches/exceeds the proven budget.

Step 2 (only for >32k): split attention/merge rows, then raise `DEEP_PF_FROM`/drop `DEEP_PF_CHUNK` for the
sub-grouped path (after a TDR soak at 40k/65k/131k).

- `write_tick` gains a sub-tick writer: rows are a slice `[a,b)` of the chunk; the sub-tick carries `n=b-a`,
  each row's true `pos`, `base = chunk_start`, `r0 = 0`, `nseq = b-a`. Crucially, it carries the **chunk-level**
  `(ck,nch)` words (computed from `n=chunk` and `maxkeys=chunk end`), not sub-level ones. Then every sub-group
  splits the key range on exactly the same boundaries as a single chunk-wide dispatch, `attn_pf`'s `grid.z` is
  the same constant for all sub-groups, `attn_merge` uses the same chunk partition, and the result is
  bit-identical to a single `chunk`-row attention dispatch (which is merely row-tiled differently). Early
  sub-groups dispatch a few empty z windows (the split path writes the empty `m=-1e30/l=0` partial for windows
  past their range; merge never reads them) — cheap workgroups, no correctness effect. `pfz` in the replay key
  already encodes `nch`, so the CB stays key-correct.
- `visit()` takes the sub-tick list. `attn_pf`/`attn_merge` are dispatched once per sub-group with all row
  pointers offset by `a` rows (`q`/`r`/`sink`/`att` strides 3072/384/24/3072), `part` reused at its base
  (sized `sub·8·nch·392·4`; at 131k with `sub=512`, `nch=10` that is 64 MiB — one region), and `attn_merge` per
  sub-group. No push-constant growth, no `bkv` change: `nmax` stays NMAX and the batch plane already holds all
  `chunk ≤ NMAX` rows, indexed `0 + (key - chunk_start)`.
- `sub` is the largest of {2048,1024,512,256} with `sub·ck_chunk ≤ 7.3 M` (65k → 512, 131k → 512, 32k → 2048);
  it is part of the replay key like `pfz`. (Non-KVarN recipes: `attn_pf`'s unsplit gate uses the sub-group's
  `khi`, so halve `sub` at ≥16k there; the production recipe is all-KVarN full slots and always splits.)
- `kvq`/`kv_tail` run once at `n = chunk` (unchanged shaders). `kv_commit` runs once at `n = chunk` for rings
  (span 2048 < RING 2080 → no wrap). The existing gate already puts a barrier between attention and commit when
  `n + 1024 > RING`, so the commit cannot clobber ring cells the attention still needs; the next chunk's window
  is the last 1024 cells, which the commit leaves in place.
- `qsa_k` stays one dispatch at `n = chunk` (prefill shape, no 116-row limit).
- Everything else (qkvr, conv, controls, mixes, projections, MoE, o, post convs) stays at `n = chunk` — fewer
  dispatches than the pipeline, one seal, one tap/inject, one QSA frontier advance.
- Numerics: this is a chunk-size change (intra-chunk keys are read from `bkv`, exact f16, instead of the
  pool/tail after a chunk boundary). It is *more* exact than sequential chunking, but it is not bit-identical
  to it; gate on the existing KL harness (`≤ 2.91e-4` at 4k, `≤ 2.56e-4` at 16k) and `spec-check`.
- VRAM: zero at 2048; +493 MiB only if a 3072-row version is ever wanted (don't).

### 4.3 The 3-stage pipeline (as requested) — conditional plan

Only after 4.1/4.2 are measured and rejected *and* the owner needs exact chunked-prefill semantics or many
forced small chunks.

**4.3.1 Data model**

```rust
struct PipeGroup { res: usize, chunk: usize, pos0: u32, k: usize } // k = number of chunks
struct Stage { slot_row: usize /* chunk_index % 3 */, pass: u8, pos0: u32, n: usize, tick: u64 }
```

- Row slot = `chunk_index % 3`, fixed for the chunk's lifetime (no state copies). Active slots are contiguous
  except for the wrap case `{2,0}`; process each maximal contiguous slot run as one merged dispatch (at most two
  runs, one drain column only).
- Three stage ticks + one *flat* tick (`w[0]=N`, rows unused) for merged ops. Merged ops are exactly the ones
  that only read `tick_n`: `x_quant`, dense projections, router, `moe_route`, `gemm_moe`, `situ`, `mix`,
  `ctrl*`, `rmsnorm`, `gather`? (gather/head are coda-only).
- Per-stage ops (stage tick + row-offset pointers): `qkvr`, `qsa_k/qsa_q`, `kvq`, `kv_tail`, `kv_commit`,
  `conv` (K/V dynamic and post convs), attention + merge, and tap copies.
- Add to `Card`: `pipe_ticks: [Slice; 4]`, `pipe_cfg: Cell<Option<(usize /*chunk*/, usize /*bucket*/)>>`,
  `pipe_stage_bkv: [u64; 3]` (carved from `bufs.bkv`).

**4.3.2 Refactor `visit()`**

`visit()` (engine.rs:2525, ~730 lines) becomes a body parameterised by

```rust
struct RowView<'a> { k: &'a K, tick: u64, n: usize, row: usize, /* all b.* addresses shifted by row */ }
```

Every `b.q.addr` becomes `view.q()` etc.; the arithmetic is mechanical (strides: q/att/gte 3072; k/v/kpre/vpre
1024; r 384; sink 24; kdyn/vdyn 32; x/opre/mx/xn/hn/inp/nrm 2304; msgs plane `NMAX*D`; rlog 128; ids 8 u32;
rw 8 f32; gu/dn 8×2304; act 8×1152; b[0..4]/pre_out/banks 2304; bkv `8*(cellK+cellV)`; part 0/own base).
Land this refactor *without* the pipeline first (long-chunk already needs the row view for attention), verified
by replaying the existing shapes byte-identically. This is the highest-regression-risk step; do it as a
pure-refactor commit with `selftest` + `forward --chunk 1024` byte cmp against HEAD.

**4.3.3 Cycle recorder**

`fn record_pipe_cycle(m, group, stages: &[Stage])` for `L in 6..=17`:

1. Per-stage pre: `am` mix over all active rows with `norm = None` (raw), `msg` mix over the contiguous
   pass-2/3 run, controls per stage into `nrm`, `rmsnorm` for the pass-1 run into `nrm`. All row-local.
   Why this is exact: the norm gains (`attn_q/k/v_inp_norm`, `ffn_norm`) are per *physical* layer, identical for
   all three passes; only the gating (`ctrl`) differs, and that is row-local. Pass 1's fused-norm mix is disabled
   in pipeline mode (raw `dst=inp`), so all rows' normed q/k/v inputs land in `nrm[0..2]` and all rows' FFN input
   lands in `xn`, regardless of pass. The rows are then one contiguous run for the GEMM/MoE.
2. Merged: `x_quant_pf` (three regions at `N = Σ active C`), then the 6–8 projection GEMMs in one barrier group.
3. Per stage: `conv_kv_fused`/`conv` (K,V) + dynamic taps; then `qkvr`, `qsa_k+qsa_q`, `kvq`, `kv_tail`, and
   — serialised over stages because `part` is shared — `attn_pf` + `kv_commit` + `attn_merge`. Merge writes the
   stage's `att` rows.
4. Merged: `attn_output` GEMM over all active rows; then per-stage post-attn `conv`.
5. Per-stage block-start copy (`ip % 6 == 0`) over the active rows.
6. Per-stage FFN pre: mix over the active rows (`dst=mx`, `norm=None`), controls for pass-2/3 → `xn`,
   `rmsnorm` for pass-1 → `xn`.
7. Merged MoE: router → `moe_route` → `gemm_moe(gate_up)` → `situ` → `gemm_moe(down)`. This is the only
   monetised step.
8. Per-stage post-FFN `conv`.

**Boundary batch** at the end of each cycle:

1. For every continuing stage: bank saves (`b[2]→bank_b12`, `b.x→bank_out`) *before* restoring `b.x = pre_out`.
2. For the exiting chunk (`j-2`): coda slots 18..23 at its row slot, final depth mix, gather+head+softcap/topk
   for its `outs` (only the group's last chunk may have `outs`).
3. For the newly entering chunk: prelude slots 0..5 at the freed row slot, `pre_out` save, taps plane 0.
4. Per-slot seals (§4.3.4), QSA frontier = completed chunk end, deferred drafter inject for the completed chunk.

Prelude and coda are separate batches (their weights are not shared with the loop), so the pipeline's monetised
share is exactly the 12 loop layers.

**4.3.4 Seal API**

Add:

```rust
fn seal_slots(&mut self, res: usize, commits: &[(usize /*slot*/, u32 /*committed*/, u32 /*pass_end*/)]) -> Result<()>
```

generalising `seal_upto_record` (engine.rs:4434) to per-slot frontiers. Call it **once per boundary batch** with
the full slots the cycle visited (layer 11 and 17 for each active pass; layer 5/23 at prelude/coda), each to its
chunk's end. Batch the `kvarn_seal` dispatches into one CB, submit+wait before the next cycle (the next cycle's
attention reads `sealed`). Cost: one submit/wait per cycle (~0.1–0.3 ms × 10–18 cycles). Keep the existing
ring-window bail; it is the safety net for the tail-window proof.

**4.3.5 QSA**

Skip `plan_batch`'s QSA arming for pipeline batches; pass `qsa = true` so `qsa_k` appends; skip the per-batch
frontier advance and the disarm-on-skip rule; set `qsa_frontier[res] = chunk_end` at each coda. If
`CHERRY_SPARSE` is on, refuse the pipeline (sparse metadata is per-batch/position).

**4.3.6 Taps / spec**

Per E3a. Capture each stage's taps into `d.taps` at row `slot*C + r`; at the coda, `inject` with
`taps += slot*C*D*4`, the chunk tick, `frnn = spec == 1`, and advance `ddlen` by C. Add an assertion that
`spec != 0` implies the tap capture ran (no silent quality hole).

**4.3.7 serve**

Add `Engine::run_pipe(&mut self, group) -> Result<Vec<Vec<f32>>>` (no `run_many`, because seals/host writes must
interleave). `serve` builds a group only when: one sequence, no decoding, `active.len()==1`, `!spec` or E3a
implemented, spans end at a checkpoint/prompt end, chunks are full-size (the short tail chunk runs on the normal
path afterwards), images are allowed (prelude batches carry `img_rows` as today), and `K ≥ 3`. `fed` advances to
the group end; `want` only on the last chunk; `kv.reserve` for all group positions up front; on a checkpoint,
drain and save exactly as today. Do **not** interleave decode rows (a group already blocks a whole tick; keep
`pf_cap < NMAX` when decoding to disable pipelining, like `max_chunks=1` today).

**4.3.8 Replay cache**

The recorded CB bakes stage row slots (pointer offsets) and `part` bases. Cache key must include
`(m, n_bucket, nout, multi=false, cands, spec, shallow, sparse, qsa, qsa_chain, dump)` *plus*
`(v, slot_perm, group_bucket)`. In steady state `slot_perm` cycles with `j % 3` → 3 variants; fill/drain add
1- and 2-stage variants; about 6–9 CBs per (C, depth bucket). With attention row sub-groups, make `attn_pf`
indirect to avoid a key per `nch` pattern.

**4.3.9 Verification plan**

1. Pure refactor: `RowView` at `row=0` reproduces HEAD byte-for-byte on `forward --chunk 1024/2048`.
2. Equivalence: sequential chunked C with the *same* per-cycle seal calls vs pipeline; compare logits at each
   chunk end, all 8 pool slot planes, the 40 rings, the 8 tails, `conv`, QSA `kc/kt`, and `sealed` — byte `cmp`.
   Run with spec off and on (after E3a).
3. Determinism pairs (the NMAX recipe) at 4k/16k/64k.
4. KL gates vs the pinned llama.cpp reference at 4k/16k and `spec-check` 0 mismatches under an attached drafter.
5. Checkpoint/fork tests at group ends; multi-turn continuation; prefix reuse.
6. `AUX_POISON_SCRATCH=1` with the new row-sliced pointers on a small group (catches a missed offset).
7. TDR soak at the worst row-key dispatch for each depth (< 7.3 M proven).

---

## 5. Risk / blocker table

| # | risk | severity | evidence | mitigation |
|---|---|---|---|---|
| 1 | TN128 latency unverified, one noisy point 13.2 s vs 9.4 s | **critical (premise)** | kernel-kb TN128 record (`latency_ms: unknown`) | quiet-card A/B first; inspect shaderstats; if slower, no pipeline |
| 2 | drafter taps/inject across batches | **blocker** | `dspark.rs:612-690`, `engine.rs:3817-3830` | E3a row-slot taps + coda inject + `ddlen` per chunk; else hard-error under spec |
| 3 | seal granularity: per slot, per cycle | **high (corruption)** | `seal_after` seals all slots to one frontier; ring-window bail | `seal_slots` API; cycle-boundary submit+wait |
| 4 | QSA frontier/arming guard per batch | high | `run_cb` 4172-4188; `plan_batch` 4096-4116 | pipeline flags; frontier at coda; sparse refused |
| 5 | checkpoints mid-group | high | rings advance to newest chunk | groups end at checkpoints; drain before state copy |
| 6 | row-offset plumbing (~150 sites) | high (wrong results, not crashes) | `visit()` uses absolute `b.*.addr` everywhere | pure-refactor commit + byte parity + poison runs |
| 7 | replay key permutations | medium | pointer offsets baked in CBs | key by slot permutation/variant; indirect attn grid |
| 8 | `part` reuse across stages | low | 3×196 MiB > 256 MiB | serialise attn/merge per stage, barrier |
| 9 | per-cycle seal submit/wait cost | low | `seal_upto_tagged` spins 500 µs | batch one CB per cycle; measure; do not defer seals |
| 10 | NMAX 3072 (+493 MiB) if the pipeline uses C=1024 (3C=3072); RING/tail unchanged because commits are per stage | medium | §3.4; `RING > NMAX` applies only to a single commit dispatch | prefer C=512 (3C=1536, zero VRAM) or long-chunk 2048 |
| 11 | checkpoint-bounded K makes fill/drain dominate | medium | `K+2` overhead at K=3–4 | require K≥6 per group or refuse |
| 12 | no gain at TN64, C≥1024 | **critical** | item table §3.2/3.3 | do not build; TN128 or deep-C512 only |
| 13 | `--ram-kv` pages for the whole group reserved up front | medium | serve `reserve_or_park` per work | reserve for the group before the first batch |
| 14 | multi-sequence / decode starved for the group duration | low | existing `run_many` of PF_CHUNKS behaves the same | `prefill_with_decode` disables pipelining |
| 15 | image rows / checkpoint rows in the group | low | `img_rows` is per batch row | allowed in prelude batches; test a vision prompt |

---

## 6. Bottom line

- **Equivalence is provable but conditional.** With E1–E6 (per-slot sealing per cycle, QSA frontier at coda,
  row-slot taps + coda inject, flat tick, checkpoint-bounded groups, sparse off) the pipeline reproduces
  sequential chunked prefill at tolerance 0. Without them the deviation is KVarN-seal class (~1e-3 KL), not
  <1e-5. The seal and tap conditions are genuine blockers, not optimisations.
- **VRAM is not a blocker.** 3×512 (1536 rows) fits the current NMAX 2048 with ~25 % headroom and ~zero extra
  buffers (ticks only; taps reused in place; part reused; bkv carved; xq/MoE capacities exact). 3×1024 costs
  +493 MiB (NMAX 3072); RING and tail are unchanged because every commit is per stage at n=C.
- **The performance case collapses at 4k/16k.** Prefill is dequant-bound, not byte-bound; item passes are
  `128·ceil(N/16/TN)`; with TN64, C≥1024 is already a full tile and the pipeline is neutral-to-worse. Only
  TN128 creates a win, and at TN128 the optimal N is 2048 — which is a plain chunk, already supported, and it
  also amortises prelude/coda that the pipeline cannot.
- **Do the free experiment first** (chunk 2048 × TN128 on a quiet card). If it wins, implement long-chunk
  (+ attention sub-groups only past ~24–32k) and stop. Build the 3-stage pipeline only if that path is rejected
  for a reason not visible in the code, and then expect ~1.1× at 4k/16k, ~1.2× deep, minus the boundary
  overheads.

---

### Appendix A — formulas

- `t_e = 8N/128 = N/16`; item passes per layer-visit `= 128·ceil(t_e/TN)`.
- pipeline loop item passes `= Σ_{j=0}^{K+1} 128·ceil(v_j·C/16/TN)`,
  `v_j = 1(j<K) + 1(0≤j−1<K) + 1(0≤j−2<K)`.
- layer weight streams: sequential `48K`; pipeline `12(K+2) + 12K = 24K+24` → ratio `1/2 + 1/(2K)`.
- `attn_chunk`: `nch_max = ⌊PART_BYTES/(n·8·392·4)⌋`; `ck = max(⌈maxkeys/nch_max⌉,512)` rounded up to 256;
  per-dispatch TDR product `n·ck`.
- seal window: `C + seal_lag + 127 ≤ tail_cap − 128 = 2560` → `C ≤ 2177`; ring no-wrap `C ≤ RING = 2080`.
- VRAM delta NMAX→3072: +493 MiB total above weights (all NMAX-scaled buffers +421, drafter +72).

### Appendix B — exact numbers used

- Model tensor bytes: 24 layers 10,559.40 MiB; prelude 2,444.74; loop 5,449.13; coda 2,665.53; `output.weight`
  303.67; weights total 10,863 MiB (matches LOG L-001).
- Measured baselines: 1,600 tok/s @4k (2.56 s), 1,481 @16k (11.06 s), chunk 1024; 648 tok/s @106.9k live,
  chunk 512. Isolated `attn_pf` inventory: 138.3 ms @4k, 1,464 ms @16k.
- Current defaults: `NMAX=2048`, `RING=2080`, `PART_BYTES=256 MiB`, `tail=2304/tail_cap=2688`,
  `MOE_TN=64`, `MOE_TN128` opt-in, `CHERRY_MOE_TN128` absent from the deployed config.
- Attention per-dispatch row-key product (KVarN split): 2048 rows = 1.05 M @4k, 3.67 M @16k, 6.82 M @32k,
  13.6 M @65k, 27.3 M @131k; 1024 rows halves it.
