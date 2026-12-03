# Closing the RX 6900 XT decode roofline gap — n=1 (47.7 % → 70 %+) and spec=2 W=3 verify (>100 tok/s)

Date 2026-11-28. **Read-only**: no GPU, no cargo, no git, no repo file edited. Core:
`bespoke-infer/cores/cherry-inkling2-vulkan` (gfx1030 RX 6900 XT `03:00.0`, Inkling-2-Mini UD-IQ3_XXS).
Line numbers anchor the working tree **as of this writing** — the tree is mid-D-UNION/L-024b edits
(engine.rs drifts ±; `qsa_union.comp` + `attn_qsa_u` dispatch are already present at
`engine.rs:2118-2170`), so every anchor carries its quoted symbol text. Evidence tags:
[T] measured in LOG/diagnostic reports, [D] arithmetic derived from the GGUF header / read map /
kernel geometry, [I] inference.

Baseline facts reused (do not re-derive): active weight read set **3,216,277,520 B/token** and
**6.342 ms DRAM floor @ 507.1 GB/s** (`scratch/research-decode-bandwidth-ceiling.md` §0/§1,
`kernel-kb/hardware/gfx1030/membw_and_matvec_baseline.md:10-16`: dword 507.1 GB/s, u8 401-445,
head Q5_K mmv6 **491.8 GB/s**, `ffn_gate_inp` F32 **77.5 GB/s**, loop-control F32 **88.3 GB/s**).
Round shape: `spec_round` builds rows `[anchor, draft_1..3]`, outs 0..3 → **4 verify tokens/round**
(`src/serve.rs:780-785`). Current per-round numbers at 300 tokens [T, `report-prefill-wedge` Part 2]:
wall **37.04 ms/round**, verify GPU **27.79 ms/round**, wall−GPU **9.25 ms** (draft CB + host).
Solo n=1 step **13.3 ms = 241.8 GB/s = 47.7 % of 507** [L-007/L-008; L-021b W=0@300 GPU sum 13.04,
wall−GPU 3.04 at W=0 includes the committed-pass host work, no draft].

AUX_PROF caveat (binds everything below): stage ms carry an inflated absolute scale and the
depth-0 tables mix L-002 (pre-tuning) with L-005 traces (`report-prefill-wedge` Part 2 preamble,
`research-decode-bandwidth-ceiling` §2 preamble). One trace is physically impossible and must be
discarded: L-004's `moe_down` 0.17→0.11 ms/step (`LOG.md:186-188` region) implies 3.3 TB/s on
546.75 MiB — tag misattribution; use L-002 `moe_down` 1.62 (`LOG.md:73-74`).

---

## 1. Where the ~7 ms n=1 gap lives (13.3 wall − 6.34 floor ≈ 6.9 ms)

Dispatch/barrier substrate first, because it explains buckets 2-4: the whole step is one
replayed command buffer (`segment_cb`/`dcache`, engine.rs:2422-2460) with **1,621 dispatches and
≈ 600+ full `vkCmdPipelineBarrier`s per token** [T: LOG L-005 `LOG.md:247`]. Barrier model:
`Rec::dispatch` adds a barrier per dispatch unless inside a group (`gpu.rs:678-683, 787-810`);
`barrier()` only arms `pending` (`gpu.rs:743-745`), materialized as one compute+transfer→compute
full barrier by `sync` (`gpu.rs:750-779`); `dispatch_indirect` always barriers (`gpu.rs:834-851`).
Calibration for the drain/idle cost: L-004 removed ~200 dispatch+barrier units from the control
stages and the stage fell 2.32 → 1.41 ms ⇒ **≈ 4.5 µs saved per removed dispatch/barrier unit**
[T: LOG.md L-004 "480 → 288 dispatches/token ... 2.32 → 1.41"]. The kb's 53 µs/phase grid-barrier
number (`membw_and_matvec_baseline.md:29`) is shader-polling and does *not* apply to
pipeline barriers, but it does say RDNA2 sync is not free.

Gap budget (floor from the header read map, observed from L-002 depth-0 + L-005 stage attribution,
scaled to close against 13.3; per-family effective GB/s [D] = family MiB ÷ observed):

| # | bucket | floor ms | observed ms | gap ms | effective BW | code |
|---|---|---:|---:|---:|---:|---|
| 1 | **MoE expert streams** (8/128 × 48 visits × 2 matvecs = 768 cold slices/token) | 2.563 | 3.79 (`moe_gate_up` 2.17 + `moe_down` 1.62, `LOG.md:73-74`) | **+1.23** | **335-354 GB/s** (66-70 %) | `mmv_moe` engine.rs:1402-1431; `mmv6.comp:288-296` |
| 2 | **dense projections** q/o/gate/rel/k/v/sink (48 dispatches each) | 2.556 | ≈ 5.0 (q 1.66 + o 1.06 + gate/k/v/rel/sink ≈ 2.3 in "rest <1 ms each") | **+2.4** | q 194 GB/s, o 331 GB/s | `mmv_l` engine.rs:1197-1237; tune v19 `3002/3004/3008` choices |
| 3 | head Q5_K | 0.628 | 0.64 [L-005] | **≈ 0** | 491.8 GB/s = at roofline [T bench] | head loop engine.rs:2655-2692 |
| 4 | **F32 router + loop controls** (48 + 288 tiny GEMVs) | 0.559 | ≈ 1.9 (router 0.60 + ctrl 0.18 + ctrl_post 0.50 + ctrl_down 0.61 [L-004/L-005]) | **+1.34** | 77-140 GB/s | engine.rs:2183-2196; control groups engine.rs:2269, 2303, 2313, 2334, 2350, 2360 |
| 5 | **elementwise tail**: conv ×4/visit (192/step, 0.80), mix ≈ 0.98, qkvr grid (n,64) engine.rs:1849-1867, situ grid (5, 8·n) engine.rs:2226-2229, rmsnorm_n (n, ≤3) engine.rs:1444-1447, reltab/kvq/kv_commit/gather/topk, attn3+merge @0 (0.36) | ≈ 0.25 | ≈ 2.4 | **+2.15** | latency/occupancy-bound (e.g. `situ.comp` = 40 tiny WGs × 48; `ew.comp` 10 lines) | — |
|   | **total** | 6.342 | ≈ 13.1 | **≈ +6.9** | | |

Reading, with the exonerations already banked (head at roofline; `TLDS=1` codebook-in-LDS already
autotuned; mmv7 never runs at n=1 — all in `research-decode-bandwidth-ceiling` §2/§3.4):

* **Bucket 1 is the only bucket where the *same bytes* are proven to stream at/over 507 GB/s on
  this card**: L-019b's mmv7_moe n=8 sweep measured ~550 GB/s effective on the identical expert
  tensors (grouped path, waves=4 kept, `LOG.md:1255-1266`). So mmv6-MoE's 335-354 GB/s is a
  kernel/dispatch property, not a byte property. Contributing mechanisms [I]: `grid.z = pair`
  (engine.rs:1160 `g2(...) if moe { pairs }`) slices each visit into 8 temporally-interleaved
  random 1.37-2.4 MiB expert streams; the IQ2/IQ3 `group_dot` path reads each 32-weight group as
  2-3 unaligned u32 dwords (`mmv6.comp:66 u32h` = two u16 loads + funnel; IQ3_XXS branch
  `mmv6.comp:258-268` = `q01`/`q23`/`aux` per lane) plus two `TB()` LDS lookups + sign-mask `gd()`
  per grid byte-pair (`mmv6.comp:59-64, 96-121`) — the membw baseline says the u8-shaped access
  class tops at ~445 GB/s *before* the dequant ALU. `ffn_down_exps` fmt 10 (IQ4_NL) at WAVES=8 is
  additionally underfilled: 2304 rows ÷ (RPW16×8) = 18 WG × 8 pairs = 144 WG — this specific hole
  is **owned by L-025 step 3/4** (`CHERRY_DENSE_WGS_MIN` + `CHERRY_MOE_SORTED`), do not re-buy it.
* **Bucket 2 is a tune-choice artifact + cold-stream latency.** The deployed v19 cache
  (`~/.cache/cherry-inkling2/tune-03-00.0.json`) picks `f2-k3072-m2304 = 3004` (o → 72 WG on an
  80-CU card), `f5-k3072-m2304 = 3004`, `f4/f5-k2304-m3072 = 3002`. q at 194 GB/s vs the *same
  mmv6 kernel at 483-490 GB/s in bench* (`membw_and_matvec_baseline.md:20-22`) ⇒ the deficit is
  grid fill + coming cold off the MoE sweep, not the format path. The `nb==1 && !pf` clamp
  (L-025 step 3c) is the owned fix; the remaining q-shaped deficit belongs to bucket 5's
  dispatch diet.
* **Buckets 4-5 are the dispatch/barrier tax made visible**: 1,621 dispatches × ≈ 2 µs issue +
  ≈ 600 barriers × drain ≈ the 2-3 ms the buckets over-run their bytes floor; the L-003/L-004/L-005
  history proves the mechanism (router 1.29→0.60 by removing a serial scan; ctrl 2.32→1.41 by
  fusion; 1,715→1,621 dispatches paying at stage level while step-neutral at 1 seq [T L-005]).
* Wall−GPU host side at n=1 is *not* part of the gap: 13.3 − 13.04 ≈ 0.3 ms (`write_tick` + submit
  + 500 µs spin + 256-B cands read, engine.rs:2819-2833, 2829-2830).

**Honest ceiling note**: no single card reaches 70 % (9.06 ms). The stack — L-025 steps 3+4
(144-WG down fill + pair locality, ≈ −0.8…−1.2 [I]), the IQ-dequant load-shape work below (R4,
−0.5…−0.8 [I]), card #3 (−1.5…−2.5), plus whatever the q/o clamp actually returns — closes
13.3 → ~9.5-10.5 ms = 60-67 %; the last 5-8 % depends on L-025's measured clamp deltas, which are
not yet on the books.

## 2. spec=2 × W=3: how "shared experts across the 4 verify tokens" are handled today

**mmv7_moe never runs for spec=2.** The grouped-decode gate exempts speculation verify batches
(`LOG.md` L-012 (f), `LOG.md:679-746`):

```rust
// engine.rs:2210-2211 (inside visit(), MoE block 2200-2239)
let grouped = !prefill && k.n >= 2 && k.spec != 2 && !self.emu
    && [std::env::var("CHERRY_MOE7"), std::env::var("AUX_MOE7")].iter().flatten().all(|v| v != "0");
```

So spec=2 verify takes the `else` arm — `mmv_moe` (mmv6, engine.rs:1402-1431) with
`pairs = n·top_k = 32` grid.z slices per visit. Inside mmv6 each slice is fully independent
(`mmv6.comp:288-296`): `pair = gl_WorkGroupID.z; e = ids[pair]; wbase += e·expert_bytes;
xr = pair / xdiv` (xdiv = top_k = 8 → pair/8 = token row). **No expert weights are reused across
the 4 tokens: two tokens that route to the same expert stream those bytes twice.** Pair ids are
token-major (`router.comp:29` writes `ids[r·k + e]`), so z-slices 0-7 = token 0, 8-15 = token 1,
…; duplicates are 8+ slices apart, and the only cross-token sharing is implicit L2/Infinity-Cache
capture (per-visit expert working set ≈ 8×(1.4-2.4 MB gate_up + 1.49 MB down) ≈ 15-30 MB < 128 MB
IC [D]) — and L-021b measured that pinned host-pool reads do **not** reuse in L2 across
workgroups, though that result was about the host KV pool, not VRAM weights (`LOG.md:1904-1910`).

The dedup headroom is *small at W=3*: E[unique experts] over 4 tokens = 128·(1 − (1 − 8/128)⁴) =
**29.4 of 32 pairs** ⇒ ≤ 8.1 % of the verify MoE byte stream is duplicate [D]. Verify MoE bytes
≈ 4×692.3+546.75 MiB × 29.4/32 ≈ 4.55 GB deduped / 4.95 GB naive; observed 10.93 ms/round
(`moe_gate_up` 6.84 + `moe_down` 4.09, `report-prefill-wedge` Part 2) ≈ 450-460 GB/s — the verify
MoE is *already* near roofline thanks to the batched dense neighbours keeping clocks/L2 warm.
Dedup's true ceiling ≈ (4.95−4.55) GB ÷ 507 = **0.8 ms/round**, realistically 0.3-0.5 after IC
capture.

**Why mmv7_moe itself is not the vehicle (and what it does).** mmv7_moe (engine.rs:1310-1341)
consumes `moe_route_dec`'s expert-grouped items (moe_route.comp: histogram `cnt[e]` :16-18,
items `(expert, offset, count ≤ cap=MOE7_ROWS=8)` :20-36, permuted `list` :39-44) and
dequantizes each weight group **once** per expert for all its rows (`mmv7.comp:112-124` item →
rows, `:142-161` chunk loop staging `XC[NB·136]` and one `group_w` per group). That is exactly the
cross-token dedup — but it was **banned for verify** because the expert formats in mmv7 dequant
through the dq16 f16-table path (`mmv7.comp:37-44, 134-136`), summing in a different order than
the solo mmv6 path, flipping greedy argmax near ties (spec-check 2/64 on deep.tokens;
`LOG.md` L-012 (f); deadend `kernel-kb/deadends.md:37`). It was also *slower* at the verify shape
(16.2 vs 14.1 ms/step [T L-012]) — the `moe_route` + row-tile overhead beats the dedup win at
29-32 of 32 unique experts (L-019b side-finding: grouped loses ~15 % at n=2, `LOG.md:1268-1271`).

**Can tile/wave/occupancy/dedup still be improved?** Yes, one way only: a *bit-exact grouped
variant* = mmv6's own `group_dot` arithmetic (per-lane `g = ib; g < G; g += LPR` sequence + the
`subgroupShuffleXor(4,2,1)` tree, `mmv6.comp:335-345`) run over moe_route's grouped items with
≤ 4 staged x-rows (mmv6 already pads x in LDS: `XP[G*17]`, `mmv6.comp:28, 301-309`). Same per-pair
math → same bits → the deadend's own reopen clause ("retry only if a grouped kernel becomes
bit-identical across row counts", `deadends.md:37`) is satisfied. Bound: ≤ 0.8 ms/round, and it
must not regress solo decode. **Verdict: real but 4th-order — not a top-3 card at W=3.** The
verify-round bytes that *are* big (dense q/o, head, conv, router run per-token ×4 instead of
once) are card #2 below.

## 3. Top 3 highest-ROI bit-exact / lossless cards (beyond L-024b D-UNION/D-DET and L-025)

Owned/landed/dead — excluded: qsa union gather + det-sel (L-024b, in tree); dense WAVES clamp +
MoE pair sort + XLDS probe + dspark_attn AV/f16S + dsnap gate + serve env hoists (L-025 steps
1-5); QKV fusion, split-K, grouped-MOE-verify-as-is, batched draft `lm_head` reorder, mmv7 NB8,
TLDS, vec4-F32-mmv, SiTU-into-down fusion, rows-as-fastest-grid-axis QSA reuse, row-0 sel[]
sharing (register in `plan-l025` §4 + `deadends.md`).

### Card 1 — kill the draft→host→verify round-trip (device verify tick + device accept check)
**Target: the 9.25 ms/round wall−GPU tax; biggest single lever for >100 tok/s.**
Today a round is *three* host sync points around one GPU-bound chain:
`spec_draft_round` → `spec_draft` (engine.rs:3734-3802): host embeds + rmsnorms the anchor row in
a scalar loop (3742-3750), `d.cur/ctl/dtick/otick` host writes, submit, `gpu::wait` (3782),
`d.ctl.write(3, 0)` (3798), `d.dids.read` (3799) → serve builds rows/embeddings host-side
(`serve.rs:781-785`) → `run_cands_spec` submit + `gpu::wait` (engine.rs:2829-2830) + 4×(32 id +
32 val) cands read (2822-2827) → host accept loop (`serve.rs:790-806`) → `spec_after_round`. The
draft GPU work is bounded (~6.5 ms/round at 32k from the TO=2→TO=7 stage split; smaller at 300
[report-prefill-wedge DSpark split]) ⇒ **~4-6 ms/round is pure host serialization + PCIe + fence
latency sitting between two GPU bubbles**.
Fix (lossless — token stream and accept arithmetic untouched): (a) a tiny device kernel that
gathers the 4 verify embeddings + `token_embd_norm` rmsnorm **bit-mirroring** the host loop's
sequential `s2` sum (engine.rs:3744-3749) — this is the piece `plan-l025` §1.3 correctly notes was
never plumbed; (b) greedy accept-count kernel (compare `dids_dev[0..w]` against
`topk` row tops — exactly `serve.rs:793-802`'s `cands[j][0] == draft_j`) writing the accept length
+ emit ids into the tick, so the next round's draft ids come from BAR, not `d.dids.read`;
(c) fold the `ctl[3]` clear into the draft CB tail (it already only needs to precede the *next*
pass, engine.rs:3774-3798 comment). Sampled rounds keep the host accept path initially.
Gates: `spec-check` widths 0,3 0 mismatches / unchanged max |dlogit|, `spec-mt deep131072` 6/6,
`state-check` 8/8, live `CHERRY_SERVE_TIME=1`. Expected: **37.0 → 31-33 ms/round** ⇒ 72-77 tok/s
short-context (2.37 tok/round), **~101-108 tok/s** deep at live 78 %/3.34 tok/round. Risk: the L-019a
rewind-flag ordering rule (3774-3779 comment) is the one subtle invariant.
(Stretch, same card family: the draft's three serial full-vocab head matvecs, ~0.65 ms each =
~2 ms/round, `dspark.rs:559, 582` — structurally un-batchable (L-025 §1.2, serial `dids_dev[s-2]`
chain), but an *approximate draft top-k* (reduced/quantized draft head; drafts may be wrong,
target verify keeps the stream exact) is lossless-by-construction with an acceptance sweep — the
only lever for those ms, already flagged that way in `plan-l025` §4.)

### Card 2 — verify-shape bandwidth tightening: head/dense/conv run per-token ×4 instead of once
**Target: ~27.8 → ~24-25 ms verify GPU (roofline arithmetic 23.3 [D]).**
The 4-row round reads dense+head+F32 weights once *only if* the batched kernels engage:
* **Head = 2.59 ms/round ≈ 0.65/token = the solo cost, zero amortization**
  (`report-prefill-wedge` Part 2 table) vs 0.63 ms floor and `mmv7 nb4 w4 = 433 GB/s` measured on
  the exact tensor (`membw_and_matvec_baseline.md:20`). The head path already routes nb=4 to the
  batched kernel if the choice says so (engine.rs:2656-2663 keeps `4000..5000` through the
  `nb > 1` filter) and the current v19 cache holds `f4-k2304-m201024-nb4 = 4004`. Either the
  measured 2.59 predates the re-tune (the L-012-era cache had head-nb4 = 0 = per-row cost — v12
  cache confirms that entry was `0`) and the fix is free, or mmv7-at-head-shape is broken —
  bisect with `AUX_NO_MMV7=1` paired + per-stage `head` timing. Worth **~1.9 ms/round**.
  Bit-exactness: the mmv7/mmv6 head pair has lived behind the passing G3 spec-check gates since
  v19 (L-021c 0.00e0 @300) — any regression reverts the choice, never re-pin.
* **Dense q/o nb4 choices are per-row kernels in the current cache**:
  `f2-k3072-m2304-nb4 = 0`, `f5-k3072-m2304-nb4 = 0` (mmv), and verify shows q 1.77 + o 1.91 vs a
  combined ~1.33 floor. Adding 4002/4004 to the nb4 candidate bucket for these two keys (tuner
  re-run only — `CANDIDATES_VERSION` bump discipline per tune.rs:78) targets **−0.5…−1.2
  ms/round**; same gate. (mmv7 vs mmv6 nb=1 equivalence is the same G3 question as the head —
  already tolerated by the shipped gates, [T].)
* **conv = 2.50 ms/round** (`report-prefill-wedge`) with a byte floor ~0.15 [D]: conv_mode dispatches
  `(ch/256, n)` per conv (engine.rs:2383-2419; 4 convs/visit → 192 dispatches/round) and reloads
  weights per row; at n=4 that is 4× weight + 4× barrier. Consolidating the k+v pair and the two
  post-convs of a visit into one dispatch (they share `k`, independent buffers — already proven
  independent by the existing L1088 group) is bit-exact per row. Worth **~1…1.5 ms/round** and
  ~half of card 3's n=1 conv gain at the same time.
* Cross-token MoE pair dedup (mmv6-arithmetic grouped variant, §2) rides here as the optional
  4th line: −0.3…−0.8 ms/round, must pass G3 bit-identical (that is the point of the variant).

### Card 3 — small-dispatch diet for the elementwise/F32 tail (the n=1 +2.15/+1.34 buckets)
**Target: n=1 13.3 → ~11.3-11.8 ms (−1.5…−2.0) and ~1.5 ms/round on verify, all bit-exact.**
Concretely, biggest-first:
1. **Packed loop-control GEMV dispatch**: the 24 message-visits × 12 F32 control GEMVs
   (`loop_{q,k,v,ffn}_ctrl_down`, ~288 dispatches, stage 1.29 vs 0.447 floor; engine.rs control
   groups at 2269-2360, F32 bench 88.3 GB/s) — one dispatch per (gate-type × {down,post}) over all
   loop layers with a device-resident tensor-pointer table (the `tabs`/`buffer_reference` pattern
   mmv6 already uses, `mmv6.comp:34, 56-57`), per-item arithmetic untouched ⇒ bit-exact. Removes
   ≈ 240 dispatch/barrier units ≈ **−0.8…−1.1 ms** at the 4.5 µs/unit calibration (L-004, [T]).
   Caution: `deadends.md:41` forbids u64 buffer_reference *tables read from shader headers in
   kv.glsl* — use the contiguous `tabs` buffer style, not a u64 page table.
2. **Fuse router GEMV + `router.comp`**: `ffn_gate_inp` is 128×2304 F32 (floor 0.112 ms, observed
   0.60 + a 48-dispatch `router` tail at engine.rs:2187-2196); one 256-thread workgroup per
   (visit, row) can do GEMV + the L-003 rank-scan + normalization with identical fp ops (the rank
   scan is comparisons, `router.comp:19-27`), halving dispatches in the MoE pre-stage and killing
   the `rlog` round trip. ≈ **−0.3…−0.5 ms** n=1, −0.7/round verify.
3. **conv group consolidation** — same edit as card 2's third line (booked there).
4. **qkvr is not a fusion target** (clip needs whole 128-dim heads; producer reduction order is
   sacred) but its 64 tiny WGs × 64 threads (engine.rs:1849-1867) can ride one launch with the
   already-grouped reltab/kvq stage — −48 barriers, small.
Rejected from earlier drafts of this card: megakernel/persistent-grid sync (53 µs/phase measured,
`membw_and_matvec_baseline.md:29`), attn_merge/merge fusion (cross-visit barrier true dependency),
mix re-fusion (L-003 deadend: fat-WG single-pass mix lost 1.24 ms).

### Runners-up (named so they are not re-litigated)
* **R4 — IQ2/IQ3 gate_up load-shape prefetch** (`mmv6.comp:258-268`, `u32h` funnel loads + double
  `TB()` LDS reads): pure load-reorder/prefetch preserving arithmetic could lift bucket 1 from
  335→430+ GB/s (~−0.7 ms n=1, −1.5/round); needs an ISA check (the gfx803 mmv8 wave-private
  staging attempt failed, `deadends.md:18`-region; RDNA2 is a different machine but the pattern
  is warned against) and belongs in `kernel-kb` as its own attempt. Booked as attempt-01, not a
  promise.
* **approximate draft top-k** (Card 1 stretch) — acceptance-rate-gated.
* MoE pair-dedup grouped-variant (Card 2 line 4).
* `attn3`/`attn_merge` at verify (1.29/round @300): fine at short depth; deep is L-024b/D-UNION
  territory (union gather shipped in tree, engine.rs:2118-2170; `qsa_q/score/sel` stay per-row
  because per-row exact selections are the losslessness condition, `deadends.md:51-52`).

## 4. What "done" looks like (stack arithmetic, [D] from the tables above)

* n=1 solo: 13.3 − L025(0.8-1.2) − card3(1.5-2.0) − R4(0.5-0.8) ≈ **9.5-10.5 ms = 60-67 %**;
  hitting **70 % (≤ 9.06 ms)** additionally needs the q/o clamp to land dense near the 483 GB/s
  bench rate — measurable only on the owner's GPU (Step 0 harness of `plan-l025`).
* W=3 round @ shallow: 37.04 − card1(4-6) − card2(2.5-4) − card3(1.5) ≈ **25-29 ms** ⇒
  **81-95 tok/s offline (1.94 tok/round) and 115-134 tok/s live (3.34 tok/round, 78 % accept)**;
  ≥ 100 tok/s offline additionally needs the acceptance lever (draft quality / adaptive W —
  parked, `plan-future-adaptive-draft-w`), i.e. past ~95 tok/s the binding constraint stops being
  decode bandwidth and becomes accepted tokens per round.
* Every card ships only through the standing gates: G1 selftest, G2 KL, G3 bit-identical
  `spec-check`/`multi-check`/`decode-check` (cards 2-3 bit-exact; card 1 = identical streams,
  acceptance counts may not move), G4 state/park, `spec-mt deep131072`, `e2e_stress --l021`;
  ledger + kernel-kb entries per ground rule 0/4; paired AUX_PROF + BenchDepth 3× per cell with
  `AUX_NO_REPLAY=1` for in-process arms (`deadends.md:44`).
