# n=1 decode: non-GEMV barrier/dispatch audit and ranked action plan

Date: 2026-11-30. Core: `bespoke-infer/cores/cherry-inkling2-vulkan` (gfx1030, RX 6900 XT,
Inkling-2-Mini UD-IQ3_XXS). **Read-only audit: no repo file, service, cargo or GPU run.**
Every line anchor cites the working tree as of this writing; counts are derived from the actual
`visit()` control flow [D], with measured calibration where available [T].

Anchor note: the tree is mid-edit by another worker (`engine.rs` changed during this audit).
Anchors are as of 2026-11-30 00:45 +0100; every anchor carries its quoted symbol, so re-grep the
symbol if a line drifts. In this tree `visit()` is engine.rs:2317-2973 (the prompt's 2050-2800
window predates the current additions). "48 layers" is 48 logical visits: 24 physical layers, with
layers 6..17 visited three times (`slot_layer` 706-713; visit table 1033-1048).

Configs covered:
- `bench-depth` / `Engine::new` path (no QSA): the likely 12.3 ms n=1 number.
- live `--qsa --ram-kv` path: QSA append always on full slots; QSA score/select only past
  `4*kblk` keys (`plan_batch`, engine.rs:3682-3723).

---

## 0. First correction: the ~6 ms above the 6.34 ms weight floor is not all barrier

The 6.34 ms figure is the full active weight set at 507 GB/s (roofline audit §2.1). At 12.3 ms the
overhead is ~5.96 ms, but it splits into real non-GEMV kernel time and launch/barrier/drain:

| component | measured / derived | source |
|---|---:|---|
| short convs (4/visit, now 3 after K/V fusion) | ~0.80 ms | roofline audit §6.4 [T]; current code fuses K/V at engine.rs:2419-2426 |
| depth mixes (`mix_a`+`mix_b`, 96 pairs/step) | ~0.98 ms | LOG L-003/L-002 [T] |
| loop controls (~288 control-family dispatches/step; 192 F32 down/post GEMVs) | ~1.29 ms (0.449 ms byte floor) | LOG L-004/L-005 [T]; roofline audit §6.6 |
| F32 router GEMV + `router.comp` tail (48 + 48 dispatches) | ~0.60 ms (0.112 ms floor) | LOG L-004/L-005 [T] |
| attn3 + merge @ depth 0 | ~0.36 ms | LOG L-003 [T] |
| qkvr/reltab/kvq/kv_commit/qsa_k append | ~0.3-0.5 ms | derived from 48-56 tiny dispatches [D/I] |
| launch / barrier / tail gaps | **~2.0-2.4 ms** | 1,621 dispatches, 0.9-2.2 ms launch gap (roofline audit §6.7 [T]); 4.5 µs per removed unit upper bound (L-004 [T]) |

Consequence: **barrier/dispatch elimination alone has a ceiling of roughly 1.5-2.0 ms, not 6 ms.**
The remaining ~3.6-4.0 ms is kernel work (conv, mix, controls, router, attention). The plan below
extracts the legal barrier/dispatch slice; §3 names the kernel-efficiency work that must follow.

Second caveat: the four proven GEMVs cover only ~2.0 GB of the 3.21 GB active set (q ~322 MB,
o ~352 MB, gate_up ~726 MB, down ~573 MB). The other ~1.2 GB (rel/gate/sink/k/v/kdyn/vdyn,
head, router, controls) has not been shown at the DRAM ceiling in the same run. Until it is, part
of the 6 ms may still be GEMV bandwidth, not barrier/dispatch. Do not attribute all of it to the
barrier ledger.

### Epoch/dispatch ledger at n=1 (derived, no QSA, balanced KV)

Definition of one epoch: one `vkCmdPipelineBarrier` boundary that the next dispatch must wait on
(`Rec::dispatch` 872-893, `Rec::group_end` 786-791, `Rec::sync` 835-861,
`Rec::dispatch_indirect` 919-933). A group of N independent dispatches is one epoch.

| visit class | epochs | dispatches |
|---|---:|---:|
| pass 1 (24 visits, 4 full) | 18 (+1 copy on 8 block starts) | 24 SWA / 26 full |
| message pass 2/3 (24 visits, 4 full) | 26 (+1 copy on 4 block starts) | 38 SWA / 40 full |
| **step total** | **1,064** (+8 copies) | **~1,512** + head/prelude |

QSA depth 0 adds 3 epochs + 3 dispatches on each of the 8 full visits (`qsa_k`, engine.rs:2470-2493)
→ 1,088 epochs / ~1,536 dispatches. QSA chain on adds another 3 on each full visit
(engine.rs:2594-2640) → 1,112 epochs / ~1,560 dispatches. L-005's measured 1,621 includes the
head/topk/prelude tail not enumerated here; the per-visit counts are the load-bearing part.

---

## 1. Ranked action plan

### P0 (rank 1) — Fold both post convolutions into the depth mix that consumes them

On pass 1 the consuming mix already carries the following RMS norm, so this is the requested
conv + norm fusion. On message visits the mix carries no norm (the norm is the later
`ctrl_post`+`ctrl_norm` pair), so the conv is fused into the mix and the norm stays where it is.
Either way the conv dispatch/epoch disappears.

**Sites**
- post-attn conv: engine.rs:2801-2802; consumed immediately by the FFN depth mix at 2807-2813.
- post-FFN conv: engine.rs:2969-2971; consumed by the next visit's attention depth mix at
  2352-2361, or by the final depth mix at 3507.
- conv body: `conv` 3140-3184, `conv_mode` 3150-3184; shader `conv.comp` (one invocation per
  `(sequence, channel)` in mode 2; `out = (x[t] + Σ w[j]*x[t-3+j]) * norm`, `flags` bit 0 adds the
  residual, bit 1 makes x the routed-expert combine).
- mix: `mixes` 2002-2047 (`mix_a` phase 2038-2040, `mix_b` phase 2043-2045); shaders
  `mix_a.comp` / `mix_b.comp`. The mix already fuses the following RMS norm (`norm` argument,
  2354/2812).

**Why legal.** For n=1 there is exactly one row per sequence, so conv mode 2's per-channel
sequential dependency collapses to one output per channel. Every mix workgroup already owns a
channel slice `i` (mix_a `i = sl*256 + t`), and every conv stream is channel-local. The mix can:
1. phase A compute `x' = acc ? x + conv(src) : conv(src)` for its channels, write `x'` to `b.x`,
   and use `x'` as the residual state in the Gram/query partials;
2. commit the 3-tap state for those channels (same `state` slot/`coff` as conv.comp);
3. phase B read `x'` from global exactly as it reads `b.x` today and apply the existing norm.

`src` is `b.opre` for the post-attn conv and `b.dn` + `b.rw` (`comb`) for the post-FFN conv.
Arithmetic and accumulation order in `conv.comp` are preserved verbatim.

**Boundary cases that must keep the old conv dispatch (3 fixed visits, plus any rq-less layer):**
- slot 5: `pre_out` copy at 3473-3475 reads `b.x` immediately after the visit;
- slot 17: first bank save at 3479-3482 reads `b.x`;
- slot 35: second bank save at 3490-3493 reads `b.x`.
- any visit whose `attn_res_query.weight` is absent: the am mix at 2353 is skipped and the rmsnorm
  branch at 2373-2384 reads `b.x` directly, so the pending conv must be flushed before that visit.
Keep a `pending_conv` across visits in `record_into` and flush (old dispatch) before those
copies. Slot 47 defers into slot 18's am mix; slot 23 defers into the final mix (3505-3507).
Gate the whole fusion on `k.n == 1 && !k.pf() && k.spec == 0 && !dump`; verify rows and draft-tap runs keep the old path
(`tap_cap` 3432-3448, `pre_out` 3474, bank saves 3479/3490).

**Savings**
| units | per step |
|---|---:|
| post-attn conv dispatches removed | 48 |
| post-FFN conv dispatches removed | 45 (3 boundary visits kept) |
| **dispatch + epoch units removed** | **93** |
| conv kernel time removed | ~0.50-0.55 ms (two post convs of the ~0.80 ms conv total) |
| mix A added work | +0.05-0.15 ms |
| barrier/dispatch issue removed | 93 × 0.6-3.0 µs ≈ 0.06-0.28 ms |

**Expected: 0.45-0.75 ms/step** (0.40-0.50 net kernel + 0.06-0.28 issue). Highest ROI, highest implementation risk: exactness of the conv
expression and state commit inside the mix, and the 3 boundary flushes.

**Acceptance gates**
- `forward` n=1 bitwise vs baseline logits (no tolerance) over short/deep prompts.
- `spec-check` widths 0,3 unchanged (fusion must be off for those shapes; 0 mismatches).
- `state-check` 8/8; `selftest --filter conv` / `mix`.
- Paired `bench-depth --depths 0,8192 --seqs 1 --steps 64`, 3 interleaved blocks,
  `AUX_NO_REPLAY=1` for A/B; keep only if median ≥ 0.3 ms.

---

### P1 (rank 2) — Projection uber-dispatch: 304 → 96 dispatches (0 epochs)

**Sites**
- group `L1071`: engine.rs:2399-2410; the `proj` closure 2395-2397; calls 2400-2408.
- Current per visit: q, rel, gate, sink, k, v = 6; full layers add kdyn, vdyn = 8.
  Full visits = 8/step, so 304 projection dispatches/step.

**Action.** Flatten the six/eight mmv6 dispatches into two:
1. `{q, rel, gate, sink}` — all read `nrm[0]` (engine.rs:2400-2403);
2. `{k, v[, kdyn, vdyn]}` — read `nrm[1]` / `nrm[2]` (2404-2408).
Use a contiguous tensor-pointer table in the existing `b.tabs` style, not a u64 page table
(kernel-kb deadend: shader-read u64 buffer-reference tables in `kv.glsl`). Keep each weight row's
per-format decode and per-row FMA order identical; dispatch one pipeline per format class if the
layer's tensors differ (this is the fallback: 3-4 dispatches/visit, still −96 to −208/step depending on the
format split).
Flatten grid.x over the union of row tiles so rel (384 rows) and sink (24 rows) do not leave an
empty tail (roofline audit §6.1: rel alone is 0.6 waves/CU).

**Savings**
- dispatches: **−160 … −208/step** (best case −208: 304 → 96); **0 epochs** — all already sit
  inside one barrier-free group.
- expected: **0.15-0.30 ms** (playbook §2.5), consistent with 0.6-1.4 µs issue × 208 plus a small
  occupancy gain.

**Acceptance gates**: n=1 `forward` bitwise; `spec-check` 0 mismatches; `selftest --filter mmv6`;
paired bench-depth A/B. Reject if the instruction-cache/register cost makes any format-class
variant slower than the current group.

---

### P2 (rank 3) — Collapse attention epochs: direct `attn3` + grouped `kv_commit`, and QSA prep reorder

**Sites**
- attention group `L1152`: engine.rs:2672-2778.
- `attn3` indirect dispatch: 2768-2769; `kv_commit`: 2773-2777; merge: 2779-2790.
- `dispatch_indirect` unconditional barrier: gpu.rs:919-933 (`self.barrier(g)` at 930).
- QSA append: engine.rs:2470-2493; reltab/kvq group: 2497-2521; QSA chain: 2594-2640.
- replay key: 3301.

**3a — Direct `attn3`, share the group with `kv_commit` (−48 epochs, 0 dispatches).**
`attn3` reads cache cells `< base` + the batch planes; `kv_commit` writes cache cells `>= base`
from `b.bkv` (2775-2776). They are independent. Today `dispatch_indirect` sets `pending` after the
dispatch, so `kv_commit`'s `dispatch` emits a full barrier inside the group; the group then emits
another before `merge`. Fix: make `dispatch_indirect` honour `grouped` (barrier only when
`!self.grouped`), or dispatch `attn3` directly with the grid already in the tick
(`w[8..10]` for `which == 0`, `w[12..14]` for SWA, 2259-2265) and add `nchf`/`nchs` to the cache key 3301. Keep the explicit
`rec.barrier` before `qsa_union`'s indirect consumer (2623) — that RAW is real.
Saving: **48 epochs/step** on block-format pools (`--kv balanced`). KVarN recipes run no
`kv_commit` (`ts` computed at 2508, commit at 2773), so no saving there.

**3b — QSA prep reorder (−24 … −32 epochs, 0 dispatches; live `--qsa` path).**
Dependency facts from `qsa_k.comp`:
- KBs reads the OLD tail (`kt`) plus in-batch rows from `x = nrm[1]` (shader header 16-18,
  body 87-110) and writes only the `kps` partials;
- KBf (mode 3) reads only `kps`;
- KT appends the current rows to `kt`.
So KBf and KT are independent of each other and of `reltab`/`kvq`; both must follow KBs only
because KT's ring slots can alias rows KBs reads (the shader relies on dispatch order + a barrier,
header 16-18). Do not parallelize KBs with KT. `qkvr` (2437-2454) and `qsa_q` (2600-2602) read
buffers disjoint from the append chain. Reorder to:
- epoch A: `qkvr` + `qsa_k` KBs + (when chain on) `qsa_q`;
- epoch B: `qsa_k` KBf + KT + `reltab` + `kvq` + `kv_tail`;
- then unchanged: `qsa_score` → `qsa_sel` → `attn`(+`kv_commit`) → `merge`.
Current prep on live `--qsa` full visits is 5 epochs without chain, 8 with chain; the reorder is
2 + chain. Savings: 3 epochs × 8 full visits = 24 shallow; 4 × 8 = 32 with chain.
Do **not** put `qsa_score` in epoch B: it reads `kc`, finalized by KBf.

**Expected P2 total: 0.10-0.25 ms** (48 + 24-32 epochs × 1-3 µs, plus indirect-dispatch overhead).

**Acceptance gates**: `forward` bitwise; `spec-check` 0,3 at 300/2040/32000; `state-check` 8/8;
`bench-depth` paired; KVarN and block recipes both (3a applies to block only).

---

## 2. Evaluated candidates: rejected or demoted

| candidate | verdict | evidence |
|---|---|---|
| `qkvr + kvq + reltab` in one epoch | **Illegal.** `qkvr` writes q/k/v/r in place (qkvr.comp header and body; push at 2437-2454). `kvq` reads the clipped/rotated `b.k`/`b.v` (2503-2506); `reltab` reads the clipped `b.r` (2498-2502). Fusing them races the producer. 0 epochs saved. | engine.rs:2437-2521; `qkvr.comp` |
| post-conv + standalone RMS norm | **No such dispatch.** The norm after each conv is already fused into the following mix (pass 1, 2812) or into `ctrl_post`+`ctrl_norm` (message visits, 3059-3110). The legal form is P0 (conv into the mix that owns the norm). A dispatch-level `mix(conv)` fusion is impossible: the mix consumes the conv output. | engine.rs:2801-2813, 2969-2971, 3507 |
| P2.4 pass-wide loop-message mixes | **Legal, demoted.** The bank is fixed per pass (`msg_mix` states 2335-2338; bank saves 3479-3482, 3490-3493), so all 12 message queries can be computed at pass entry. But `mixes([msg_mix, am])` already shares the two phases (2357-2361); removing `msg_mix` leaves `am`'s 2 epochs. Net: **−44 dispatches, 0 epochs, 0.05-0.15 ms**, not 0.15-0.25. Runner-up #4. | engine.rs:2002-2047, 2335-2361, 3479-3493 |
| packed `ctrl_down`/`ctrl_post` | **Legal, measured neutral.** 3→1 dispatch per stage for the 3 attention controls: −96 dispatches, 0 epochs. L-027 measured wall-neutral (0-0.15 ms). Runner-up #5. FFN control stays separate (it runs after the post-attn conv, 2807-2813). | engine.rs:3035-3097; LOG L-027 |
| collapse control stages | **No.** Four true dependencies: `ctrl` writes `cg` (3025), `ctrl_down` reads `cg` writes `cgate` (3049/3053), `ctrl_post` reads `cgate` writes the norm destination (3078/3094), `ctrl_norm` reads/writes that destination in place (3098-3109). Fusing them changes the 256-thread RMS reduction and is not bit-exact. | engine.rs:2992-3137; playbook §2.5 |
| fused router GEMV + tail | **Measured loss.** L-027: +1.4 ms/step at 300/W=3; keep opt-in only. Use router K-split (playbook §2.2, 0.29-0.39 ms) instead. | LOG L-027 |
| `kv_commit` folded into `kvq` | **Legal, small.** One dispatch/visit removed (−48), 0 epochs after P2-3a (it already rides `attn3`'s epoch). 0.03-0.07 ms. Runner-up #6. | engine.rs:2503-2506, 2773-2777 |
| `attn_merge` fused into `o` | **Not a dispatch fusion.** merge writes `b.att`; `o` reads it. A kernel merge would re-reduce partials per `o` workgroup; reject for this wave. | engine.rs:2779-2790, 2796 |

---

## 3. Stack, ceiling, and what must follow

| wave | dispatch delta | epoch delta | expected ms |
|---|---:|---:|---:|
| P0 conv → mix | −93 | −93 | 0.45-0.75 |
| P1 projection uber | −160…−208 | 0 | 0.15-0.30 |
| P2 attention epochs | 0 | −72…−80 | 0.10-0.25 |
| **top-3 total** | **−253…−301** | **−165…−173** | **0.70-1.30** |
| P2.4 message mixes | −44 | 0 | 0.05-0.15 |
| packed controls | −96 | 0 | 0.03-0.10 |
| kv_commit → kvq | −48 | 0 | 0.03-0.07 |
| **full stack** | **−441…−489** | **−165…−173** | **0.81-1.62** |

Realistic step: **12.3 → 10.7-11.5 ms** (~6-13 %), not 6.3 ms. After this wave the remaining
~5 ms above the weight floor is dominated by kernel efficiency, not barriers:
- controls: 1.29 measured vs 0.449 byte floor → K-split the 64-row F32 ctrl_down (8 waves now),
  and keep `ctrl_post` as is (tanh + 2×64×D is real work);
- router: 0.60 vs 0.112 floor → playbook §2.2 K-split (0.29-0.39 ms);
- mixes: 0.98 → 72-slice wave32 (P2.3, 0.15-0.30 ms);
- conv: after P0 only the K/V conv remains; 1 dispatch/visit, already fused;
- attention: 0.36 at depth 0, KV-bound at depth; not a barrier target.

**Do not schedule a second barrier wave expecting another ms.** The ledger says ~1,064-1,112 epochs before the top 3
(~890-950 after); most are true dependencies (mix A→B, router→top-k, gate_up→down,
down→conv, proj→qkvr, qkvr→kvq/reltab). The only remaining legal groupings are the runner-ups
above, worth ~0.1-0.3 ms together.

---

## 4. Verification sequence (when implemented; no GPU run in this audit)

1. `cargo build --release --bin cherry-inkling2-vulkan`.
2. `selftest --device 03:00.0 --filter conv` / `mix` / `mmv6` / `kv` — 0 FAIL.
3. n=1 bitwise: `forward <tokens> /dev/null --chunk 1 --last-only` (true one-row passes) vs the
   baseline binary, sha256 of the logits identical over short and a deep slice (P0/P1 must not
   move a single bit at n=1).
4. `spec-check ref/long --prompt 300 --steps 64 --widths 0,3 --draft intuit` and
   `g2/deep32768 --prompt 32000 --widths 0,3`: 0 mismatches (fusion gated off for n>1/spec).
5. `state-check ref/long` 8/8; `park-check --ctx 2048,16384` 12/12.
6. Paired `bench-depth --depths 0,8192,32768 --seqs 1 --steps 64`, 3 interleaved blocks,
   `AUX_NO_REPLAY=1` for the A/B arms; report medians and the epoch/dispatch delta from
   `AUX_PROF=1` (`Rec::dispatches`, gpu.rs:755/891).
7. Ledger + kernel-kb entry per ground rule 0/4; no deploy until the owner's oracle is green.
