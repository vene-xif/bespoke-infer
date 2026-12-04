# gfx1030 90%-roofline decode playbook — `cherry-inkling2-vulkan`

Date: 2026-11-29. Hardware: RX 6900 XT (`gfx1030`, RDNA2), Mesa 26 RADV/ACO.
Scope: W=0 decode and speculative verify n=2..8 for Inkling-2-Mini UD-IQ3_XXS.
Status: research/design only. No Rust/GLSL changes and no GPU binaries were run for this document.

## 0. Decision first

**75% of the honest 507 GB/s whole-step roofline is a stretch target, not yet an earned forecast.
90% is not credible for the current 3.2123 GB serial forward graph.** The large GEMVs can reach
80–90%; the whole step cannot get there through barrier masks alone.

| quantity | ms/step | basis |
|---|---:|---|
| DRAM byte floor | **6.336** | 3.2123 GB / 507 GB/s, audit §2.1 |
| current GPU timestamp sum | **13.280** | owner-supplied W=0 `AUX_PROF=1` |
| current wall | **16.300** | owner-supplied W=0 |
| wall minus GPU sum | **3.020** | owner-supplied inter-dispatch/submit bubble |
| 75% wall target | **8.450** | 0.75 × 16.3 / (6.336/16.3) = 6.336/0.75 |
| 90% wall target | **7.040** | 6.336/0.90 |
| saving required for 75% | **7.850** | 16.300 − 8.450 |
| saving required for 90% | **9.260** | 16.300 − 7.040 |

The 771 GB/s Infinity Cache number is **not** a whole-step ceiling. The active 3.21 GB working set
is 25× the 128 MB cache, and physical layers are revisited only after roughly 1.2 GB of intervening
traffic. It applies to individual hot tensors and duplicate verify experts, not to W=0 as a whole.
AMD lists 128 MB Infinity Cache for the 6900 XT [S1]; the 771 GB/s figure is this bundle's measured
cache bandwidth [L2].

### What the evidence supports

- The code already groups independent Q/K/V/rel/gate/sink projections, K/V convolutions,
  gain/forget controls, bias-table/KV quantization, and attention/KV commit. “Remove the barrier
  between q/k/v” is already done at `engine.rs:2073-2084`.
- There are only **two `vkCmdPipelineBarrier` call sites**, both in `gpu.rs`: `Rec::sync` and
  `Rec::host_barrier`. The problem is the number of full dependency epochs created by
  `Rec::dispatch`, `dispatch_indirect`, `copy`, `fill`, and `group_end`, not a large collection of
  hand-written barriers in `engine.rs`.
- `cq` and `tq` are two queues from the **same compute-only family**, not compute plus SDMA
  (`gpu.rs:182-191,236-237`). There are no semaphores, ownership transfers, or concurrent-sharing
  buffers. Merely submitting “async” work to `tq` does not create an independent memory engine.
- The current down-expert G=36 tail problem is already fixed: `RPW=16`, `LPR=4`, exactly nine
  group iterations (`gpu.rs:587-602`, `mmv6.comp:281-355`). Do not spend another session on that
  old tail hypothesis.
- Grouped `mmv7_moe` is already at the verify roofline for genuine batches, but is forbidden for
  spec=2 because its reduction order differs from solo decode [L6]. The dedup design below keeps
  `mmv6`'s per-row order instead of weakening the gate.

### Savings envelope

These are planning estimates, not measurements. “Graph” includes barrier-epoch removal, dispatch
front-end cost, and overlap; it is not additive with a separate claim to remove all 3.02 ms.

| workstream | planning-point saving | aggressive ceiling | confidence |
|---|---:|---:|---|
| P1 dependency-graph reorder + copy batching | 0.25 ms | 0.45 ms | high: exact hazard analysis, bit-preserving |
| P2 tiny-dispatch consolidation and kernel parallelism | 1.50 ms | 2.20 ms | medium: several independent changes |
| P3 dense K-split with consumer-side reduction | 1.20 ms | 1.80 ms | medium: changes dense FP order |
| P4 ungrouped MoE bandwidth retune | 0.80 ms | 1.10 ms | medium: current gap is measured, mechanism needs profiling |
| P6 producer/consumer epilogue fusion | 0.25 ms | 0.45 ms | low-medium: implementation and exactness risk |
| **W=0 total** | **4.00 ms → 12.30 ms wall** | **6.00 ms → 10.30 ms wall** | does **not** earn 75% |

The 75% case requires the upper end of every row **plus** approximately 1.85 ms of additional dense
or graph improvement not yet supported by a kernel-level measurement. Treat 8.45 ms as a go/no-go
experiment, not a delivery promise. A 90% claim would require 9.26 ms of savings while leaving only
0.70 ms above the byte floor for 48 serial layer visits, attention, norms, routing, convolutions,
and submission. That is not consistent with the present graph.

---

## 1. Barrier and submission audit

### 1.1 Every barrier-producing path

| site | actual behavior | hot-path consequence | disposition |
|---|---|---|---|
| `gpu.rs:748-750` `Rec::barrier` | only sets `pending=true` | deferred barrier is emitted before the next command | keep |
| `gpu.rs:755-781` `Rec::sync` | global `VkMemoryBarrier`; src `COMPUTE\|TRANSFER`; dst `COMPUTE\|TRANSFER\|DRAW_INDIRECT`; src shader/transfer write; dst shader RW, transfer RW, indirect read | one blanket execution + availability + visibility edge across all memory | replace selected edges with explicit hazard epochs; do not blindly narrow |
| `gpu.rs:792-813` `dispatch` | calls `sync`; outside a group, arms another barrier | every ungrouped dispatch creates a full drain before the next command | fuse or group only independent work |
| `gpu.rs:839-853` `dispatch_indirect` | calls `sync`, then **always** barriers | cannot currently participate in a group | retain for `qsa_union`, `attn3`, MoE indirect args |
| `gpu.rs:855-876` `copy` / `copy_at` | calls `sync`, then always barriers | residual/bank/tap copies serialize otherwise independent work | add grouped-copy support for proven disjoint copies |
| `gpu.rs:879-884` `fill` | calls `sync`, then always barriers | router-fused `rdone` clear and debug fills serialize | keep; router relay can avoid per-visit fill |
| `gpu.rs:887-904` `host_barrier` | shader/transfer writes → `HOST_READ` | required before mapped readback | one per submission; not the 3.02 ms problem |
| `gpu.rs:906-910` `Rec::end` | always emits `host_barrier` | final submission boundary | keep |
| `gpu.rs:815-836` `maybe_step` | host barrier + end + submit + fence wait after every dispatch | catastrophic if enabled | debug only; never a speed path |
| `gpu.rs:931-947` `submit` / `submit_many` | one queue, one fence, no semaphores | fewer submits help CPU/front-end, but do not overlap dependent compute | already one submit for normal decode and device-handoff rounds |
| `engine.rs:1448,1453` | explicit barriers around prefill split-K `gemm2`/`ksum` and scratch reuse | not W=0 decode | keep; model the same rule in decode K-split |
| `engine.rs:2290` | explicit barrier before indirect `attn_qsa_u` | protects `INDIRECT_COMMAND_READ` | mandatory |

There is no `vkCmdPipelineBarrier2` use. `VK_KHR_synchronization2` is not requested by the device
setup; enabling it is an API cleanup, not a bandwidth optimization.

### 1.2 Existing groups and their safety

| group | dispatches | why safe / required boundary |
|---|---|---|
| `L1071`, `engine.rs:2073-2084` | q, rel, gate, sink, k, v, full-layer kdyn/vdyn | read immutable norm rows and weights; write disjoint outputs |
| `L1088`, `engine.rs:2090-2093` | conv K + conv V | disjoint input/output/state channel ranges; both finish before `qkvr` |
| `L1117`, `engine.rs:2164-2188` | reltab + kvq + optional kv_tail | reltab reads r/sink; kvq/kv_tail read k/v; outputs are disjoint |
| `L1152`, `engine.rs:2340-2445` | attention + optional kv_commit | commit writes cells `>= base`; attention reads `< base` and batch planes. SWA grouping is guarded by `n+1024 <= RING`; keep that guard |
| `L1286`, `engine.rs:2613-2646` | batched ctrl pre-norms | independent norm destinations, or one shared norm broadcast deliberately |
| `L1293`, `engine.rs:2647-2668` | ctrl_down projections | independent cgate destinations |
| `ctrl_post`, `engine.rs:2673-2709` | fused gain/forget/gate, optionally packed z=3 | per-item arithmetic is unchanged; all read cgate and write distinct destinations |
| `ctrl_norm`, `engine.rs:2713-2721` | up to three post norms | independent rows |
| `L1299d`, `engine.rs:2729-2737` | legacy gain + forget | safe on decode; prefill race is why the default uses `ctrl_post` |
| `L1306`, `engine.rs:2739-2747` | legacy gate application | independent controls |
| `L842/L847`, `engine.rs:1721-1730` | up to two mix_a phases, then two mix_b phases | each mix has its own partial buffer; phase B needs all phase-A partials |

The examples in the request are therefore partly already implemented: Q/K/V/rel/gate/sink and
conv_k/conv_v already run without barriers between them. The remaining opportunity is to move
**currently serial stages into the same safe epoch**, not to delete an existing q/k/v barrier.

### 1.3 Hazard matrix for new concurrency

| proposed overlap | verdict | condition |
|---|---|---|
| q/rel/gate/sink with each other | already safe | `L1071` |
| k/v with each other | already safe | `L1071` |
| conv_k with conv_v | already safe | `L1088`; disjoint `coff` and state ranges |
| ctrl_gain with ctrl_forget | already safe on decode | default `ctrl_post` is stronger; do not re-enable for prefill |
| `qsa_q` with Q/K/V/rel/gate/sink projections | safe | reads `nrm[0]`, writes only `qi` |
| `qsa_k` KBs with projections and `qsa_q` | safe | reads `nrm[1]` and **old** QSA tail `kt`; writes only `kps` |
| `qsa_k` KBf + KT with conv_k/conv_v | safe after KBs | KBf reads `kps`, writes `kc`; KT reads `nrm[1]`, writes `kt`; conv reads projection outputs |
| `qkvr` + `qsa_score` | safe after the preceding epoch | score reads `qi`/`kc`, not q/k/v/r (`qsa_score.comp:21-27,97-107`) |
| reltab + kvq + kv_tail after `qkvr` | required ordering | reltab reads clipped r; kvq/kv_tail read clipped/rotated k/v |
| attention + `qsa_sel` + kv_commit | safe on full slots | sel reads finalized scores; attention reads q/tab/bkv; commit writes `>= base`. Keep SWA ring guard |
| attn_output with saving the layer-input residual block | safe | projection writes `opre`; copy reads `x`; post-conv is the next writer of `x` |
| prelude/bank copies with each other | safe | disjoint source/destination slices; restore into `x` remains ordered after producers |
| KBs with KT | **unsafe** | KT overwrites the old tail KBs must read (`qsa_k.comp:16-18,74-104`) |
| next visit with current post-conv | **unsafe** | next visit consumes the residual `x` written by current post-conv |
| gate_up with down/SiTU consumer | **unsafe** | down reads SiTU output |
| `qsa_union` with indirect gather | **unsafe** | gather consumes indirect arguments |
| two split-K writers sharing `gsplit` without a drain | **unsafe** | scratch reuse WAR/WAW hazard |

### 1.4 P1: concrete QSA-aware schedule

For a full QSA visit with the sliced decode append, replace the current serial order with five epochs:

```text
A  projections + qsa_q + qsa_k(KBs)
   barrier
B  conv_k + conv_v + qsa_k(KBf) + qsa_k(KT)
   barrier
C  qkvr + qsa_score
   barrier
D  reltab + kvq + kv_tail + qsa_sel
   barrier
E  attention + kv_commit
   barrier
F  attn_merge / attn_qsa / attn_qsa_merge as today
```

For non-QSA visits, A is projections, B is K/V conv, C is `qkvr`, D is reltab/kvq/kv_tail, and E
is attention/commit: the same five dependency epochs as today. `qkvr → reltab` is **not** removable,
because qkvr clips r in place and reltab must read the clipped value. For D-UNION, D contains
`qsa_sel`, then the existing union barrier and indirect gather remain; do not merge the gather with
its argument producer.

Expected barrier-epoch reduction:

- 8 full visits with the deep QSA chain: approximately 11 epochs → 5, saving ~6 each = **48**.
- The same 8 full visits with shallow QSA bypass: ~8 epochs → 5, saving ~3 each = **24**.
- Layer-input residual copies grouped with attn_output: **8**.
- Prelude/bank copies batched: approximately **3**. Deep and shallow QSA rows are alternatives, not additive.

About **59 fewer full barriers/step** on the deep-QSA path, or **35** with shallow QSA bypass. At
the observed 3.02 ms / roughly 1,000 barrier epochs (~3 µs/epoch), the direct saving is
~0.10–0.18 ms; overlapping QSA weight reads with projections/conv/qkvr is worth another
~0.05–0.15 ms. **Planning point: 0.25 ms; ceiling: 0.45 ms.**

This is bit-preserving if no shader arithmetic moves. Verification must compare final logits and
all KV/conv/QSA state bit-for-bit, not only check for NaNs.

### 1.5 Fine-grained and split barriers: useful, but not the main win

The current barrier is global because `Rec` does not track resources. A correct resource-aware
recorder would carry a small write/read set per dispatch and emit only the dependency actually
needed:

- compute→compute RAW: `COMPUTE_SHADER/SHADER_WRITE → COMPUTE_SHADER/SHADER_READ`;
- scratch reuse WAR: execution dependency only; no availability/visibility flags are required [S3];
- indirect producer→consumer: add `DRAW_INDIRECT/INDIRECT_COMMAND_READ`;
- transfer paths: split transfer and compute barriers rather than putting both in every edge;
- host readback: keep the existing `HOST_READ` barrier.

However, Khronos's synchronization examples explicitly note that a global memory barrier is often
more efficient than many per-resource barriers [S3]. Use buffer barriers only where a few large
resources can be named precisely; do not generate hundreds of range barriers from arena
suballocations. Also retain at least 64 B trailing allocation slack [L7].

A prior stage-exact variant saved nothing measurable and coincided with RADV compute-ring hangs
(`gpu.rs:752-754`, LOG L-016). **Do not repeat that experiment without synchronization validation
and a minimal hang repro.** Budget 0–0.10 ms for mask refinement; the schedule change above is the
bankable part.

### 1.6 Async compute verdict

Vulkan permits commands on a queue to start in submission order and overlap in execution [S2], but
cross-queue overlap requires real queue synchronization and resource-lifetime ownership. AMD also
warns that async queues share CUs, caches, and bandwidth, and that small dispatches are usually
better as pipelined compute [S4][S5].

This engine has one compute family and no semaphore plumbing. Two queues in that family are not a
second DRAM path. For bandwidth-bound MoE, async compute would only make two bandwidth consumers
fight each other. **Do not prioritize async compute.** Revisit only for compute-vs-true-SDMA overlap
if RADV exposes a dedicated transfer queue; the current `tq` is not evidence of that.

---

## 2. P2: consolidate tiny dispatches without the one-WG-per-row trap

The dead end is not “fusion”; it is fusion that reduces n=1 to one workgroup per row while holding
wide rows in registers. The rejected depth mix did exactly that: 2.22 ms versus 0.98–1.09 ms for
the split version [L8]. Every proposal below preserves or increases the number of independent
workgroups.

### 2.1 Short convolutions: fuse K/V, split channels across more WGs

Current `conv.comp` uses 256 threads and `grid.x=ceil(ch/256)`: only 4 WGs for K/V and 9 for the
2304-channel post convs. At 192 dispatches/step the measured cost is 0.74 ms for ~5 MB of weights.

Implementation:

1. Add a K/V conv specialization with `grid.z=2`; item 0 is K, item 1 is V. Keep separate
   `coff`, weights, dynamic taps, output and normalization in the push block.
2. Use `local_size_x=64` for the n≤64 mode-2 path. K/V become 16 WGs each before z packing and
   36 WGs for each 2304-channel post conv. Total active threads are unchanged; waves are
   distributed over more CUs/SIMDs instead of four waves locked into one WG.
3. Preserve `conv_out` and `commit` expression order exactly, including the eight routed-expert
   terms in `xin` and the `hist` layout used by speculative rewind.
4. Keep post-attn and post-FFN conv separate: attention/MoE lies between them. Fusing those would
   violate the real dependency, not optimize it.

Dispatch count: **192 → 144** (−48). Workgroups: ~1,248 → ~4,992 per step at n=1, with the same
thread count. Expected conv time **0.74 → 0.30–0.40 ms**, saving **0.34–0.44 ms**.

Do not fuse SiTU into down staging; that gfx803 attempt recomputed transcendentals per down row
[L9]. The current gate_up SiTU epilogue computes each element once and is the correct fusion.

### 2.2 Router: split K, not top-k precision

The router is 128 output rows and ~56.6 MB/step. The current F32 `mmv` choice has too little
parallelism; `router_fused` removes a dispatch but measured slower and remains opt-in [L10].

Implement a two-dispatch replacement with the same dispatch count as today:

```text
router_splitk: grid.x = 128 * KS, KS in {2,4}
  each WG computes one expert logit over a fixed contiguous K slice
  writes partial[ks][expert]
barrier
router_finish_ksum:
  each WG sums KS partials in slice order, then runs router.comp's
  f32 sigmoid/bias/top-k and publishes ids/rw in the existing rank order
```

Use `KS=2` first, then 4. Keep all routing math f32; f16 routing is a known top-k instability
[L11]. This raises router waves from 128 to 256/512 without changing the model or adding a dispatch.
A single shared `ksum` scratch is safe because the second dispatch drains it before reuse.

Expected router time **0.59 → 0.20–0.30 ms**, saving **0.29–0.39 ms**. Risk is discrete routing:
K-split changes logits and can flip near ties. Keep behind a toggle; require KL/top-1/NLL gates and
spec-check. If any committed stream changes, reject it rather than relaxing tolerance.

### 2.3 Depth mix: more, smaller slices; keep two phases

Current mix_a/mix_b use nine 256-thread WGs per row. Replace with **72 32-thread WGs per row**
for decode only:

- each WG owns 32 adjacent channels;
- mix_a keeps the same 60 products and subgroup reduction, writes `part[row][slice][60]`;
- mix_b sums 72 partials in slice order, computes the same softmax/Gram coefficients, and writes
  its 32-channel output slice;
- keep mix_a and mix_b as separate dispatches. A one-pass row-wide kernel is the rejected design;
- use a mix-only `requiredSubgroupSize=32` pipeline. `Gpu::pipe` currently forces wave64
  (`gpu.rs:414-419`), so this needs an explicit pipeline option; do not wave32 mmv6;
- do not use a polling grid barrier. The measured 36-WG grid barrier costs 53.25 µs per phase [L2].

This raises independent WGs from 9 to 72 per mix without holding nine slices in registers. It changes
the reduction tree, so it is not bit-identical to the old W=0 path. It is, however, row-count
independent, which is the required property for W=0 versus verify consistency.

Expected mix time **0.85 → 0.55–0.70 ms**, saving **0.15–0.30 ms**. The extra partial reads are
~17 KB/row versus ~55 KB/row of state reads; measure L2 traffic to ensure the increased parallelism
actually pays.

### 2.4 Batch all loop-message mixes at pass entry

On passes 2–3, every `loop_msg_query` reads the same saved bank (`bank_b12`, `bank_out`). Today each
layer writes the shared four-query `msgs` buffer just before use. For decode-sized batches:

1. Allocate 12 × 4 × `decode_cap × D` f32 message rows, where `decode_cap` is the maximum n≤16
   verify/decode bucket, not `NMAX=1024`. At n=16 this is ~7.1 MB.
2. At the start of each core pass, run itemized mix_a/mix_b over all 12 layer queries in one
   dispatch per phase (`grid.z=12`), writing per-layer message buffers.
3. Consume those immutable buffers in the existing visit order. Pass 3 uses the newly saved bank,
   so its precompute remains after pass 2's bank update.
4. Keep the arithmetic and partial layout identical to `mix_a.comp`/`mix_b.comp`.

This replaces 12 independent message items per pass with one batched item set. If `rq` is absent,
the physical dispatch count falls by ~22 per pass (~44 total). If `rq` is present, the existing
`mixes([msg_mix, am])` already shares phase dispatches: precompute adds two dispatches per pass
while removing message work from each visit's critical path. Count `rq.is_some()` before estimating
dispatch savings; the latency case must win on wall time, not dispatch count. Expected saving is
**0.15–0.25 ms**, mostly latency rather than bytes. Exact allocation accounting is mandatory; the
16 GiB card cannot afford an `NMAX`-sized version.

### 2.5 Controls and projection packing

- `ctrl_down_packed` and `ctrl_post_packed` already exist and are bit-exact, but measured
  wall-neutral because the original dispatches were inside barrier-free groups. The owner's 240
  ctrl/down/post dispatches plus 48 norms give the static 288 total; packed down/post removes 96
  dispatches, reducing the total to ~192. Expected additional whole-step gain **0–0.15 ms**. Do not
  claim a large win from dispatch count alone.
- Add two projection uber-dispatches:
  - one for q/rel/gate/sink, all reading `nrm[0]`;
  - one for k/v, plus kdyn/vdyn on full layers, reading `nrm[1..3]`.
  Flatten per-tensor row tiles into `grid.x` so small rel/sink tensors do not leave a large empty
  grid. This reduces 304 projection dispatches to 96 (**−208**) without changing the existing
  group barrier. Keep format dispatch uniform per WG and inspect instruction-cache/register cost.
  Expected saving **0.15–0.30 ms**.

Norm splitting is lower priority: `rmsnorm_n` already batches three norms, and adding a second
dispatch usually costs more than the 1–3 WGs it repairs. Fuse post-control norm into `ctrl_post`
only if the exact 256-thread RMS reduction can be preserved; a two-lane-per-row reduction is not
bit-identical and must not be waved through.

### 2.6 P2 expected result and dispatch target

| change | dispatch delta | expected saving |
|---|---:|---:|
| K/V conv fusion + 64-thread channel tiles | −48 | 0.34–0.44 ms |
| router K-split + fused finish | 0 | 0.29–0.39 ms |
| 72-slice mix | 0 | 0.15–0.30 ms |
| pass-wide message mixes | 0 to ~−44 | 0.15–0.25 ms |
| packed controls | ~−96 | 0–0.15 ms |
| projection uber-dispatches | −208 | 0.15–0.30 ms |
| **total** | **~−352 to ~−396** | **1.08–1.83 ms** |

Planning point: **1.50 ms**. Dispatch count moves from ~1,621 toward ~1,225–1,269; the ~770
tiny-dispatch subset moves toward ~374–418. Most projection/control/conv dispatches were already
inside groups, so their benefit is command processing and scheduling, not deletion of a barrier
between siblings. If every loop layer has `rq`, expect four extra total dispatches from message
precompute and require a measured critical-path win before keeping it.

---

## 3. P3: dense decode from low-wave GEMV to 80–88% bandwidth

### 3.1 Why the previous wave-floor attempt did not work

`CHERRY_DENSE_WGS_MIN` lowered `WAVES`, creating more workgroups but not more waves. It made
`attn_gate` regress from 0.13 to 0.59 ms and the whole step slower [L12]. Repeating that knob with
shape filters is a dead end.

The current tuned choices illustrate the problem:

- q Q8_0, M=3072: `3008` = mmv6, 8 waves/WG, 384 waves/dispatch (~4.8/CU);
- gate Q8_0, M=3072: same shape/choice;
- attn_output Q8_0, K=3072, M=2304: `3004` = 288 waves/dispatch (~3.6/CU).

These values are in the local v19 tune file; the repository tuner is at `CANDIDATES_VERSION=19`
(`tune.rs:99-104`). K-split multiplies waves, unlike the failed WGS-floor trick.

### 3.2 Consumer-side K-split: no extra reduction dispatch

Add `mmv6_ksplit` with `KS∈{2,4}` and a fixed contiguous K range per slice. Start with q/gate/o;
add k/v only after the first gate. Each slice uses the existing `mmv6` row/lane layout and writes
`partial[KS][row]` instead of `y`.

Do **not** add a standalone `ksum` dispatch. Fold the fixed-order slice sum into the real consumer:

| projection | consumer-side reduction |
|---|---|
| q | `qkvr.clip_head` loads `sum_s q_partial[s][row]` before clip/normalize |
| rel | `reltab` or the future inline-bias path performs the same sum |
| gate/sink | `attn_merge` / inline sink handling performs the same sum |
| k/v | `conv.comp` performs the same sum in `xin` |
| o | post-attn conv performs the same sum before taps/residual |

The output buffers grow by KS, but these are only a few hundred KB. `gsplit` capacity and reuse
rules must be checked exactly as in `gemm` (`engine.rs:1418-1454`). One grouped projection epoch
can contain all slices; one barrier then admits all consumers.

Benefits:

- q/gate waves: 384 → 768 (KS=2) or 1,536 (KS=4);
- o waves: 288 → 576 or 1,152;
- no extra dispatch and no full-output round trip;
- consumer reads KS f32 values per output element, negligible beside weight bytes;
- the same KS and slice order are used for every row and every verify width.

### 3.3 Expected dense savings

| component | current | floor @507 | target | expected saving |
|---|---:|---:|---:|---:|
| q + gate group | q alone 1.66–1.98 ms; gate shares the group | 1.317 ms | 80–85% BW | 0.6–1.0 ms |
| k/v/rel/sink | partially hidden in projection group | included in 1.876 ms dense floor | 80–85% BW | 0.1–0.3 ms |
| attn_output | 1.03 ms | 0.695 ms | 0.78–0.82 ms | 0.21–0.25 ms |
| **P3 total** |  |  |  | **0.9–1.55 ms** |

Planning point: **1.20 ms; ceiling: 1.80 ms** if the whole projection group, not just q's timestamp,
improves. Use whole-group wall time for adoption; individual tags overlap and cannot be summed.

K-split changes floating-point accumulation order. It is not bit-identical to old W=0 logits. It is
batch-shape invariant, so W=0 versus verify can still be bit-consistent, but the KL and spec-check
gates remain mandatory. If the contract requires old-logit bit identity, reject dense K-split and
keep only the exact MoE work.

---

## 4. P4: ungrouped MoE bandwidth from 65–68% to 80–88%

### 4.1 Do not repeat the old tail/grid story

For gate_up, `SITU=1` uses `RPP=RPW/2`; ff=1152 is exactly covered. For down, K=1152 gives G=36
and `RPW=16/LPR=4`, so every lane executes exactly nine groups. There is no fifth-iteration tail to
fix in these shapes. Grouped `mmv7_moe` waves=4 is also already tuned and at the roofline [L6].

The ungrouped mmv6 gap is therefore in per-byte work and memory/LDS pipeline structure, not grid
coverage. Current v19 choices use large WGs (`3004/3008`) and fixed `XLDS=2`; the tuner does not
explore `XLDS=0`, `UNR=1`, or `WAVES=16` (`gpu.rs:623-638`, `tune.rs:165-175`).

### 4.2 Candidate matrix

Add candidates without removing mmv3/mmv4 (the restricted warm-cache candidate set already lost
0.2–0.3 ms/step [L13]):

| knob | values | reason |
|---|---|---|
| `WAVES` | 1,2,4,8,16 | 16 rows/wave-equivalent amortization of x/codebook setup; 1024-thread WG is the hardware bound |
| `XLDS` | 0,2 | no activation staging removes ~9.5 KB LDS + a WG barrier; staging may still win for large WGs |
| `UNR` | 0,1 | rolled versus unrolled superblock loop; inspect code size and spills |
| `TLDS` | 0,1 where legal | existing choice; keep both for IQ2/IQ3 |
| persistent rows | off, 2 row tiles/WG | reuse x/codebook across another row tile without a grid barrier |

Selection must use the real dispatch schedule and cold/cache-representative traffic. The current
tuner replays the same tensor eight times, which flatters cache-resident candidates. Keep the open
candidate set, but rank with interleaved model-step measurements or rotating real tensors, then
confirm in fresh processes. Bump `CANDIDATES_VERSION` and the replay key so stale choices cannot be
replayed.

Do not retry:

- unaligned dword/dwordx2 IQ field loads as a primary fix (mixed +3–5% / −9% result [L14]);
- the 256-entry LDS sign-mask table (gfx803 bank-conflict dead end [L15]);
- wave-private superblock staging (lost to direct mmv6 loads [L16]);
- f16 accumulate as a bandwidth fix (prefill result +1%, below gate [L17]);
- grouped mmv7 on spec=2 (bit-identity dead end [L6]).

### 4.3 Expected MoE savings

| kernel | current | floor | target | expected saving |
|---|---:|---:|---:|---:|
| gate_up + SiTU | 2.20 ms | 1.432 ms | 1.62–1.75 ms (82–88%) | 0.45–0.58 ms |
| down | 1.66 ms | 1.131 ms | 1.33–1.41 ms (80–85%) | 0.25–0.33 ms |
| **P4 total** |  |  |  | **0.70–0.91 ms** |

Planning point: **0.80 ms; ceiling: 1.10 ms**. The waves/UNR/XLDS changes preserve per-row FMA order;
they must be bit-identical. Persistent rows must also preserve the group sequence. A candidate that
needs spills, changes the dot order, or wins only in the warm tuner does not ship.

If no candidate reaches 80%, collect RGP L0/L1/L2 hit rates, wave occupancy, VGPR/LDS usage, and
memory-request counts before trying a new layout. “More waves” is not a diagnosis.

---

## 5. P5: bit-exact MoE weight dedup for speculative verify

### 5.1 Why grouped mmv7 cannot be reused

Solo mmv6 computes, per lane:

```text
acc = 0
for g = ib; g < G; g += LPR:
    acc += group_dot(row, g)       # group_dot's internal order is format-specific
acc += subgroupShuffleXor(acc, 4)  # when LPR >= 8
acc += subgroupShuffleXor(acc, 2)  # when LPR >= 4
acc += subgroupShuffleXor(acc, 1)  # when LPR >= 2
write acc * expert_scale           # or paired gate/up SiTU
```

mmv7 accumulates eight vec4 dots into `s`, then adds `s` across 256-key chunks, and uses a different
dequant path. That changes rounding and produced verify argmax flips [L6]. Dedup must share **weight
reads and decoding**, not the reduction tree.

### 5.2 Route table built inside the existing router dispatch

Extend the default `router.comp` with a device-scope count-then-exit relay, using the already-proven
`router_fused` pattern (`router_fused.comp:74-121`):

1. Each row WG publishes its eight `ids` and `rw`, then performs a Device-scope AcquireRelease
   `atomicAdd` on a dedicated `rdone`.
2. The last row WG reads all `n*8` ids and builds:
   - `unique_items[128] = (expert, pair_list_offset, pair_count)`;
   - `pair_list[64]` containing original pair indices grouped by expert;
   - indirect grid arguments for the dedup kernel.
3. It resets `rdone` to zero with Release before exit. No invocation spins or waits for another WG.
4. The barrier already required between router and experts publishes the table. There is no extra
   route dispatch and no per-visit fill.

Use a dedicated `rdone`, initialized once at boot; do not share state with the opt-in fused-router
path. Build the table in original pair order within each expert for reproducibility, even though
pair results are independent. `VK_KHR_vulkan_memory_model` is already enabled; use coherent
cross-WG reads and uniform subgroup operations. The non-uniform `subgroupAdd` dead end [L18] does
not apply here, but its lesson does: no subgroup intrinsic under divergent control.

### 5.3 `mmv6_moe_dedup` kernel

Dispatch one workgroup per unique expert, with waves covering output rows. Each wave loads a weight
group once and applies it to every routed pair belonging to that expert.

Gate_up:

- keep `RPW=8/LPR=8` and the exact `group_dot` g/internal order;
- decode one row's raw fields/codebook values once per lane and group;
- keep `acc[MAXR]`, where `MAXR` is specialized to n=2/4/8;
- compute all gate rows for the group first, retain those accumulators, then decode the matching
  up rows and compute their accumulators. This avoids holding both 32-float dequantized weight sets
  live at once;
- perform the same 4/2/1 shuffle sequence separately for gate and up;
- apply the same expert scale and `situ_act` expression; write each original pair's `act` row.

Down:

- keep `RPW=16/LPR=4`, nine group iterations, and the same 2/1 shuffle sequence;
- one raw/dequantized group feeds all pair accumulators;
- write each original pair's `dn` row.

Format-specific exactness rules:

- IQ2/IQ3: cache the decoded non-negative grid vectors and sign indices, then reproduce `gd`'s
  `dot(ga,a)+dot(gb,b)` and the existing `l` accumulation order for each pair;
- Q8_0: cache d and signed q vectors; reproduce the eight-dot `sl` order, then one `d*sl`;
- Q4_K/Q5_K: retain the separate scaled-q and min-offset sums; do **not** pre-subtract mins into
  weights, because that reassociates the expression;
- Q6_K: retain the four `sq` terms and scale accumulation order;
- IQ4_NL/NVFP4: cache decoded codebook vectors/scales but retain the existing half/block order.

The existing post-FFN conv still combines experts by `for (e=0; e<top_k; ++e)` in router rank order
(`conv.comp:25-31`). Because dedup writes each pair's result to the same location and does not
atomically accumulate experts, that final order is unchanged.

### 5.4 Exactness proof and tests

For any pair p and output row r, the new kernel executes the same per-lane sequence of FP operations
as mmv6. The only removed operation is duplicate loading/decoding of identical weight bytes for
another pair. There is no addition between pairs, no atomic expert sum, and no cross-row reduction.
Therefore the source-level FP result is bit-identical, including SiTU and expert scale. ACO may
contract/reassociate expressions, so the bitwise fixtures below—not this source argument alone—are
the adoption gate.

Required fixtures:

| fixture | purpose |
|---|---|
| all 64 pairs choose one expert | maximum reuse, maximum register/loop pressure |
| all experts unique | dedup degenerates to current behavior |
| n=2,4,8 with controlled duplicate counts | route offsets, indirect grid, MAXR specializations |
| every gate_up format 6..9 and down format 10/11 | all model encodings |
| tied routing scores and non-zero expert scales | deterministic ids and scale publication |
| `spec-check` deep/long, widths 0..7 | committed stream must match W=0 with 0 mismatches |

First compare raw `gu`/`act`/`dn` buffers bit-for-bit against n=1 rows. Only then run logits and
spec-check. A token-stream pass alone is insufficient: near ties can hide numerical drift.

### 5.5 Expected verify savings

The audit's exact unique-expectation table gives:

| n | pairs | E[unique] | no-dedup bytes | dedup bytes | logical ceiling @507 | expected realized saving |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 32 | 28.4 | 7.110 GB | 6.527 GB | 1.150 ms/round | 0.3–0.7 ms/round |
| 8 | 64 | 50.5 | 12.307 GB | 10.117 GB | 4.320 ms/round | 1.0–2.5 ms/round |

At n=4 the original per-visit expert working set is ~58 MB, already below the 128 MB cache, so
many duplicate reads are L2 hits. At n=8 the original gate_up set is ~121 MB and thrashes once
other traffic is included; dedup reduces it to ~95 MB and should convert more duplicate reads into
real DRAM savings. If RGP shows the n=8 duplicates are predominantly DRAM misses, move the expected
saving toward 3–4 ms/round. If they are L2 hits, keep the conservative range.

Enable first for n≥4. n=2 has only ~0.5% expected logical duplicate reduction and may not repay the
extra accumulators/indirect setup, although the kernel remains correct there.

---

## 6. P6: remaining exact epilogue fusions

These are the only additional graph reductions with a real producer/consumer contract:

1. **Fuse qkvr/reltab into their consumers on the standard attn3 path.** Move Q clip/normalize into
   `attn3` using one 64-lane subgroup per query head; move R clip plus the 16-term relative-bias dot
   into the attention WG; move K/V clip/normalize/rotation into the K/V conv WGs. Use `subgroupAdd`
   directly where qkvr previously had one subgroup, not `wg_sum` across a larger WG. A 64-channel
   conv WG may redundantly evaluate its 128-dim head norm/rotation and write only its half; that
   duplicates a few KB, not expert weights. This can remove up to 80 kernel executions across 40
   non-QSA layer visits. Keep both fallback kernels for prefill, attn2, and QSA until converted. Expected
   **0.15–0.30 ms**.
2. **Fuse attention-input RMS norm into projection setup.** Each projection WG already stages x.
   Compute the norm once per WG with the same 256-thread reduction layout, then stage normalized x.
   This removes 48 norm dispatches but redundantly computes the norm across row tiles. Use only if
   the projection WG is 256 threads and the measured norm overhead is <2% of projection time.
   Expected **0.05–0.15 ms**; otherwise reject.
3. **Delay the final host barrier where no mapped readback is needed.** Normal candidate decode
   already keeps logits in VRAM until the small candidate readback. A fence-only path still needs a
   correctly scoped host-visible write; do not remove synchronization speculatively. Expected ~0;
   this is a CPU-latency cleanup, not a roofline lever.

Expected combined P6 saving: **0.20–0.45 ms**. The summary uses 0.25 ms as its planning point and
0.45 ms as a conditional ceiling if the consumer fusions work without regressions. Even the stretch
case leaves the 75% target short on current evidence.


## 7. Prioritized execution order and gates

| priority | change | expected W=0 saving | correctness risk | keep gate |
|---:|---|---:|---|---|
| P0 | barrier/submit/cache instrumentation | 0 | none | establishes attributable baseline |
| P1 | QSA five-epoch schedule + grouped copies | 0.25 ms | medium: hazards | bit-identical logits/KV/conv/QSA state |
| P2a | conv K/V fusion + 64-thread tiles | 0.39 ms | low | bit-identical conv + rewind state |
| P2b | pass-wide message mixes | 0.20 ms | medium: buffer lifetime | bit-identical messages/logits |
| P2c | mix 72×32 and projection packing | 0.25–0.60 ms | medium | KL/spec for mix; bit identity for packing |
| P2d | router K-split | 0.34 ms | high: routing flips | KL/top-1/NLL + spec-check |
| P5 | exact MoE dedup for n≥4 verify | n4 0.3–0.7; n8 1.0–2.5 ms/round | high but provable | raw tensors bitwise + 0 spec mismatches |
| P3 | dense K-split/consumer reduction | 1.20 ms | medium-high: FP order | KL + shape invariance + spec-check |
| P4 | MoE candidate expansion/cold ranking | 0.80 ms | low for exact knobs | bit-identical + ≥0.30 ms whole-step win |
| P6 | qkvr/reltab consumer fusion + norm epilogue | 0.20–0.45 ms | medium | bit-identical or full KL/spec gate |

Run each arm behind a ledger toggle. Do not combine all arms in the first timing run; interaction
changes cache behavior and makes a regression impossible to attribute.

### P0 instrumentation requirements

Before claiming any part of the 3.02 ms:

- timestamps immediately before and after `Rec::sync`, plus dispatch start/end and final fence;
- host `Instant` around `queue_submit`, fence wait, candidate readback, and sampling;
- barrier count and dispatch count per recorded command buffer;
- RGP cache counters (L0/L1/L2), wave occupancy, VGPR/LDS usage, and DRAM bytes for q/gate/o,
  gate_up/down, router, and n=8 verify;
- fresh-process, clock-stable, interleaved A/B blocks; service stopped and exclusive GPU access;
- `AUX_NO_REPLAY=1` or `AUX_PROF=1` for every in-process arm sweep [L19].

Do not use the sum of overlapping `AUX_PROF` tags as a step time. The audit and LOG explicitly warn
that tags overlap inside groups and profiler sums vary across sessions [L1].

### Correctness gates

1. **G0 sync:** synchronization validation clean; no GPUVM fault, ring reset, device loss, or TDR.
2. **G1 kernel:** exact or stated-tolerance comparison against an independent reference; non-finite
   values fail. Dedup and “exact” knobs require bitwise equality.
3. **G2 quality:** existing engine gate: KL ≤ 0.0188 (2× 0.0094 reference self-noise), top-1 ≥96%,
   NLL delta ≤0.02, zero non-finite. Any routing/dense reduction change uses this gate.
4. **G3 speculation:** `spec-check` deep and long, widths 0..7, **0 committed mismatches** and
   identical acceptance lengths. Compare max logit drift to the current baseline; QSA already has
   a documented batch-shaped drift, so do not confuse a pre-existing nonzero drift with a new MoE
   regression.
5. **G4 state:** KV pages/tail/seals, conv state/history/rewind, loop banks, and QSA frontier/state
   bit-identical where the change claims exactness.
6. **G5 speed:** ≥0.30 ms whole-step improvement or ≥3% on the target cell, no >1% regression on
   the other decode/verify shapes. Report wall and GPU time separately.

### Dead-end checklist for implementers

- No one-WG-per-row “fused” mix/norm that holds wide rows in registers.
- No grouped mmv7 or changed expert reduction on spec=2.
- No `CHERRY_DENSE_WGS_MIN` repeat; K-split must increase waves.
- No grid polling barrier; measured cost is ~53 µs/phase.
- No replay-cache-as-speed-fix; it already exists.
- No stage-exact barrier rerun without a root cause for the L-016 hangs.
- No f16 router, unaligned-load campaign, LDS sign-mask table, or wave-private staging rerun.
- No QSA row-0 selection sharing; per-row exact selections remain mandatory.
- No aliasing a buffer while any writer still writes it.
- No extra submit as a correctness or speed workaround.

Every implemented attempt gets a `kernel-kb/records/` entry, including failures, and any newly
confirmed dead end goes into `deadends.md`. Bump the tuner/replay versions for every candidate or
shader change.

---

## 8. When to stop chasing 90%

After P1–P4, use this decision table:

| measured W=0 wall | interpretation | action |
|---:|---|---|
| ≤8.45 ms | 75% target met | lock clocks, repeat three fresh-process blocks, then quality/state gates |
| 8.45–10.0 ms | near target | profile only the top two remaining byte-bearing kernels; no broad sweep |
| 10.0–12.0 ms | scheduling-only program landed below target | P6 is worthwhile; 90% remains unjustified |
| >12.0 ms | a planned mechanism did not pay | revert the losing arm; do not stack speculative fusions |

At 10.0 ms the whole step is 63.4% of 507 GB/s. Getting to 7.04 ms would require another 2.96 ms
while removing almost all remaining launch/dependency overhead and raising every large kernel to
near-peak simultaneously. The current head is already ~491.8 GB/s; the remaining bytes cannot be
wished into Infinity Cache. A model/head byte reduction would change the sealed bundle and needs
owner approval; it is not a silent follow-up to this playbook.

**Deliverable claim to use:** “80–88% bandwidth is a kernel-level target for dense/MoE GEMVs;
75% whole-step is a measured stretch gate; 90% whole-step is not supported by the current byte and
dependency graph.”

---

## 9. Sources

### Repository evidence

- [L1] `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-roofline-audit.md`, especially §2, §3, §6, §7.
- [L2] `bespoke-infer/kernel-kb/hardware/gfx1030/membw_and_matvec_baseline.md`.
- [L3] `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/gpu.rs`, queue setup, `Rec`, submit/wait.
- [L4] `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs`, `visit`, `controls`,
  `conv_mode`, `record_into`, `run_cb`, `spec_round_begin`.
- [L5] `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/`, especially `mmv6.comp`,
  `mmv7.comp`, `moe_route.comp`, `router.comp`, `router_fused.comp`, `qsa_k.comp`, `qsa_score.comp`,
  `conv.comp`, `ctrl_post.comp`, `mix_a.comp`, `mix_b.comp`.
- [L6] `bespoke-infer/kernel-kb/records/2026-11-26_mmv7-moe-spec-verify-exemption_attempt02.md`
  and `2026-11-27_mmv7-moe-waves-grid_attempt01.md`.
- [L7] `bespoke-infer/kernel-kb/deadends.md`, 2026-11-24 allocation-slack row.
- [L8] `bespoke-infer/kernel-kb/records/2026-11-25_depth-mix-single-pass_attempt01.md`.
- [L9] `bespoke-infer/kernel-kb/deadends.md`, 2026-11-23 SiTU/down fusion row.
- [L10] `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md`, L-027.
- [L11] `bespoke-infer/kernel-kb/deadends.md`, 2026-11-20 f16 router/indexer row.
- [L12] `bespoke-infer/kernel-kb/deadends.md`, 2026-11-28 `CHERRY_DENSE_WGS_MIN` row.
- [L13] `bespoke-infer/kernel-kb/deadends.md`, 2026-11-25 autotune candidate-filter row.
- [L14] `bespoke-infer/kernel-kb/deadends.md`, 2026-11-23 unaligned-load row.
- [L15] `bespoke-infer/kernel-kb/deadends.md`, 2026-11-23 sign-mask table row.
- [L16] `bespoke-infer/kernel-kb/deadends.md`, 2026-11-23 mmv8 wave-private staging row.
- [L17] `bespoke-infer/kernel-kb/records/2026-11-29_l023c-zero-overhead-f16-moe_attempt01.md`.
- [L18] `bespoke-infer/kernel-kb/deadends.md`, 2026-11-29 non-uniform subgroup row.
- [L19] `bespoke-infer/kernel-kb/deadends.md`, 2026-11-27 replay-cache A/B row.
- [L20] `/home/vene/.cache/cherry-inkling2/tune-03-00.0.json`, v19 entries; local artifact, not
  portable source of truth.

### Primary online sources

- [S1] AMD GPUOpen, RDNA2 hardware table (6900 XT: 128 MB Infinity Cache):
  https://gpuopen.com/rdna2/
- [S2] Khronos, *Understanding Vulkan Synchronization* — in-queue start order versus completion,
  pipeline barriers, events, semaphores, fences:
  https://www.khronos.org/blog/understanding-vulkan-synchronization
- [S3] Khronos Vulkan synchronization examples — RAW/WAR access masks, batching, indirect reads,
  and the note that global barriers can be more efficient than per-resource barriers:
  https://github.khronos.org/Vulkan-Site/guide/latest/synchronization_examples.html
- [S4] AMD GPUOpen, *Leveraging Asynchronous Queues for Concurrent Execution* — shared CU/cache/
  bandwidth resources and workload-size guidance:
  https://gpuopen.com/learn/concurrent-execution-asynchronous-queues/
- [S5] AMD GPUOpen, *RDNA Performance Guide* — barrier drains, submission cost, async-compute
  tradeoffs, coalescing/LDS guidance:
  https://gpuopen.com/learn/rdna-performance-guide/
- [S6] AMD, *RDNA 2 Instruction Set Architecture Reference Guide* — wave64 executes as two
  native wave32 issue passes; LDS/CU/WGP organization and memory clauses:
  https://www.techpowerup.com/gpu-specs/docs/amd-rdna2-isa.pdf
  (AMD's document landing page: https://docs.amd.com/v/u/en-US/rdna2-shader-instruction-set-architecture)
- [S7] Mesa RADV documentation — ACO lowering, command-stream/PM4 submission, wave/VGPR model:
  https://docs.mesa3d.org/drivers/radv.html
- [S8] AMD GPUOpen, RGP 1.10 cache counters — L0/L1/L2 hit/miss and occupancy correlation:
  https://gpuopen.com/learn/rgp1-10/
