# LOG — bespoke-sage-vk (Sage A1.5 engine, CHERRY)

> Append-only progress artifact (DESIGN §5.4a). One entry per finished step.

## L-001 · S1 scaffolding: the core exists, decodes at the old engine's speed

- **Date:** 2026-11-14
- **Change:** `cores/cherry-sage-vulkan` (binary: `serve`, `gen`, `forward`) plus this engine crate, which wraps the
  pre-core `SagePipeline` from `crates/vulkan` for now. Workspace members updated. Shell config
  `configs/shell-cherry-sage.toml` and launcher `tools/sage-shell.sh`.
- **Setup:** CHERRY, RX 6900 XT, `Sage-A1.5-exl3-4.0bpw`, `--expert-gib 10`.
- **Result:**
  - Load 87.9 s (6760 experts in VRAM, 3480 in host memory, VRAM budget 12.00 / 15.34 GiB).
  - Greedy `gen`, 24 tokens, ctx 4096: **21.98 ms/token** (includes the cold first step after reset).
  - `forward` on seven corpus cases (1,981 positions), 45–48 t/s: 0 non-finite.
  - KL vs the CPU reference forward of the same checkpoint (`bespoke ref-forward`, 4 threads, 1.54 s per position):
    all 0.004431, top-1 0.9854, EAR 0.98579. Per case 0.0003–0.0034, except `structured_257` at 0.0193.
  - **Wrapper identity:** `bespoke vk-forward` (pre-core engine) vs this core on the same seven cases: KL **0.000000**
    everywhere, top-1 1.0000, EAR 1.00000. The core is bit-faithful to the engine it wraps.
  - So `structured_257`'s 0.0193 is CPU-vs-GPU numerics, not a wrapper defect. The pre-core engine reads 684
    dispatches per token and 19.9–20.3 ms/token median (50 t/s); the core's per-case mean is 21.4 ms because it
    includes the cold first step.
- **Verdict:** ADOPTED (scaffolding, S1 gate passed).
- **Why:** the flow is in place before any new kernel work; the KL set is now an oracle that can catch a regression.
- **Reopen if:** a later change moves the KL or breaks the old/new identity.
- **Note:** the reference forward is 70× slower than the GPU (1.54 s/position), so the oracle set stays small.

## L-002 · S4: KV cache as K f16 / V int8-p32, 262k fits

- **Date:** 2026-11-14
- **Why:** the owner's context target is 262,144. The cache was f32: 10.0 GiB at 262k, which does not fit beside the
  experts on a 16 GiB card.
- **Change:** `attn_prep` / `p_attn_prep` write K as f16 (2 dims per uint) and V as int8 (4 dims per uint, one f32
  scale per 32 dims); `attn_partial` / `p_attn` read the same. Prep-shader push constants raised to 112 / 120 bytes.
- **Rejected first cut:** int8 for both K and V, one scale per 32 dims. KL against the f32 arm **0.0130** (macro),
  `structured_257` 0.0827. K drives the softmax through an exponential, so its error does not average out; V's does.
- **Result (K f16 / V int8):** KL against the f32 arm **0.005603** (1,981 positions), top-1 0.9803, EAR 0.98437.
  Per case 0.0003–0.0034, `structured_257` 0.0266. Zero non-finite, 46–48 t/s on the forward path, unchanged.
- **Size:** 4.0 GiB at 262,144 (K 2.68 + V 1.34 + scales 0.017) against 10.0 GiB f32, and 1.0 GiB at 65,536.
- **Verdict:** ADOPTED.
- **Reopen if:** a 262k run needs the last 2 GiB of expert capacity back, or a finer V scale (per 16) buys real KL.
- **Cost:** at 262k the cache leaves about 8 GiB for experts instead of 10, so residency falls from ~6,760 to ~5,400
  experts of 10,240.

## L-003 · Benchmark at depth: routing-counts placement is worth 28 %

- **Date:** 2026-11-14
- **Setup:** CHERRY, `Sage-A1.5-exl3-4.0bpw`, ctx 262,144, `--expert-gib 9`, prompt = the model card (7,183 tokens),
  128 tokens generated, 3 repetitions, median of the per-rep means.
- **Result:** `--expert-counts sage-route-counts-junkinfer-26k.json` **18.88 ms/token = 53.0 t/s** (6,084 experts
  resident); no counts **24.20 ms/token = 41.3 t/s** (6,080 resident). Placement alone, at equal residency: −22 % per
  token.
- **Why:** the profile puts the hot experts in VRAM, so fewer verify/decode steps wait on PCIe.
- **Caveat:** a short prompt measured 11.76 ms/token (85 t/s) earlier — that is a 64-token sample with almost no KV.
  At 7k depth the honest number is 53 t/s.
- **Verdict:** ADOPTED for the serving config.
- **Next:** 80 t/s needs less traffic per token, not better placement. Speculation (S3) is the lever.

## L-004 · VRAM accounting: the 262k cache costs 28 %, and the heap was silently over-subscribed

- **Date:** 2026-11-14
- **Finding 1 (context, at equal residency):** ctx 32,768 and 65,536 with 7,436 experts both give **13.85 ms/token
  (72.2 t/s)**; ctx 262,144 with the same 7,436 experts gives **18.45 ms/token (54.2 t/s)**. Same expert count, same
  prompt depth, same KV bytes touched — so the drop is not read volume.
- **Finding 2 (my own error):** at 262k, 4 GiB of KV + 11 GiB of experts + 2.9 GB of weights = 18.6 GB on a 15.35 GiB
  budget. The device heap was over-subscribed and the driver paged buffers to system memory. `check_vram` printed the
  warning at load and I filtered it out of the logs.
- **Change:** `load_experts` now loads hottest-first and queries `VK_EXT_memory_budget` per expert. `expert-vram-gib`
  became an upper bound: the engine stops admitting to VRAM when the heap is within 512 MiB of its budget.
- **Result with the clamp**, ctx 262,144, budget 12 GiB: **15.00 / 15.35 GiB, 5,791 experts resident, 19.25 ms/token
  (51.9 t/s)**. Kept: predictable, no silent paging, no OOM risk. It costs 2 t/s against the over-subscribed run.
- **Reading:** at 262k the cache spends 4 GiB of a 15.35 GiB card, which is ~28 % of decode. Shrinking it further
  (K int8 at per-16 scales, 1.34 GiB) buys roughly +850 experts and does not close the gap.
- **Verdict:** ADOPTED (safety). The 262k target still needs fewer passes per token — S3, the MTP head.

## L-005 · S3 part 1: the MTP head runs and agrees with the main model on 38 % of positions

- **Date:** 2026-11-14
- **Change:** `Engine::mtp_step` — the `mtp.*` tensors loaded into the last stage (fc 2h→h, one attention layer with its
  own KV in the K-f16/V-int8 format, 256 experts + shared expert through the same descriptor path), plus a `rmsnorm`
  pipe for the fc input. New `cherry-sage-vulkan mtp-check` measures top-1 agreement per position.
- **Wiring (found the hard way):**
  - The qkv batch writes each projection into its own row of `ych` floats (desc `yrow` 0/1/2). My first cut packed
    them back to back and under-allocated the buffer — the head then agreed on **0 of 308** positions.
  - The fc input order is **embedding first, hidden second**: `[RMSNorm(emb(x_p)); RMSNorm(h_p)]`. Hidden-first
    agrees on **0 of 382**; embed-first on **146 of 382**.
- **Result:** top-1 agreement against the main model's actual next token, 382 positions of `ja_prose_129` +
  `rust_code_257`: **38.2 %** (arithmetic_65: 35.9 %). Feeding the *next* token's embedding instead predicts two
  ahead at 32 % — so the head's contract is (h_p, emb(x_p)) → x_{p+1}.
- **Not yet done:** the draft + verify loop (verify T ≤ 8 through the prefill path, GDN state committed only for the
  accepted prefix, MTP KV filled during prefill). Until that runs there is no speed number.
- **Verdict:** OPEN (head wired, acceptance measured; the loop decides).
- **Reopen if:** acceptance stays under ~50 % after the KV is warmed over a long context — a 1-layer drafter at 4 bpw
  may simply be this weak.

## L-006 · S3 part 3: MTP speculation is measured and rejected — the verify pass costs what a decode step costs

- **Date:** 2026-11-15
- **Change:** the draft + verify + rewind loop (`spec` subcommand): chained drafts off the head's own hidden, one
  prefill pass over k+1 rows, GPU argmax per row, GDN state saved to a VRAM slot before each verify and reloaded with a
  short replay on partial acceptance. The verify pass itself is exact: 16/16 rows identical to the decode path.
- **Measured per call** (`bench`, 512-token depth, 6,760 experts resident):

  | path                   | cost      |
  |------------------------|-----------|
  | step (decode)          | 24.7 ms   |
  | prefill, 1 row         | 42.2 ms   |
  | verify, 5 rows         | 105.7 ms  |
  | MTP draft step         | 3.4 ms    |

  So one verified row costs **15.9 ms** against 19–25 ms for a plain decode step.
- **Why:** the MoE expert fetch dominates and does not amortise at small T. A batch of 5 rows routes to nearly the same
  expert set as a batch of 1. The 2.58 ms/row I measured on a 7,183-row prefill is not the T≈5 number — at that size
  every expert is touched and the traffic spreads over thousands of rows.
- **Consequence:** even at 100 % acceptance, k=7 yields 8 tokens per ~150 ms = 18.8 ms/token, no better than decode.
  Speculation can only pay when a verified row is much cheaper than a decoded token, which needs batches far larger
  than any plausible draft length.
- **Verdict:** REJECTED. The MTP head stays in the tree (it is exact and costs nothing when unused); the loop does not
  ship as a speed path.
- **Where the remaining time is:** at equal expert residency (7,436), 65k decodes at 13.9 ms/token and 262k at 18.45.
  So roughly **4.5 ms** of the 262k figure is attention over the deeper cache; the other ~14 ms is expert traffic plus
  fixed work. The 83.9 t/s at 65k came with 8,112 experts resident — the gap to 262k is mostly VRAM, not only attention.
- **Consequence for the target:** removing the attention term entirely would leave ~14 ms/token = 71 t/s. 80 t/s at
  262k needs both a cheaper attention path and more experts resident, and the second is a VRAM problem (KV takes 4 of
  15.35 GiB at 262k).
- **Reopen if:** the verify path is rebuilt so that many rows share one expert fetch (batched decode with expert
  pre-gather), which would change the per-row cost structurally.

## L-007 · Depth is the binding cost at 262k, and it is attention

- **Date:** 2026-11-15
- **What was wrong before:** every earlier "262k" number used a ~7k prompt, so it measured a 262k *cache allocation*,
  not 262k of attention. Differences between those runs came from VRAM pressure and expert residency, not depth.
- **Measured** (`gen`, ctx 65536 and identical residency 6,760 VRAM / 3,480 host on both runs):

  | prompt tokens | ms/token | t/s |
  |---|---|---|
  | 676 | 12.08 | 82.8 |
  | 40,623 | 15.93 | 62.8 |

  Slope: **0.096 µs per cached key per token**, i.e. ~9.6 ns per 1,000 keys per layer-token across the 10 dense
  attention layers. Linear in depth, so ~25 ms of added cost at 262,144 keys.
- **Projection:** decode at true 262k depth ≈ 37 ms/token, ~27 t/s. The 80 t/s target needs ≤ 12.5 ms, so attention
  would have to cost almost nothing.
- **Headroom in the kernel:** per layer-token at 262k the QK+PV work is ~4.3 GFLOP; the measured 2.5 ms/layer implies
  ~1.7 TFLOP/s, about 7 % of the card's f16 peak. Compute is not the wall, though — memory is. One token at 262k depth
  reads K (262,144 × 2 kv heads × 256 dims × 2 B = 268 MB) and V (134 MB) per attention layer: **4.0 GB across the 10
  attention layers**, or ~9 ms at the card's realistic 450 GB/s. That is a floor no kernel can go below while every key
  is read.
- **Consequence:** 80 t/s at a true 262k context needs sparse attention (the QSA machinery the plan lists as a
  non-goal), or a shorter context. This is the decision point, not an implementation detail.
- **Confirmation** (`gen`, ctx 262144, 158,837-token prompt, expert_gib 7): **48.12 ms/token, 20.8 t/s**, 4,732 experts
  resident. The attention slope alone predicts 27.3 ms at that depth; the remaining ~21 ms is the shrunken expert heap,
  because a 262k KV cache takes 4 GiB of the 15.35 GiB and evicts ~2,000 expert slots.
- **Corrected depth table** (t/s, same machine, honest about what was actually cached):

  | depth | ms/token | t/s |
  |---|---|---|
  | 676 | 12.08 | 82.8 |
  | 40,623 | 15.93 | 62.8 |
  | 65,536 (extrapolated from the slope) | ~18.3 | ~55 |
  | 158,837 (measured) | 48.12 | 20.8 |
  | 262,144 (extrapolated) | ~58 | ~17 |

  The earlier "83.9 t/s at 65k" was a 7k prompt against a 65k cache — a shallow number, not a 65k-depth number.
- **Two walls, not one:** attention cost grows linearly with depth, and the KV cache steals the VRAM that keeps experts
  resident. A perfect attention kernel alone lands ~28 t/s at 262k because the heap penalty remains. Reaching 80 t/s
  there needs sparse attention *and* a KV cache several times smaller than the current 4 GiB.

## L-008 — Prefill optimization round 1: 371 → 1,046 tok/s (2.8×)

Measured on the 7,183-token model card prompt, ctx 8192, routing-counts placement, one run each. Every row is a single
change from the row above it.

| step | prefill | tok/s | note |
|---|---|---|---|
| baseline shipped config | 19.38 s | 371 | ubatch 256, MoE on `p_gemv_rows`, 32-row GEMM tiles |
| `BESPOKE_UBATCH=2048` | 10.94 s | 657 | 29 ubatches → 4; host-expert PCIe traffic amortised |
| `--expert-gib 11` | 10.26 s | 700 | 7,436 experts resident instead of 4,732 |
| 64-row GEMM tile | 9.87 s | 728 | decode amortised over twice the rows |
| MoE on `p_gemm` not `p_gemv_rows` | 7.95 s | 903 | a GEMV kernel was doing prefill work |
| MoE chunk 32 → 64 rows | **6.87 s** | **1,046** | matches the new tile |

Rejected on measurement, not taste:

| attempt | result | why |
|---|---|---|
| `BESPOKE_UBATCH=4096` | 9.62 s | activation buffers grow; worse than 2048 |
| 128-row GEMM tile | 9.34 s | `acc[16][2]` spills registers, occupancy falls |
| 96-row chunk with a 64-row shader | invalid | would silently drop rows; knob now clamped |

**Correctness:** the restructured GEMM reproduces the pre-optimization output exactly — KL 0.000000, top-1 1.0000 over
all 4,104 rows of `long_4104`. Chunk size does not change the accumulation order within a row, so bit-identity is the
expected result rather than a coincidence.

**Why the ubatch change dominates:** host-resident experts are read straight over PCIe from GTT, not copied into VRAM.
At ubatch 256 a 7,183-token prompt is 29 ubatches, and each one re-reads the ~54 % of experts that live in host memory.
At 2048 it is four passes. This also explains why raising residency afterwards bought only 6 % — once the traffic is
amortised, the bottleneck moves to the GEMM.

**Profile after this round** (6.87 s total, GPU 6.4 s):

| kernel | ms | share |
|---|---|---|
| `p_gemm` (attention projections) | 1,577 | 24 % |
| MoE gate+up | 1,423 | 22 % |
| `p_attn` (causal attention) | 1,097 | 17 % |
| `p_moe` (rotate in/out around MoE) | 771 | 12 % |
| MoE down | 743 | 11 % |
| `p_gdn` | 451 | 7 % |
| `p_dense` | 229 | 3 % |

Note that the MoE gate/up tag is misleading in the profile: while the old gemv path ran, its time was still reported as
`p_moe_gemm_gu`. Read the tags as "the MoE GEMM dispatch", not as the pipeline that actually executed.

## L-009 — The row-tile/chunk coupling bug, and why the harness missed it

The host builds `p_gemm` work items of `mr` rows; the shader computes rows `rg*RPT .. +RPT-1` of its `GEMM_ROWS` tile.
When `mr > GEMM_ROWS` the tail of every chunk is **never written**, and nothing reports it.

- **Symptom:** prefill measured *faster* — 5.80 s against 6.87 s for the same prompt — because it was doing half the
  arithmetic. A silent wrong answer that looks like an optimization is the worst failure mode available here.
- **Why the harness missed it:** `forward` steps the decode path and never dispatches `p_gemm`, so the KL comparison
  against the pre-optimization dump stayed at 0.000000 while prefill was broken. A KL of zero proved the decode path was
  untouched and nothing else. `verify-check` is the gate that matters: it runs the prefill machinery and compares its
  rows against the decode path.
- **Rule:** `mr` must never exceed `GEMM_ROWS`. The knob is clamped, and both work-list builders (`chunks` for the
  attention/GDN projections, `chunks8` for MoE) now read the same `mr`, because a mismatch in either one reintroduces
  the bug.
- **Corollary for measurement:** a prefill number is only meaningful when paired with a correctness check on the same
  configuration. Speed alone cannot distinguish "faster" from "skipped half the work".

## L-010 — Prefill optimization round 2: rejections, one real default, and the ceiling

Round 1 reached 6.84 s for the 7,183-token model card. Round 2 tried to go further and mostly proved where the
ceiling is. Every number below is a single change against the same prompt, one engine at a time.

Accepted:

| change | effect |
|---|---|
| ubatch default 256 → 2048 **in code** | round 1 measured this as an env knob; it is now what the engine does |
| MoE chunk 32 → 64 rows for both builders | the attention/GDN and MoE work lists now share one `mr` |
| host top-k routing: one pass, not k argmax sweeps | 8x fewer comparisons per token; no wall-clock change (the work was hidden behind the GPU queue) |

Rejected on measurement:

| attempt | result | why |
|---|---|---|
| 128-row GEMM tile | 9.34 s | `acc[16][2]` spills registers, occupancy collapses |
| 128-column GEMM tile | 6.57 s / 6.34 s vs 6.84 / 6.66 | wider tile costs more than the LDS savings |
| ubatch 4096 / 4608 | 8.52 s / 8.57 s | activation buffers cross a cliff |
| ubatch 3072 at a 262k cache | 16.76 s vs 7.61 s at 2048 | same cliff, different point |
| adaptive ubatch from free-VRAM accounting | picks 4096 at 8k/11 GiB → 8.52 s | the accounting does not predict the cliff |

The cliff is real and reproducible but its position does not follow from the arithmetic: 4096 fits the budget check at
8k with 11 GiB of experts and still runs 60 % slower, while at 7 GiB of experts it is the fastest option measured. A
fixed 2048 is the only size that behaved well in every configuration tested.

Both tile axes are now at a measured optimum, and the reason is register pressure rather than shared-memory bandwidth.
That kills the obvious next moves (wider tiles, f16 shared storage) because they all trade registers for LDS at a point
where registers are already the binding constraint.

**What is left, and what it costs.** The MoE gate/up and down GEMMs re-decode the trellis weights once per 64-row chunk,
so a 2048-row ubatch decodes each layer's active weights 32 times. Decoding a layer's active expert weights once into a
VRAM scratch and running a plain f16 GEMM over all rows would remove the trellis from the inner loop entirely. That is
the one remaining lever with a plausible 2x on the 33 % of prefill the MoE GEMMs take, and it needs a new scratch buffer,
a decode pass and a second GEMM kernel — a redesign, not a tweak. The other costs are structural: `p_gdn` is a
sequential scan (one workgroup per value head, state in registers), and `p_attn` cannot hold two query rows per
workgroup because eight heads of q already fill the register budget.

**Correctness for this round:** `verify-check` reports 16/16 rows identical between the prefill machinery and the decode
path, which is the check that would have caught the L-009 bug. `cargo test --workspace` 52 passed, 0 failed, and the
release build has no warnings.

## L-011 — Final prefill accounting: binary-to-binary proof, and every method tried

### Proof against the recorded baseline

Baseline is not a remembered number any more. `tools/sage-prefill-bench.sh` runs the same fixed 7,183-token prompt N
times through a given binary and reports median, stdev and spread. Two binaries, built from this repository, same flags
(`ctx 8192`, `expert_gib 11`, routing-counts placement), 5 runs each, one engine at a time:

| binary | commit | median | stdev | tok/s |
|---|---|---|---|---|
| baseline (ubatch 256, MoE on `p_gemv_rows`, 32-row tiles) | `e75240a` | **13.730 s** | 0.008 s (0.06 %) | 523 |
| optimized (ubatch 2048, MoE on `p_gemm`, 64-row tiles) | `142ba4b` | **6.870 s** | 0.004 s (0.06 %) | 1,046 |

**Gain: 2.00x latency, 523 -> 1,046 tok/s.** Both sets vary by 0.06 % of their mean across 5 runs, so a 2x gap is not
noise and needs no statistical argument beyond that. Re-running `tools/sage-prefill-bench.sh` reproduces both columns.

The "19.38 s" quoted during round 1 is a different configuration, not a different binary: the baseline built from
`e75240a` runs the same prompt in **19.315 s at `expert_gib 7`** (median of 2, stdev 0.005 s) and 13.730 s at `expert_gib 11`. Against
the 7 GiB figure the improvement is 2.82x; against the like-for-like 11 GiB figure it is 2.00x. Both are measured; the
2.00x is the one that isolates the code changes from the placement change.

### Every method tried, and its verdict

| # | method | verdict |
|---|---|---|
| 1 | ubatch 256 -> 1024/2048 | **accepted**: 13.75 -> ~7 s. Host-resident experts are read over PCIe every ubatch |
| 2 | ubatch 4096 / 4608 | rejected: 8.52/8.57 s, activation buffers cross a cliff |
| 3 | ubatch 3072 at a 262k cache | rejected: 16.76 s vs 7.61 s at 2048 |
| 4 | ubatch chosen from free-VRAM accounting | rejected: clears 4096 through the budget check, then runs 60 % slower |
| 5 | expert residency `expert_gib` 7/9/11 | **accepted**: ~6 % once traffic is amortised |
| 6 | GEMM row tile 32 -> 64 | **accepted**: decode amortised over twice the rows |
| 7 | GEMM row tile 64 -> 128 | rejected: 9.34 s, `acc[16][2]` spills registers |
| 8 | GEMM column tile 64 -> 128 | rejected: 6.57 s vs 6.84 s; registers again, LDS saved does not pay |
| 9 | MoE on `p_gemm` instead of `p_gemv_rows` | **accepted**: 9.87 -> 7.95 s; a GEMV kernel was doing prefill work |
| 10 | MoE chunk 32 -> 64 rows | **accepted**: matches the tile |
| 11 | host top-k routing: one pass instead of k argmax sweeps | neutral on wall clock (hidden behind the GPU queue), 8x fewer comparisons; kept |
| 12 | barrier reduction / double buffering | not pursued: barriers are negligible — widening tiles, which also cuts barrier count per MAC, made things slower |
| 13 | f16 shared-memory weights and inputs | not pursued: the binding constraint is VGPR occupancy, proven by #7 and #8; halving LDS bytes cannot help a register-bound kernel |
| 14 | `p_attn`: two query rows per workgroup | infeasible: eight heads of q already occupy the register budget (2 rows = 128 registers) |
| 15 | `p_attn`: flash-style restructure | not attempted: research-grade rewrite of a kernel taking 17 % of prefill |
| 16 | `p_gdn`: parallel scan over time | not attempted: research-grade; the recurrence is sequential by construction |
| 17 | rotate-in dedup (hidden state rotated once per expert slot) | not attempted: bandwidth-bound, ~40 % of a 12 % item = ~5 % upside for a new gather shader |
| 18 | sparse attention for prefill | not applicable: the sparse path's key floor selects every page below 128k keys, so it cannot reduce prefill work |
| 19 | MTP / speculative decoding | rejected earlier on measurement (L-006); a decode-side technique in any case |

### Why no further candidates remain within the current design

Both GEMM tile axes sit at a measured optimum, and the two independent attempts to widen them regressed. The profile
splits the remaining 6.87 s into trellis GEMMs (57 %), attention (17 %), the rotate passes around MoE (12 %), GDN (7 %)
and dense layers (3 %). Every remaining item is either register-bound (#7, #8, #14), structurally sequential (#16), or
bandwidth-bound with an inverted payoff (#17).

The one lever with a plausible 2x left is **architectural**: the MoE GEMMs re-decode the trellis weights once per 64-row
chunk, so a 2048-row ubatch decodes each layer's active weights 32 times. Decoding a layer's active experts once into a
VRAM scratch (about 200 MB for 32 experts x gate/up/down at f16) and running a plain f16 GEMM over all rows would take
the trellis out of the inner loop entirely. That needs a decode pass, a second GEMM kernel, scratch lifetime management
and a re-derivation of the VRAM budget — a redesign of the prefill GEMM path, not a tuning change.

## L-012 — Ablation of the prefill GEMM, and why 4,000 tok/s is not reachable on this card

### What the time actually is

Ablation, not estimation: three builds of the same shader, one thing disabled at a time, same 7,183-token prompt.

| build | prefill | delta |
|---|---|---|
| full | 6.50 s | — |
| trellis decode disabled (weights constant) | 5.67 s | decode = **0.83 s** (13 %) |
| decode and input load both disabled | 4.41 s | input load = **1.26 s** (19 %) |
| remainder (inner multiply, barriers, store) | — | **4.41 s** (68 %) |

So the trellis decode is 13 %, not the dominant cost, and the GEMM multiply itself is two thirds. The input load is
expensive because each element costs two global loads, two f16 conversions, a bounds check and a shared store, and the
same activations are re-read once per column tile.

### A packed-f16 attempt, measured and rejected

Rewriting the inner loop for packed f16 (weight and input pairs packed along k, which is the pairing `decode_tile` hands
back, f32 accumulators flushed every 4 pairs) produced **6.50 s against 6.87 s, a 6 % gain**, with `verify-check` 16/16 on
the argmax. It was reverted: 6 % does not justify f16 accumulation in the main GEMM, and it proves the kernel is not
FMA-throughput bound.

### Correction: the target stands

An earlier version of this entry concluded that 4,000 tok/s was unreachable, on the grounds that 19.8 TFLOP/s is 43 % of
the card's 46 TFLOP/s packed-f16 peak. That conclusion was wrong and is retracted. 40-60 % of packed peak is a normal
operating point for a well-tiled GEMM on Navi21, and llama.cpp's quantized matmul kernels reach it on shapes like these.
The peak arithmetic below is right; the inference from "we do not currently achieve it" to "the hardware cannot" was not.

What the numbers actually say is that this kernel runs the multiply at about 7 TFLOP/s against an inner-loop ceiling of
~14 TFLOP/s for f32 (16 FMAs per 10 shared loads, 62 % of peak) — half of its own loop limit, and a quarter of what
packed f16 would allow. The loss is occupancy and the two-barrier-per-k-step structure, which is engineering, not
physics.

### The arithmetic that decides the target

Correcting an earlier claim in this log: the packed-f16 peak of an RX 6900 XT is **46 TFLOP/s** (AMD's figure at
2,250 MHz; 80 CUs, 5,120 shaders, f32 = 23 TFLOP/s, packed f16 = 2x that). An earlier entry used 88 TFLOP/s by applying
the 2x factor twice, and concluded 4,000 tok/s needed "22 % of peak". It does not.

- A 7,183-token prefill is **31.3 TFLOP of linear work plus 4.2 TFLOP of attention = 35.6 TFLOP**.
- At 4,000 tok/s the budget is 1.80 s, so the engine must sustain **19.8 TFLOP/s**.
- 19.8 TFLOP/s is **43 % of the packed-f16 peak**, across a mix that includes MoE GEMMs with 512-wide columns, a
  sequential 30-layer GDN scan and quadratic attention.

The reference points remain useful context, not a ceiling: the VENE core runs this prompt at about 1,020-1,080 tok/s on a
3090, Strata about 1,260 tok/s. Those engines are not at the hardware limit either, so matching them says nothing about
what this card can do — it only says where the current implementation sits.

**Path to 4,000** (1.80 s), by the ablation: multiply 4.41 s -> ~1.3 s needs the inner loop at ~24 TFLOP/s, i.e. packed
f16 that actually emits and an occupancy fix; input load 1.26 s -> ~0.35 s needs f16 activations and fewer instructions
per element; decode 0.83 s -> ~0.2 s needs decode-once. Attention (1.09 s), the MoE rotate passes (0.77 s) and GDN
(0.44 s) then need their own 2-3x to fit inside the budget. All of that is available on this hardware; none of it is
free.

## L-013 — Packed f16 only pays when the f16 accumulation runs long, and that is a precision knob

`RADV_DEBUG=asm` on the whole engine showed why the first packed attempt did nothing: ACO emitted **675
`v_fma_mix_f32`** (one multiply per instruction, f16 inputs widened into an f32 accumulate) against 48 `v_pk_fma_f16`.
With the f32 flush every 4 k-pairs, the compiler saw a short f16 chain and kept everything in f32. Lengthening the f16
accumulation is what makes it pack — and it is exactly what costs precision.

| ACC_FLUSH (k-pairs summed in f16) | prefill | verify-check |
|---|---|---|
| f32 baseline (committed) | 6.87 s | 16/16 |
| 4 | 6.50 s | 16/16 |
| 8 | **6.24 s** | **24/24** |
| 16 | 6.29 s | 24/24 |
| 32 | 5.62 s | **22/24 — rejected** |

Shipped ACC_FLUSH 8: 6.87 -> 6.24 s, all GEMMs ~10 % faster, argmax agreement intact on every case checked. The 32
setting is 10 % faster again and is the one to revisit only if a proper KL check replaces argmax agreement as the gate.

Kernel times after this change (5.62 s build for comparison, 6.24 s shipped): `p_gemm` 1,486 -> 937 ms, MoE gate/up
1,310 -> 1,071 ms, MoE down 679 -> 532 ms. `p_attn` (1,090 ms) is now the largest single kernel, followed by the MoE
rotate passes (764 ms).

## L-014 — Barrier structure tested directly: not the constraint

Two attempts to cut the two barriers per k-step, both measured:

- Double-buffered shared memory (fill next while multiplying current, one barrier per step): the statement macro that
  made it readable does not survive glslang's preprocessor, and the inline form duplicated 40 lines. Not pursued.
- **k-step 32 -> 64** (4 k-tiles per step, same 16 KB of shared): **6.22 -> 6.13 s, 24/24 verify.** Kept, but 1.4 %.

A 1.4 % return for halving the barrier count settles the question: barriers are not where the multiply loses its other
half. Combined with L-012's ablation (multiply 68 %, load 19 %, decode 13 %) and L-013's ISA dump, the picture is that
the inner loop is limited by occupancy and instruction issue per output, not by synchronisation or by the trellis.

Standing measurement: **6.13 s = 1,172 tok/s** for the 7,183-token prompt, from 13.73 s at the start of this campaign
(2.24x), with `cargo test --workspace` 52/52 and `verify-check` 24/24.

## L-015 — Two rewrites attempted, both rejected on measurement

**128-row GEMM tile (from 64).** Doubles the weight reuse per decoded tile, so it should have been the cheapest win
available. Measured **7.46 s against 6.13 s, and `verify-check` fell to 22/24** — slower and wrong. The packed
accumulator set grows to 32 registers and the workgroup has fewer, larger items, so occupancy drops; the accuracy change
comes from the same f16 accumulation landing on different partial sums. Reverted.

**Attention with four q heads per workgroup.** The intent was to halve the 64 registers that eight heads of q occupy.
A grid-only change measured **5.71 s against 6.22 s (8 % faster)** — but it is undefined behaviour: the softmax phase
assigns one head per subgroup (`h = w`, w = 0..7) and only four heads exist, so subgroups 4-7 index past `acc[]`. It
also hung `verify-check` for 79 minutes. Reverted. The correct form needs each subgroup to own one head and cooperate on
the keys, with the K tile staged in shared memory.

Both are recorded because they price the remaining work: the attention restructure is worth at least 8 % before the
register relief it unlocks, and the GEMM needs a different decomposition rather than a wider tile.

## L-016 — The precision cliff is a boundary, not a threshold; flush tricks are exhausted

Two f16 accumulator sets alternating per q: 5.66 s, **22/24 verify**. ACC_FLUSH 16 with a single set: 6.29 s, 24/24.
Those two carry the same 16-addition chain per accumulator, and they disagree. So f16 accumulation accuracy near this
boundary is decided by summation order, not by chain length, and a single 24/24 result is not evidence that a fast
configuration is safe.

Consequence: every flush-cadence variant sits within noise of the tolerance edge, and none of them can be shipped on
argmax agreement. The fast end of the range (5.6 s) needs a mixed-precision scheme that keeps a wider accumulator — for
example two f16 partials summed in f32 every 8 pairs with a compensated add — or accept the ~5 % quality risk
explicitly. Not something to decide unilaterally.

**Every cheap avenue is now measured.** Tile geometry (rows 32/64/128, cols 64/128), k-step 32/64, flush cadence
4/8/16/32 and two-accumulator splits, MoE kernel choice (gemv vs tiled GEMM), MoE chunk rows, ubatch 256-4608 including
its VRAM cliff, expert residency 6-11 GiB, barrier structure, host routing. The survivors are in the shipped build;
the rest are recorded above with the number that rejected them.

State: **6.17 s = 1,164 tok/s**, 52/52 tests, 24/24 verify.
L-017  p_attn_qt: row-tiled attention loses in situ

Ported the ml_kvreuse staged-K pattern (R rows share each staged key chunk,
microbench 1.79x at R=2 / 1.93x at R=4) into a real kernel with the online softmax,
q staged in LDS and K/V staged per chunk. Three variants at 21,549 tokens, ctx
32768, full residency, against the 58.84 s p_attn baseline:

  R=4, CH=32, q f32 LDS        101.39 s   (0.58x - LDS ~63 KiB, 1 workgroup/CU)
  R=4, CH=32, q f16 LDS         75.35 s   (0.78x)
  R=4, CH=16, q f16 LDS         62.49 s   (0.94x - closest, still behind)

Correct at every step that measured (24/24 after fixing the CH=16 score-write
overrun; 14/24 before it). The traffic win is real but the softmax/AV phases need
scores and per-row state in LDS, which caps occupancy at 1-2 workgroups per CU, and
the extra barriers per chunk tax the short chunks. The microbench measured K traffic
with a synthetic q and no softmax - it did not represent the kernel it predicted.

p_attn_qt stays behind BESPOKE_ATTN_R (default off; the shipped path is unchanged
and 24/24). The promising direction per the profile is not tiling but the inner
dot: p_attn does f32 dots on unpacked values at 3.7 TFLOP/s against a measured
49.8 TFLOP/s packed-f16 peak on this die.
L-018  p_attn is latency-bound, not throughput-bound; next steps reframed

The kernel-time profile at 21,549 tokens (BESPOKE_PROF=1, 58.70 s wall): p_attn
10,101 ms over 110 dispatches, MoE+GEMMs ~11.7 s, everything else small. Kernel
sum ~24.9 s against the wall - ~34 s of GPU idle on host work between layers.

p_attn arithmetic at 21.5k is ~37 TFLOP, so 3.7 TFLOP/s = 17% of the measured
21.7 TFLOP/s f32 peak. A packed-f16 rewrite of the score dot is NOT the fix: K
elements are used once per lane, so every packed FMA pays a fresh f32->f16 convert
(the GEMM wins because operands are staged once and reused many times), and the
f16x2 partials must flush back to the per-key scalar (4 more ops per dot).

A cycle model of the kernel says it should run ~60x faster than measured, so the
bound is latency: per chunk each warp runs 64 dependent add32 subgroup reductions,
each gated on the global K load, which is not prefetched across chunk boundaries.

Next, cheapest first: (1) K prefetch across the chunk boundary in p_attn - local,
no numerics change; (2) rocprof/RGP on p_attn for a real stall breakdown instead
of another cycle model. Stop guessing variants; three have been tried (L-017).
L-019  VK_KHR_cooperative_matrix is advertised but unusable on this stack

llama.cpp current Vulkan attention runs on cooperative matrix (tensor MMA, their
flash_attn_cm2.comp: coopMatMulAdd over 16x16x16 f16 tiles, gl_ScopeWorkgroup). On
this machine RADV exposes the extension (revision 2, compute stage, feature true),
and glslang compiles the GLSL after three gotchas: gl_Scope* needs GL_KHR_memory_
scope_semantics; coopMatLoad/Store take the runtime ARRAY member (pc.x.v), not the
reference struct; an F16 pointer is illegal in push constants, so operands load as
f32 matrices and convert to f16 (llama.cpp does the same). A microbench (ml_mfma,
BESPOKE-: micro mfma) then failed in the ACO assembler:

  Unsupported opcode: v_wmma_f32_16x16x16_f16   (aco_assembler.cpp)

So on gfx10.3 + RADV the tensor path is closed at the driver level, whatever the
extension says. The attainable attention ceiling on this stack is the packed-FMA
path already measured at 49.8 TFLOP/s. The 13x gap p_attn shows against that peak
is latency and ILP, not a missing instruction: next experiments are K prefetch
across chunk boundaries and a larger chunk (CH=128) for barrier amortisation. Also
strategic: 262k dense attention is ~1.4 PFLOP/pass, so even a 4x faster p_attn
cannot reach 4,000 tok/s there - the in-tree sparse path plus paged KV is how that
gap closes, and the GPU routing work made it measurable for the first time.
L-019 addendum  coopmat verdict double-checked; custom-RADV memory resolved

Follow-up to L-019 after questioning whether the unsupported-opcode finding was a
toolchain mistake on our side. Three checks: (1) the f32 coopMatMulAdd shape
assembles but SIGSEGVs inside libvulkan_radeon.so on dispatch (dmesg, cores in the
driver, no amdgpu fault ring) - so even the f32 lowering is broken, not just the
f16 wmma opcode; (2) a Mesa developer on the Phoronix cooperative-matrix thread
states plainly that only RDNA3 has the WMMA hardware the RADV path lowers to, and
RDNA2 is excluded - v_mfma on RDNA2 is reachable only through ROCm/HIP, which
RADV does not use; (3) the custom RADV from the July llama.cpp sessions was built
into /usr/local here, never worked, and was removed on 2026-07-16 per session
history; no build or ICD of it survives, and the active driver is stock Mesa
26.0.8 - the same driver llama.cpp Vulkan uses. The vulkaninfo advertisement of
the extension on this card is a driver bug in its own right: it exposes a feature
whose shaders cannot be assembled.

Conclusion stands, now on external as well as our own evidence: the tensor path is
closed on RDNA2 + RADV. Attention ceiling on this stack is the packed-FMA path
(49.8 TFLOP/s measured). Remaining levers: K prefetch across chunk boundaries,
CH=128 barrier amortisation, then the in-tree sparse path for long context.
L-019 addendum 2  llama.cpp resolves the RDNA2 coopmat question empirically

Built llama.cpp v1.0.0 Vulkan on CHERRY with the stock update script (glslc
supports KHR coopmat, so GGML_VULKAN_COOPMAT_GLSLC_SUPPORT is compiled in - the
coopmat code IS in the binary, the extension is advertised, the feature is true).
llama-bench with flash attention reports the device as:

  AMD Radeon RX 6900 XT (RADV NAVI21) (radv) | matrix cores: none

Their shape validation finds no usable matrix core mode and disables coopmat with
"No suitable matrix core mode found. Disabling matrix cores." - so llama.cpp on
this RDNA2 card runs plain-FMA attention, the same ceiling we are on. FA on and
FA with GGML_VK_DISABLE_COOPMAT=1 time identically (276 t/s tg128 both), and the
prefill numbers (10.9k t/s at pp1024) are plain-shader numbers for a 1.2B Q8_0.

Net: the machine-specific measurements, the Mesa-dev statement, and llama.cpp
agree. A custom RADV only matters here if someone patches ACO to lower coopmat to
RDNA2 native v_mfma. Practical carry-over: if this engine ever grows coopmat
kernels, gate them at device setup with shape validation and a plain fallback,
exactly as llama.cpp does, so a bad driver advert never reaches the assembler.
L-020  parity baseline + the unexplained 31 s

llama.cpp v1.0.0 Vulkan on CHERRY, qwen35moe 35B-A3B Q4_K_M (same arch as Sage A1.5):
pp512 1973 t/s, pp4096 1853 t/s, tg128 110 t/s. Engine: pp 1049 t/s short ctx,
366 at 21.5k, 158 at 43k, decode 55 t/s. Parity = ~2x prefill+decode, ~12x long ctx.

BESPOKE_PF_TIME per chunk at 21,549 tok (11 chunks, full residency): host
record/route ~225 ms/chunk = 2.5 s/pass; GPU wait grows 1453 -> 2733 ms/chunk
(attention depth); kernel sum 2.26 s/chunk. Wall ~5.3 s/chunk. Kernels + host
accounts for ~27 s of the 58.7 s wall - ~31 s of GPU activity is neither counted
kernel time nor host work. Host-side theories are exhausted (three wrong tonight);
next step is rocprof/RGP on the 21.5k workload for the real timeline.

Ranked plan: (1) rocprof timeline -> locate the 31 s; (2) p_attn K prefetch +
CH=128; (3) GEMM 8x8 retile (1.98x measured, unapplied); (4) decode profile +
fix to ~110 t/s; (5) layer-major expert scheduling, paged KV, sparse for 262k.
L-020 addendum  size-matched llama.cpp baseline inverts the parity picture

Downloaded na0x2c6/Sage-A1.5-GGUF IQ4_XS-exps (18.0 GB, same base model as our
19.0 GB EXL3 4.0bpw) and ran llama-bench on CHERRY: pp512 258.9 t/s, pp4096
254.1 t/s, tg128 46.7 t/s. The 12 GB Q4_K_M baseline (1973/1853/110) was an
artifact: that quant fits the 15.35 GiB VRAM entirely, while an 18-19 GB model
spills ~2.7 GB and streams non-resident weights over PCIe, collapsing llama.cpp
prefill 7.7x and decode 2.4x.

At matched size our engine is ahead on every axis: prefill 4.1x at short ctx
(1049 vs 259), 1.4x at 21.5k tokens (366 vs ~254), decode 1.18x (55.0 vs 46.7).
Caveat: llama.cpp IQ dequant is heavier than its Q4_K path, so part of the tg
gap is quant type, not size; the pp collapse is size-driven.

Revised goal: not llama.cpp parity - the engine is already past it at matched
bytes. The target is the long-context collapse: 1049 -> 158 t/s from 7k to 43k
tokens. L-020 phase plan unchanged: rocprof timeline for the unexplained 31 s,
then p_attn prefetch/CH=128, GEMM retile, decode, layer-major, paged KV, sparse.
L-020 addendum 3  corrected llama.cpp baseline - proper expert offload

The earlier 254-259 t/s numbers were an improper run: default -ngl 99 on an 18 GB
model lets RADV bounce buffers into GTT silently (no nogttspill) and no explicit
expert offload. Re-measured with RADV_PERFTEST=nogttspill and --n-cpu-moe N
swept, fresh unique-prefix prompts through llama-server (llama-bench lacks
these flags; prefix caching invalidated by unique nonces):

  ncmoe 4 : pp 357.0 t/s, tg 17.3 t/s   (rest overflows; per-buffer OOM fallback)
  ncmoe 8 : pp 542.8 / 535.4 t/s, tg 54.6 t/s   <- best
  ncmoe 12: pp 434.7 t/s, tg 42.7 t/s
  ncmoe 8 + --moe-cache-mib 12288: pp 272.3 t/s warm, tg 37.2 t/s
          (cache is 2x WORSE than plain ncmoe here; one config tested)

Corrected apples-to-apples at ~18-19 GB, long prompts:
  llama.cpp proper:  pp ~540 t/s, tg 54.6 t/s
  our engine:        pp 366 t/s at 21.5k, decode 55.0 t/s
  -> llama.cpp 1.5x ahead on long prefill; decode a tie. The 4x-ahead claim
  built on the improper run is retracted. We are ~2x ahead at short ctx (1049
  vs 540). The moe-cache does not outperform plain ncmoe on this box in the
  config tested - user expected it to; worth one retry with different sizes
  and --moe-cache-cpu-share before concluding.
L-020 addendum 3b  llama-bench with nogttspill + ncmoe 8 (8 threads): pp512
637.5 t/s, pp4096 626.0 t/s, tg128 60.8 t/s. Slightly above the server-timed
numbers (540/54.6 at 6 threads, 19k-token prompts). Corrected standing:
  short ctx: ours 1.65x ahead (1049 vs 637)
  ~20k tok:  llama.cpp ~1.4-1.7x ahead (366 vs 535-626)
  decode:    llama.cpp ~10% ahead (55.0 vs 60.8)
The behind-on-long-prefill gap and the tie-ish decode are the two targets.
L-022  p_attn CH=128 (halve barriers) regresses 2.1x

Doubled the chunk size from 64 to 128 keys per chunk in p_attn to halve
barrier synchronisation. 21.5k prefill: 58.84 s (CH=64) -> 125.42 s (CH=128).
The larger sc array ([8][128] = 4 KB vs 2 KB) and the 4-value softmax
per lane increase register pressure and reduce occupancy. The barrier count
halves but the per-barrier work doubles, and the occupancy loss dominates.
Reverted to CH=64. L-017 and L-021 now joined by L-022: microbench wins
do not transfer to the real kernel.
