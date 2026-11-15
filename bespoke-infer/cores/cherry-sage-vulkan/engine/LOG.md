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
