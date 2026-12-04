# Expert prefetching on Hy4-Flash (VENE): research, studies, implementation, results

Session of 2026-11-24 (Claude, with the owner). Engine log entries: `bespoke-infer/cores/vene-hy4-cuda/engine/LOG.md`
H-022 (prediction studies), H-023 (idle spinning), H-024 (noise, RAM bandwidth), H-025 (next-layer prefetch), H-026
(low-priority prefetch, own-layer prefetch). Paper list with abstracts: `docs/research/moe-speculation-papers.md`.

**Bottom line.** Next-layer expert prefetch (layer L+1's router applied to layer L's FFN input, the 2 most confident
non-resident picks copied at low priority while layer L finishes) is on by default (`HY4_PF_NEXT=2`): decode **36.4 →
34.8 ms per token (−4.5 %)**, output bit-identical. It cannot do much more on this machine: every byte of a missed
expert crosses the same ~37 GB/s system-RAM bus whether it is prefetched, fetched on demand or computed on the CPU, and
prefetching only moves bytes earlier. Learned predictors (the papers' 85-95 %) did not generalise on our ~12k-token
training set; the frozen next-layer router is the predictor in use.

---

## 1. The problem

Hy4-Flash, Xylolabs IQ4_XS trunk: 41 MoE layers × 512 routed experts (top-16), 3.76 MB per expert (gate + up + down,
IQ4_XS). The RTX 3090 holds ~3,800-4,100 of the 20,992 experts (18-20 %, with KV-tail lending, H-019); the adaptive
cache gets a hit rate of ~0.72-0.75 per pick. Per decode token about **165 misses** remain (≈ 620 MB), served by:

- the **DMA tier** (H-020): copies from the pinned host store into cache slots (admitted to the cache), ~60 %;
- the **CPU tier**: computed on 5 cores from the same pinned store (int8 activations, not cached), ~40 %.

Decode at the start of this work: ~36 ms per token (≈ 28 tok/s). Per layer (decode, one row):
`plan (routing known) → fetch / CPU experts (on the critical path) → expert GEMVs → next layer's attention → …`.
The idea: know layer L+1's experts during layer L and copy them while layer L computes, taking them off L+1's critical
path.

## 2. The hardware budget (measured)

| Quantity | Value | Source |
|---|---|---|
| Pinned H2D copy, 2 GiB | 24.2 GB/s | torch, VENE |
| Pinned H2D, 4 MiB copies | 23.0 GB/s | torch |
| Random 3.76 MB blobs from a 48 GiB pinned region | 24.0 GB/s | torch (no TLB / IOMMU penalty) |
| CPU expert kernel alone (IQ4_XS, 5 threads) | 100 µs per expert ≈ **37 GB/s** | `cpu_gguf_bench BENCH_TY=iq4_xs` |
| CPU kernel + saturating H2D copy | 297 µs per expert (CPU ~13 GB/s + DMA 24 GB/s ≈ 37 GB/s) | same, concurrent |
| CPU kernel in-engine, no DMA traffic | 103-106 µs | engine, `HY4_PCIE_FRAC=0` |
| CPU kernel in-engine, with DMA (frac 0.6) | 170-190 µs | engine |
| Decode fetches per layer (DMA or zero-copy) | ~17-18 GB/s effective | engine profiles (small per-layer batches) |
| GPU compute per decode layer | ~0.41 ms (17 ms per token) | nsys |
| PCIe / copy engine idle per layer | ~0.25-0.3 ms (after L's fetch: L's expert math, L+1's attention) | nsys timeline |

RAM: 4 × 32 GB DDR4-2666 dual-rank, 2 DIMMs per channel (symmetric, no flex zone). **The system-RAM bus (~37 GB/s) is
the shared ceiling for every byte of a missed expert**: DMA and the CPU tier divide it; neither path is "free". At 165
misses × 3.76 MB per token that is ≈ 17 ms of pure bus time per token, out of ~35 ms.

**Prefetch capacity.** A layer's idle copy-engine window (~0.25-0.3 ms) moves ~5-6 MB at ~20 GB/s ≈ **1.5 experts per
layer** — the upper bound on what prefetching can take off the critical path without delaying real fetches.

## 3. Research survey

Collected with four Haiku research agents plus follow-up reading; every arXiv ID was verified to exist. Full abstracts in
`docs/research/moe-speculation-papers.md`. Group 2 (cross-layer prediction) read in full:

| Paper | Predictor | Models (experts / top-k) | Reported accuracy | Notes |
|---|---|---|---|---|
| Fate (arXiv 2502.12224) | layer i's gate input → layer i+1's gate (training-free) | DeepSeekMoE 64/6, Qwen1.5-MoE 60/4 | "97.15 %" overall but **78.8-84 % in decode**; adjacent gate-input cosine ≥ 83 % | prefetches everything above the 75th confidence percentile (~¼ of all experts); INT4 cache, INT2 for cold prefill experts |
| ProMoE (arXiv 2410.22134) | 2-layer MLP (~2M params) on layer L's input → L+1 | 28-64 experts, top-6/8, Mixtral 8/2 | 84.7 % vs 58-67 % for heuristics | chunked prefetch, early preemption, reordered expert execution; decode 2.07× vs LRU |
| LayerScope (arXiv 2509.23638) | per-layer-group learned predictor | Mixtral 8/2, Qwen3-30B 128/8, DS-V2-Lite 64/6 | top-2/4 hit 94-100 % | multi-batch serving |
| Inter-layer affinity (arXiv 2401.08383) | routing at L predicts L+1 | GPT MoE 8-64 experts | conditional-probability affinity | used for expert placement |
| SpecPrefetch (arXiv 2607.24787) | low-rank adapter B·A·x on L's router input → L+1 logits | Qwen3-VL-30B (8 of …), DS-VL2-Tiny 64/6 | R@8 85-89 %, ~16× fewer params than ProMoE (6.5 M vs 207 M) | window-aware prefetch budget (throughput peaks at M_max = 8, +8 % on mobile) |
| PROBE (arXiv 2602.00509) | frozen L+1 router as prior + zero-init residual MLP | Qwen3-235B 128/8, GPT-OSS-120B 128/4 | ≈ 90 % top-K | online distillation; 1.26× decode on 8×H100 |
| SeqMoE (arXiv 2609.12978) | Mamba2 seq2seq over activation history, multi-step | Qwen3-30B 128/8, Qwen3.6-35B 256/8, GPT-OSS 128/4, DS-V4 256/6 | top-(k+3) recall 86-91 %; 8 steps ahead only −3.6 pp | 120-228 MB predictors; probabilistic Belady eviction; deadline-scheduled prefetch |
| Pre-Attention prediction (arXiv 2511.10676) | a layer's own pre-attention activation → its experts | DS-V2-Lite, Qwen3-30B, Phi-mini-MoE | 93-98 % (claimed) | |
| ExpertFlow (arXiv 2410.17954) | T5-style model, all layers from the input tokens (7.2 MB) | Switch, Mixtral, Qwen1.5 | 90 %+ in-domain, 80-90 % cross-domain | our WORKPLAN R2, `docs/kb/expert-prefetching.md` |
| MoE-CORE, MoE-Beyond, Speculating Experts | next router on current state; 4-layer transformer on 66M traces (17 → 72 % hit); … | | | not read in full |

Groups 1 (speculative prefetch during drafting: SP-MoE 2510.10302, Specter 2511.14102, SPICE 2608.21240, DraftExpert
2607.24434, SpecMoEOff 2508.21706) and 3 (cost-aware speculation: Utility-Driven 2506.20675, Less Experts 2607.12696,
AcceptMoE 2608.02989, Limits of Speculation 2609.22156, MoESD 2505.19645) are relevant to the DFly2 drafter, not
tested here.

**Common caveat:** every paper's model is far coarser than Hy4 (8-256 experts, top-2…8, vs 512 / top-16). The random
baseline for us is 16/512 = 3 % per guess, vs 7-25 % for them.

## 4. Offline prediction studies on Hy4 (H-022)

### 4.1 Data

`HY4_DUMP_RT=dir` (debug, eager: `HY4_GRAPHS=0`, `HY4_PF=0` so every token takes the token path) appends per layer the
attention input `xa_L`, the FFN input `xf_L` (both f32 [T][3072], after their norms) and the routed ids `ids_L` (i32
[T][16]). Collected over the Grawnch 2k reference (8 chunks × 2,047 tokens = 16,376 tokens: WikiText-2 prose × 2,
held-out code × 2, self-generated math / code × 4) → `/mnt/barbara/bespoke/sim/hy4/rt/` (16 GB). Routers and their
selection bias (`ffn_gate_inp`, `exp_probs_b`) read from the GGUF. The run's KL matched the normal engine (0.359).
Scripts: `bespoke-infer/tools/hy4/rt_analyze.py`, `rt_analyze2.py`; `rt_conf.py` (on VENE,
`/mnt/barbara/bespoke/sim/hy4/`). Results: `docs/research/hy4-routing-prediction-*.txt`.

Metric: **recall@B** = share of layer L+1's 16 routed experts inside the predicted top-B (B = 16 makes precision =
recall). "Miss recall" = the same over experts outside the layer's static top-100 by the routing profile (a proxy for
what the cache misses; it over-counts — the real cache misses ~4 per layer, the proxy ~10).

### 4.2 In-domain split (test = last quarter of tokens: chunks 6-7, self-generated text like chunks 4-5)

| Predictor (layer L → L+1) | @16 | @24 | @32 | @48 |
|---|---|---|---|---|
| Fate: frozen L+1 router on `xf_L` | 0.573 | 0.669 | 0.725 | 0.791 |
| Frozen L+1 router on `xa_{L+1}` (its own attention input) | 0.496 | 0.572 | 0.623 | 0.691 |
| ProMoE MLP 3072 → 1024 → 512 on `xf_L` | **0.876** | 0.931 | 0.947 | 0.963 |

Miss recall within ±0.01-0.02 of the "all" figures throughout. Per layer, the MLP spans 0.81-0.93 @16 (later layers
lower), Fate 0.29-0.70 (layer 1→2 worst).

### 4.3 Cross-domain split (train prose + math, test held-out code) — the honest test

| Predictor | next layer @16 / @24 / @32 | two layers ahead @16 / @24 / @32 |
|---|---|---|
| Fate (frozen router) | **0.542** / 0.638 / 0.696 | 0.442 / 0.524 / 0.580 |
| Router prior + low-rank residual, rank 16 (PROBE / SpecPrefetch style) | 0.460 / 0.539 / 0.592 | 0.436 / 0.514 / 0.568 |
| … rank 64 | 0.448 / 0.527 / 0.582 | 0.425 / 0.503 / 0.558 |
| (low-rank residual without the router's bias, ranks 32-128) | 0.425-0.427 / ~0.51 / ~0.56 | 0.40 |
| MLP, hidden 1024 | 0.389 / 0.466 / 0.521 | 0.360 / 0.434 / 0.488 |
| MLP, hidden 256 | 0.367 / 0.440 / 0.494 | 0.341 / 0.410 / 0.463 |
| Affinity: L's routed experts (multi-hot) → linear → L+1 | 0.312 / 0.382 / 0.434 | — |

**Read:** with ~12k training tokens the learned predictors memorise the domain (0.88 in-domain → 0.39 cross-domain);
even a zero-initialised residual on top of the frozen router overfits and ends below the router alone. The papers train
on millions of routing samples. Two layers ahead (the owner's "x+1 then x+2" idea) loses another ~10 points with
every predictor. Collecting much more and broader routing data (chat / tool / code / prose) is the open test (§8).

### 4.4 Confidence cut — prefetch only what the frozen router is sure of

Rows = token × layer (163,760 next-layer, 167,854 own-layer); "useful" = predicted and actually routed and outside the
static top-100; "wasted" = predicted, not routed.

Next layer (L+1's router on `xf_L`):

| Prefetch | Precision | Recall | Useful miss-prefetches / layer | Wasted / layer |
|---|---|---|---|---|
| top-2 | **0.911** | 0.114 | 1.07 | 0.18 |
| top-4 | **0.865** | 0.216 | 2.06 | 0.54 |
| top-6 | 0.812 | 0.305 | 2.93 | 1.13 |
| top-8 | 0.759 | 0.380 | 3.68 | 1.93 |
| top-12 | 0.659 | 0.494 | 4.85 | 4.10 |
| top-16 | 0.572 | 0.572 | 5.67 | 6.84 |
| top-24 | 0.445 | 0.668 | 6.69 | 13.31 |

Own layer (L's router on its attention input `xa_L`):

| Prefetch | Precision | Useful / layer | Wasted / layer |
|---|---|---|---|
| top-2 | 0.865 | 1.00 | 0.27 |
| top-4 | 0.799 | 1.85 | 0.80 |
| top-8 | 0.679 | 3.23 | 2.57 |
| top-16 | 0.493 | 4.82 | 8.11 |

Absolute score thresholds (instead of a rank cut) were much worse (precision 0.20-0.39 next-layer at 0.5-5 per row):
the router's choice scores are not calibrated across tokens; the rank within a token is what carries the confidence.

**Read:** the top 2-4 predictions are reliable (80-91 %), and 1.5 experts per layer is all the idle window carries
(§2) — a confident cut fits the budget exactly.

## 5. Groundwork that the measurements needed (H-023, H-024)

Prefetch A/Bs are worth little if identical runs differ by 20 %. Two fixes came first:

1. **Idle spinning (H-023).** An idle server had six threads at ~91 % CPU each (DMA poller, CPU-tier coordinator, 4 pool
   workers), and a co-scheduled CPU benchmark ran 1.9× slower. `bespoke_cpu` gained an opt-in doze mode: the engine
   stamps "awake" every window (1 s span); idle participants spin while awake, else park until the next stamp (announce,
   then re-check: no lost wake-ups). Two broken variants on the way (a clock read per poll; a 50 ms span stamped per
   forward call, which let threads park mid-token: means 130-147 ms with medians 43). Final: idle server 0 % CPU; decode
   unchanged.
2. **Per-process slow state (H-024).** Fresh-process benches swung 35 ↔ 44 ms per token. A long-lived server answering
   identical greedy requests is stable to ~2 % per request — and a given instance was either fast or slow for its whole
   life. Thread placement showed why: in the slow instances the engine's **main thread sat on one of the CPU tier's
   pinned CPUs** (2, 4, 6, 8, 10) and time-shared it with a spinning participant. Ruled out on the way: swap / reclaim
   (quiet during decode), CPU power limits (unlimited, ~4 GHz), IOMMU (off), DIMM layout (symmetric), the GPU's polling
   interval for the CPU tier's done word (~2 %), page size / TLB for the 79 GB store (in-engine kernel = standalone
   without DMA). Fix: `Model::load` restricts the main thread and its spawn to the remaining CPUs. A/A/A × 2: six
   instances all 36.4-36.5 ms median.

**Benchmark harness:** `bespoke-infer/tools/hy4/bench_server.py` — arms of environment overrides run round-robin on
long-lived servers (production settings), warm-up requests, then identical greedy requests (same tokens, same routes);
a monitor thread logs /proc/vmstat reclaim / compaction / swap deltas, load, top processes, GPU clocks and throttle
reasons every 5 s. All numbers in §6-7 come from it (2 reps × 6 requests × 200 tokens per arm unless noted).

## 6. Implementation

### 6.1 Next-layer prefetch (H-025) — the mechanism in use

During layer L's FFN, decode only (one row), after L's plan and its DMA post:

1. `mm(router_{L+1}, xf_L)` → `pf_logits` [512] (F32 GEMV, 6.3 MB read, ~10 µs).
2. `hy_pf_plan` (one block of 512): choice score = sigmoid(logit) + bias; bitonic sort; for the top `HY4_PF_TOPM`
   (default 4) in order, skip resident ones; for up to `HY4_PF_NEXT` (budget) others, pick a victim slot of layer L+1
   with the planner's rule (lowest decayed score among slots not stamped this window) and admit when the victim's score
   is below the expert's score + 1 (the expected pick); update `slot_of` / `owner`, stamp the slot (L+1's own plan then
   keeps it), write (host source, slot address) jobs to the prefetch post (mapped host memory), `pf_n[L+1]` = jobs,
   sequence = window · 64 + (L+1).
3. The DMA thread issues the copies (§6.2) and writes `pf_flag[L+1]` = sequence after the last one.
4. At layer L+1, after its plan and before its expert kernels: `hy_pf_wait` spins until `pf_flag[L+1]` = this window's
   sequence (no-op when `pf_n[L+1]` = 0; it resets `pf_n`, so windows without a prefetch never wait). L+1's plan sees
   the prefetched experts as residents (hits).

Mispredictions cost one cold slot (evicted) and the copy's bus time.

### 6.2 Low-priority copies (H-026)

FIFO on one copy stream (H-025's first version) put L+1's prefetch behind L's own fetches and then in front of L+1's.
Now: prefetch jobs go to a host-side queue in the DMA thread; it issues them in **512 KB chunks on a second stream, one
chunk in flight, and only while the fetch stream is idle** (`cuStreamQuery`); after a post's last chunk, the 4-byte
flag copy. A demand fetch waits at most one chunk (~25 µs). Pumping must not stop while the CPU tier computes, so DMA
polling moved back from the CPU tier's thread (H-023) to its **own thread pinned to CPU 1** (core 0's second thread; the
main thread is kept off it). One landed flag per layer (a single flag could be overwritten by the next layer's
prefetch before the wait read it).

### 6.3 Files, kernels, switches

- Kernels (`engine/kernels/hy4.cu`): `hy_pf_plan`, `hy_pf_wait`; `hy_dma_post` (always posts, zero jobs included).
- Engine: `engine/src/model.rs` (`ffn`: next-layer GEMV + plan; `pf_plan` for the own-layer mode; `pf_budget`,
  `pf_topm`, `pf_self`; flags / counters), `engine/src/dma.rs` (`DmaIssuer`: fetch + prefetch channels, chunk pump;
  `DmaTier`), `engine/src/cpu_tier.rs` (optional DMA polling, `HY4_DMA_THREAD=0`).
- `bespoke_cpu` (`crates/cpu/src/lib.rs`): doze mode (`doze_enable`, `keep_awake`, `idle_wait`).
- Switches: `HY4_PF_NEXT` (budget per layer; 0 = off; served 2), `HY4_PF_TOPM` (candidates, 4), `HY4_PF_MODE=self`
  (own-layer mode), `HY4_DMA` (1 = DMA tier), `HY4_DMA_THREAD` (1 = own thread), `HY4_DMA_CPU` (1), `HY4_DOZE` (1),
  `HY4_DUMP_RT` (study dumps). Stats: `plan_stats()[6]` = experts prefetched (printed by `vene-hy4-cuda bench`).

## 7. Results

Correctness: with the CPU tier off (all experts on the GPU) greedy output is bit-identical with prefetch off, next-layer
and own-layer modes (md5 `4ab9bdcd` × 3). With the CPU tier on, outputs can differ slightly by design (a prefetched expert
computes on the GPU instead of the CPU's int8 path).

| Arm (harness unless noted) | Median ms/token | vs base |
|---|---|---|
| base (prefetch off) | 36.41-36.72 | — |
| next-layer, budget 1, FIFO (H-025) | 36.11 | −1.7 % |
| next-layer, budget 2, FIFO | 35.50 | −3.3 % |
| **next-layer, budget 2, low-priority chunks (H-026, served)** | **34.68 / 34.87** | **−4.5 … −4.8 %** |
| next-layer, budget 3, top-5, chunks | 35.02 | −3.8 % |
| next-layer, budget 4, top-6, chunks | 35.04 | −3.8 % |
| own-layer (attention input), budget 2 | 36.71 | +0.8 % |
| own-layer, budget 4, top-6 | 39.08 | +7.3 % |

Counters (`bench`, FIFO version, 150 tokens): base 165.2 misses / token, hit 0.748; budget 2 → 24.3 prefetched, 145.1
misses (82 % of prefetches used), hit 0.779; budget 4 / top-8 → 61.0 prefetched, 124.6 misses (66 % used), hit 0.810,
yet only −1.4 ms.

**Why so little, and why it plateaus.** 40 fewer critical-path misses per token "should" save ~8 ms at ~0.2 ms each.
They do not because (1) the copy engine's idle window per layer fits ~1.5 experts (§2): beyond that, prefetch delays
the next demand fetch; (2) every prefetched byte, used or wasted, crosses the same ~37 GB/s RAM bus as the CPU tier's
reads — prefetching moves bytes earlier, it does not remove them; (3) wasted prefetches (10-34 %) spend that bus.
Own-layer prefetch loses because its lead time is only ~0.2 ms (attention), the layer's own fetches then pre-empt the
low-priority chunks, and the layer waits for its prefetch before computing.

## 8. What is left (ranked)

1. **More, broader routing data for a learned predictor.** Hundreds of thousands to millions of tokens of chat, tool,
   code and prose routing, collected in-engine in compact form (e.g. ids plus a low-rank projection of `xf_L` instead
   of 12 KB per token-layer). Re-test cross-domain: the papers' 85-95 % on coarse MoEs did not transfer on 12k tokens.
   Even then the ceiling stays the bus (§2): a perfect predictor at budget ~1.5 / layer is worth a few ms, not tens.
2. **Fewer bytes per miss.** Cold experts in a smaller format for the host store (quality trade-off, KL-gated), or more
   VRAM residency (pinning a few GB less also restores RAM headroom: the box runs at ~0.9 GB free with periodic
   compaction).
3. **Speculative decoding on top** (DFly2 with a small draft-only head, device-side drafting, cost-aware draft length —
   `bespoke-infer/cores/vene-hy4-cuda/plans/hy4-core.md` P4 to-do). Verify rows add their own misses; prefetching them during drafting (group 1
   papers, WORKPLAN R4) uses the same bus.
4. **Combined own-layer + next-layer prefetch** needs separate channels (two posts for one layer must not satisfy each
   other's wait); low expected value given §7.
5. Housekeeping: the DMA tier deadlocked once in eager mode (`HY4_GRAPHS=0`) before the H-026 rework — re-check.

## 9. Reproduce

- Study data: `HY4_DUMP_RT=/mnt/barbara/bespoke/sim/hy4/rt HY4_GRAPHS=0 HY4_PF=0 HY4_PCIE_FRAC=0.6 … vene-hy4-cuda kld
  --gguf …IQ4_XS --base grawnch-2k.kld --ref grawnch-2k.kld` (do not combine with `HY4_DMA=1` in eager mode).
- Studies: `rt_analyze.py [R]`, `rt_analyze2.py [arms…]`, `rt_conf.py` (copy to `/mnt/barbara/bespoke/sim/hy4/`; GPU for
  the first two, CPU for the third).
- A/B: `python3 tools/hy4/bench_server.py --arm base: --arm pf2:HY4_PF_NEXT=2 --reps 2 --n 6 --warm 2`.
- Counters: `vene-hy4-cuda bench --gguf … --prompt "Write a long story about a lighthouse keeper." --tokens t.ids --n 150`
  with `HY4_PF_NEXT`, `HY4_PF_TOPM` set; the last line prints prefetched per token.
