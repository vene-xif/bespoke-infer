# Carry-over from JunkInfer, TinyInfer and RadianceMemory

Inventory of working optimizations in prior engines, with what each one means for Bespoke-Infer.
Decision (2026-11-06): **all working optimizations carry over, as designs.** Bespoke-Infer is a from-scratch Rust engine (DESIGN §4.1). Their code isn't ported word for word, since the Rust rewrite means llama.cpp/ggml no longer serve as a base. Each item is reimplemented from its source design doc (code may be consulted as reference) and re-measured on our engine. This document is the porting map, not the port.

Before porting any item, **open its source feature doc and port that design**. Do not port from this summary. (A
TinyInfer port of sparse attention made from memory tested the wrong variant and wrongly concluded it was no lever,
2026-11-02.)

## Sources

| Engine | What | Where |
|---|---|---|
| JunkInfer | Qwen3.6-35B-A3B (`qwen35moe`, and the Sage finetune) on 2× RX 580, Vulkan, EXL3 | docs repo: `cherry:/mnt/off/30-work/2026-10_aux1-gfx803-inference/github/junkinfer` (canonical: `vene:/mnt/chonker/projects/junkinfer`); engine (llama.cpp fork, branch `junkinfer`): `…/github/junkinfer-engine` |
| JunkInfer docs | stable feature descriptions | `engineering-SIREN/current/features/*.md`; status `STATE.md`; everything ever considered `candidate-ledger.md`; queue `open-paths.md`; hardware ceilings `physics.md`; gates `quality-gates.md` |
| TinyInfer | Ling-3.0-tiny (`bailingmoe3`, 7.9B-A1.3B) on CPU (AVX2), llama.cpp fork | `cherry:/mnt/off/30-work/2026-11_tinyinfer/tinyinfer` (`docs/PLAN.md`, `docs/crosspollination.md`) |
| RadianceMemory | KV memory system of the *radiance* engine (C++), Qwen 3.8 Flash Next on 2× R9700 (gfx1201), TP2. Apache-2.0, WIP | https://github.com/Code000-211/RadianceMemory: README (window residency), `docs/paper/Infinite_KV_Cache.pdf` (layouts, AutoQuant, noise floor, 22 negative results), `docs/KV-STREAMING.md` |

State as of JunkInfer `c753fbe` (2026-11-06) and TinyInfer `a78dfca` (2026-11-05).

## How JunkInfer is built, and why it matters for Bespoke

JunkInfer is the closest thing to a finished Bespoke bundle (in C++ on llama.cpp, which Bespoke does not use). Its core is **JDE** (JunkInfer Decode Engine): a
purpose-built decode path inside a llama.cpp fork. It shares weights, the KV cache and the device with ggml-vulkan
through an accessor API, and replaces the graph for decode ubatches. That is a "fat specialist module" (DESIGN §4.2), and it is evidence for the approach: ggml-vulkan decode ran at ~23 ms of
GPU time per token when the roofline says ~6 ms. Most of that came from ~1,500 dependent dispatches at ~7 µs each on
gfx803.

Each item below is tagged by the axis it specializes on (DESIGN §4.2): **D** = device (gfx803 / Vulkan), **A** =
architecture (`qwen35moe` hybrid: 30 Gated DeltaNet + 10 full-attention layers, 256 experts), **G** = generic.

## JunkInfer: working optimizations

Numbers are AUX-1 at the 100 W per-card cap unless noted. Feature docs are under `engineering-SIREN/current/`.

| # | Optimization | Axis | Status there | Measured effect | Bespoke notes |
|---|---|---|---|---|---|
| J1 | **EXL3 kernels**: trellis (mcg) decode in GLSL, stripe-major mat-vecs, fused Hadamard in/out stages, f16 codebook sum, BK16 prefill GEMMs, native loader from the EXL3 directory (no GGUF conversion) | D+G | default | stripe-major: 8192×2048 mat-vec 133 → 88 µs; f16 sum +3–5 % decode | Core of every bundle. Vulkan only; `vene` needs a CUDA port (exllamav3 is the reference). `exl3-support.md`, `native-exl3-plan.md` |
| J2 | **JDE one-shot tokens**: whole token in one `vkQueueSubmit`, replayed command buffers per token count, per-token params in a device buffer | D | default | part of 21 → 46 t/s (single card, IQ4_NL era) | The template for a specialist "decode step" module. `features/jde-decode-engine.md` |
| J3 | **Fused per-layer kernels**: GDN conv+silu+norms+gates+delta rule, router softmax+top-k, rmsnorm into the next mat-vec, fused output stage | A+D | default | GDN + router fusion: 39 → 46.3 t/s | Per-architecture graph. Same doc |
| J4 | **Expert memory hierarchy**: pinned host experts (GTT 24 GB, `--load-mode none`), VRAM cache with decayed-frequency policy, 16 swaps/token, async fills, zero-copy GPU reads of missed experts | D+G | default | pinned: prefill +35–50 %; swaps 16: 245k first reply 24.1 → 30.6 t/s | Needed on `cherry` and `aux1` (Sage doesn't fit). `features/expert-cache.md` |
| J5 | **Elastic expert slots** in the unused top of the KV tensors and in the idle ggml compute buffer | G | default | KV-tail slots: 262k decode 42 → 46.5 t/s | Free VRAM, worth it on any card. Same doc |
| J6 | **Expert placement / write-through / learned eviction**, router-trace simulator (`tools/routes/sim_cache.py`) | G | placement + write-through on | Belady gap 13.5 → 4.65 misses/token (eviction) | Prefetch was measured useless: the miss cost is PCIe bytes, not latency. Judge cache ideas by PCIe bytes/token |
| J7 | **Training-free sparse attention**, decode + prefill: 32-key pages with mean K / per-dim variance / mean V in the raw (un-rotated) basis, mass-estimate ranking, budget = max(64k, 50 % of ctx) from 32k, tail estimate for unselected pages, sink + recent pages; prefill keeps the last 4096 positions dense | A+G | default | decode 200k 25.6 → 32.4 t/s (TP2), prefill 151k 224 → 288 t/s; end-to-end KL 0.00125 (130k) / 0.00165 (261k) vs dense, about the size of q8_0 KV error | The "big win" in DESIGN §4.3. Its broadness finding is specific to hybrid models: on a dense model (Qwen 3.8 27B) attention is likely sparser, so re-measure the oracle ceiling first. `features/sparse-attention.md` |
| J8 | **KVarN-6 KV cache**: 128×128 tiles, Sinkhorn-style dual-axis variance balancing, 6-bit affine codes (208 B/cell vs q8_0's 272, −23.5 %), exact q8_0 window ring for the newest cells, sealing/unsealing, q8 slot files | G | default since 2026-10-31 | 200k decode 33.1 (q8) → 34.5 t/s; KL 0.00136 at 130k from scratch | Stored in place inside q8_0 tensors to avoid touching llama.cpp's allocator; a clean allocator saves the full 23.5 %. K6V5/K6V4 still open. `features/kvarn6-kv-cache.md` |
| J9 | **MTP speculative decoding**: model's own MTP head run inside JDE on the helper GPU, profiled 40,960-token draft vocab, IQ4_NL head, windowed draft attention (8192 cells), 2 drafts, p-min gated, lossless | A+D | default | Sage TP2: 46.4/55.1/49.7 → 47.4/62.8/55.3 t/s; 2 drafts 59.6 → 62.9 | Missing from DESIGN §4.4; Sage has its own MTP head. n=1–2 is specific to gfx803+EXL3, where verify doesn't amortize. `features/mtp-speculative-decoding.md` |
| J10 | **Tensor parallel on two cards (TP2)**: kv-head split for attention, GDN head split, expert ownership 0/1/2 with the hot 25 % on both, per-token balance, host-pinned exchange memory, relay thread, graphics-queue VkEvents | D+A | production | short 46.3 → 59.1 t/s, 245k 30.0 → 41.1 (full power) | `aux1` only. Asymmetric links (x16 + chipset x4 2.0). Teardown safety is mandatory (a hung gfx8 ring freezes the box). `features/tensor-parallel-two-gpus.md` |
| J11 | **TP2 JDE prefill** (two micro-batches, exchange queue, 8-bit exchange) | D+A | production | 80k: 128 (ggml) → 229 t/s | Intermittent ring timeout (S10) still open |
| J12 | **Own GCN flash-attention** for prefill (`ji_fa2`: scalar-register query rows, 2 keys per lane, query chunks under the GPU job timeout) and decode (`attn_hm` split-K + parallel `attn_merge`) | D | default | prefill FA −25 %; 247k decode 17.9 → 19.7 t/s | gfx803-tuned; retune or re-derive on RDNA2 |
| J13 | **Prompt reuse / small-prompt path**: prefix cache across turns, slot save/restore from disk (q8_0 files), batch ≤ 64 via JDE | G | default | 6.7k prompt 49.5 s → 1.4 s on reuse | Seed of the disk-KV feature in §4.4 |
| J14 | **Sampler**: top-k prefilter, SIMD top-10 for greedy drafts, lazy sampler clone | G | default | part of ~3 ms → less host time per step | |
| J15 | **Runtime switches** (`JI_RUNTIME_FILE`) for in-instance A/B | G | tool | | Precursor of ledger toggles; in-instance A/B beat across-instance A/B (±4 t/s noise) |
| J16 | **Host / box tuning**: GTT 24 GB, DPM forced high, CPU governor `performance` (schedutil cost 20–25 % decode), undervolt (+8.5 % decode, +11.5 % prefill at the cap), 100 W cap, `gpu_recovery=0`, lockup timeout, fan curve and thermal guard | D (machine) | boot services | see left | Belongs in the bundle's machine identity (§3), not in code |

Rejected there (do not retry without new evidence; the full list is in `candidate-ledger.md` / `open-paths.md`):
Quest page drop without a tail estimate, per-query-head selection, dynamic expert top-k, miss substitution, IQ4_NL LM
head (KL 0.0044 vs 0.00033), hybrid GGUF dense tensors, expert prefetch, LDS float atomics on gfx8, grouped expert
decode in verify, vLLM and HIP on gfx803. Also measured: n-gram speculation off on MoE because verify cost doesn't
amortize, except on code rewrites (37 → 50 t/s single card).

## JunkInfer: methodology that carries over (oracle side)

- KL vs a BF16 reference over fixed corpora: wiki, code, chat with tool calls, and long rows at 32k/128k/262k. KL is
  over the top-512 tokens plus a lumped tail. `quality-gates.md`
- **Rank approximations by KL vs the engine's own dense run**, check correctness first with a per-step numeric
  comparison, and keep KL vs BF16 as the overall number. KL vs BF16 is too noisy to rank small perturbations.
- **Never build references on a suspect path.** Graph-path references with lost layer-3 KV writes made two weeks of
  sparse numbers wrong. Check references for zero rows.
- Depth tests restore saved KV, never re-prefill. Decode tests use ≥ 1024 tokens. Every change reports decode and
  prefill t/s before → after. No averages across benchmarks: gate on the worst per-task regression.
- `physics.md`: per-machine ceilings; a measurement above a ceiling is a bug.
- VRAM over-commit on AMD doesn't fail. It silently evicts buffers to GTT and halves mat-vec speed. Check
  `mem_info_vram_used` / `mem_info_gtt_used`.

## TinyInfer: what transfers

TinyInfer is a CPU engine for a different model, so little of its code transfers to GPU bundles. What does:

| # | Item | Effect there | Bespoke notes |
|---|---|---|---|
| T1 | **Two-stage output head**: a cheap low-bit head copy picks ~1k candidates, then only those rows are computed exactly | +11 % decode | Not applicable to the EXL3 head, whose output Hadamard mixes 128-row blocks (JunkInfer #12). Applies to non-EXL3 heads |
| T2 | Bytes-per-token accounting split into dense vs routed | decides where to cut | Fits roofline reporting (§5.2) |
| T3 | Measure attention-mass concentration (cells needed for 90/99/99.9 % mass, per layer, per depth) before building sparse attention | | Run first on Qwen 3.8 27B |
| T4 | Expert locality: k consecutive tokens route to 0.76× (k=2) / 0.60× (k=4) of the independent-chance distinct experts | verify cheaper than estimated | Measure on Sage traces before tuning MTP draft count |
| T5 | Weights in anonymous memory (THP) instead of mmap | +2 % CPU decode | Check for the pinned host experts |
| T6 | P4 sparse attention ported faithfully to MLA on CPU | −13.7 % decode cost, +6.9 % KL at 16–32k: opt-in only | Confirms the design ports, and that gains start at depth |

## RadianceMemory: what transfers

Source design: Qwen 3.8 Flash Next (48 layers, QSA, a *trained* query-aware sparse attention whose indexer keeps the
top 512 four-token blocks, plus Gated DeltaNet and 512 routed experts). That is `vene`'s current model, so R1–R3 apply
there almost directly.

| # | Item | Measured there | Bespoke notes |
|---|---|---|---|
| R1 | **Window residency**: sink (512 tokens) + recent tail (= the indexer's window) stay in VRAM. The unread middle is demoted to a pinned host store. A per-layer on-card pager (`qsa_page`) copies the selected cold blocks into per-step scratch pages between selection and attention, with no host sync and byte-identical output. Block-table entries encode resident / empty / cold-slot. Bounded sweep after each decode step (≤ 64 blocks, one in flight, free only after the copy lands). Dense steps promote everything first. Ref-counted cold slots stay reusable by the prefix cache, and an unchanged block is re-pointed rather than re-copied | 200k: ~51 MiB instead of 4.80 GiB on the card per sequence; decode within noise (3–15 % in the paper); 32 × 128k sessions fit | Applies wherever selection is sparse and predictable. On Sage (training-free, ~50 % budget, broad attention) the middle is read too often: measure before building |
| R2 | **Per-layer KV layouts + measured search (`rad-autoquant`)**: seven layouts (i8h, fp8, fp8_v4, k6_v4, k5_v4, k4h_v4, …), three zero-bit transforms (Hadamard rotation, V-mean centring, V predicted from K by a calibrated affine map), int8 block keys split across ranks. The search runs each candidate on the device against a bf16-cache reference, solves a knapsack over per-layer costs, verifies and refits, then runs a second pass on the lower hull of the uniform layouts | near-lossless 9.56 KiB/token at KL 0.0065; fp8-equivalent 5.28 vs 6.75 KiB (−22 %); compact 3.76 KiB (−44 %, ΔNLL +0.0008) | The basis of DESIGN §5.3 and [KV-QUANT-DESIGN.md](KV-QUANT-DESIGN.md). The idea is KVarN-6's successor: a per-layer choice instead of one uniform format. KVarN-6 can be one candidate layout among them |
| R3 | **Noise floor**: re-running the bf16-cache model with only the prefill chunk size changed (64 vs 2048 tokens) costs KL 0.0243 on that model. Accumulation-order rounding flips MoE routing, then saturates. Judge KV recipes against it, with block-bootstrap intervals | | Belongs in the numerical oracle (DESIGN §5.1). Compare JunkInfer's "rank by KL vs own dense run" |
| R4 | **Drafter check**: the MTP head shares the last attention layer's cache. 2-bit V there cut acceptance 0.63 → 0.41 with the trunk's KL unchanged | | AutoQuant must score MTP acceptance as well as KL |
| R5 | **Prefill interleave** (`--prefill-interleave auto:1`): decode stays usable while a long prompt prefills | 64k prompt: a decoding session 12 → 42 t/s, prompt throughput halved | Relevant to subagents + long prompts |
| R6 | **Negative results** (22 methods): avoid 2-bit V in VRAM, fp8_v4, selection reuse across layers, hierarchical indexing, FP4, learned and data-adaptive rotations, outlier retention, importance-driven demotion | | Read paper §8 before proposing any of these |

## HyperQwen (vLLM patches): what transfers

`syv-ai/HyperQwen`: Qwen 3.8 27B on one 24 GB card via patched vLLM (127 t/s single user, 150k–262k context, MTP / DFlash speculation, vision).

| # | Item | Measured there | Bespoke notes |
|---|---|---|---|
| H1 | **Vision tower in host RAM, bulk-copied per block per forward** (PR #36). `patch_embed` / `pos_embed` stay resident | 879 MiB tower: 308 MiB peak VRAM, 333 ms vs 296 ms resident per 8192-patch image, bit-exact; zero-copy UVA 3327 ms | DESIGN §4.5 option 1 |
| H2 | Qwen 3.8 27B single-card serving recipe (requant pipeline, speculation modes) | see repo | Prior art if `cherry` takes Qwen 3.8 27B; not yet read in depth |

## What this means for the design (open, to settle in the Q&A)

1. JDE is a whole decode engine per (device, architecture), not small kernels. That sets the specialist module
   boundary for §4.2.
2. ~~Keep llama.cpp or ggml?~~ Settled 2026-11-06: neither. Everything is written from scratch in Rust, including
   the server, loader and tokenizer that JunkInfer got from llama.cpp.
3. Several JunkInfer mechanisms rely on gfx803 quirks (graphics-queue events, L2 not invalidated mid-submission, no
   SDMA queue). RDNA2 on `cherry` needs re-testing before any of that is reused.
4. MTP should be added to DESIGN §4.4. Prompt-lookup speculation should be marked conditional: it was measured not to
   pay on MoE+EXL3 on gfx803 except for code rewrites.
