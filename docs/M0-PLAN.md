# M0 plan: Qwen3.8-Flash-Next on `vene`

> **Historical (2026-11-16):** M0 was met; the EXL3-era plan. Current plan: `docs/WORKPLAN.md`.

> The plan for milestone M0 (DESIGN §9): Bespoke-Infer serves the official Flash Next on `vene` at **≥ 50 t/s decode
> and ≥ 500 t/s prefill** on W1–W5, with chat, tools and prefix caching over the OpenAI API, correct against the
> references. Agent-written (2026-11-06), owner reviews afterwards. Modules get their own `SPEC.md` + `LOG.md` when
> work on them starts (DESIGN §5.4a).

## 1. The model, as implemented

Tech report: arXiv 2608.30320 (125 B parameters + 51 B off-accelerator n-gram tables, 6 B active). Source of truth: `transformers/models/qwen4_exp/modeling_qwen4_exp.py` (Apache-2.0) and exllamav3's
`architecture/qwen4_exp.py` + kernels (MIT, has parity tests for every unusual part). Config:
`Qwen/Qwen3.8-Flash-Next` `text_config`.

| Part | Shape / rule |
|---|---|
| Residual stream | **4 hyper-connection streams** × 2560 = 10,240 wide (`hc_count` 4). The embedding is repeated ×4. A final `hyper_connection_mixer` folds the 4 streams back to 2560 before the head |
| Gated residual (2 per layer) | RMSNorm (grouped per 2560) → low-rank mix: down 10240→320, SiLU(·/4), up 320→10240, sigmoid → weighted mean over streams = sublayer input (2560). Inject: `2·sigmoid(W·x/4)` (10240→4) weights the sublayer output into each stream |
| Layers | 48: pattern `G G G A` × 12 → **36 Gated DeltaNet**, **12 full attention with QSA** (layers 3, 7, …, 47) |
| Gated DeltaNet | 16 key heads × 128, **48 value heads** × 128; `in_proj_qkv` 2560→10240, `in_proj_z` 2560→6144, `in_proj_a/b` 2560→48; conv1d k=4 over qkv; gated RMSNorm; `out_proj` 6144→2560; f32 state 48×128×128 per layer |
| Attention | 24 q heads, 2 kv heads, head dim 256; q_proj emits q + **sigmoid output gate**; q/k RMSNorm; partial RoPE 25 % (64 dims), interleaved M-RoPE sections [11, 11, 10], θ = 1e7 |
| QSA indexer | `index_qk_proj` 2560→(4 + 1)×128; q RMSNorm + RoPE; keys mean-pooled over **4-token blocks**, RMSNorm, RoPE at block start. Score = Σ_heads relu(q·k)/√128. Keep the **top 512 blocks** (2048-token budget) plus the incomplete tail block. Attention runs only over selected tokens |
| MoE | **512 experts, top-10**, softmax → top-k → renormalize (`norm_topk_prob`); expert FFN 2560→640→2560 (SwiGLU); shared expert 640 with sigmoid gate |
| N-gram / PLE | One PLE layer, injected **before layer 1** (`ple_layer_ids` [2] → layer index 1). 2- and 3-gram hashes (splitmix64 multipliers, XOR, mod prime per head, seed 1234, EOS-segmented history) → **16 heads × 160 dims** looked up in a ~320 M-row table. key/value projections, a per-stream sqrt-signed sigmoid gate, a dilated (×3) depthwise conv k=4 with SiLU. History state: last 2 token ids + conv state |
| Head | LM head 248,320 × 2560 (6-bit in the pinned quant), untied |
| MTP | 1 full-attention layer (later milestone) |
| Vision | 27-block ViT, 1152 wide (later milestone) |

Per token at the pinned 3.68 bpw (estimates): dense weights **3.63 B params ≈ 1.67 GB** (GDN 2.09 B, attention 0.62 B,
hyper-connections 0.63 B, shared expert + router 0.30 B), routed experts active **2.36 B ≈ 1.09 GB** (480 expert
reads of ~2.26 MB), head ≈ 0.48 GB. All experts: **120.8 B params ≈ 55.6 GB**. KV: **27.6 KB/token** f16 (K/V of 12
layers + indexer keys): 1.8 GB at 64k, 7.2 GB at 262k. GDN state: **113 MB per sequence**. N-gram read: ~5 KB/token.

**Correction from measurement (2026-11-06, exl3 LOG L-001):** the pinned self-calibrated quant stores dense and
shared-expert tensors at **7 bits** and routed experts at **3.5 bits**, not a uniform 3.68. Dense weights are
therefore ≈ 3.63 B × 7/8 ≈ **3.2 GB** read per token, routed experts ≈ 2.36 B × 3.5/8 ≈ **1.03 GB** per token
(~2.15 MB per expert), and all experts ≈ **53 GB**. The figures below are adjusted accordingly.

## 2. Physics on `vene` (ceilings; a measurement above one is a bug)

- 3090: ~936 GB/s, sm_86 tensor cores, at the permanent 280 W cap. PCIe gen4 ×16: ~25 GB/s practical. DDR4 dual
  channel: ~45–50 GB/s. 6 cores AVX2. NVMe SN850X for the n-gram table.
- **VRAM plan (24 GB):** dense weights (7-bit) + head (6-bit) + embeddings ≈ 4.4 GB, KV at the M0 context (64k) ≈ 1.8 GB, GDN
  state 0.1 GB, activations/scratch ~1 GB. That leaves **~16 GB for an expert cache, ≈ 7,400 of the 24,576 experts
  (~30 %)**. Strata reports ~8,300 slots in the same situation.
- **Decode, no speculation:** GPU-resident bytes/token ≈ 3.2 + 0.48 + hits × 1.03 GB (≈ 4 ms at 936 GB/s). At a 70 % hit rate, misses
  are ≈ 144 experts ≈ 325 MB/token. Over PCIe that's ≈ 13 ms, on the GPU ≈ 3–4 ms. **Ceiling ≈ 55–60 t/s if misses
  stream over PCIe serially.** M0's 50 t/s is reachable, but only with a good hit rate and with misses overlapped
  (CPU computes some misses from RAM while the GPU computes hits, Strata's split). Strata's 99–111 t/s comes on top
  of MTP (4 drafts, ~88 % acceptance), which is after M0.
- **Prefill:** ~12 GFLOP/token → 500 t/s ≈ 6 TFLOP/s, far below the 3090's tensor peak. The bound is **streaming all
  55.6 GB of experts over PCIe per ubatch** (~2.2 s). With ubatch 4096 that caps prefill at ≈ 1,800 t/s. Big
  ubatches plus overlapping the next layer's expert upload with the current layer's compute is the design (JunkInfer
  / Strata).

## 3. Oracle first

| # | Piece | What | Done when |
|---|---|---|---|
| O1 | Reference ingest | Survey of all public sets: `cherry:/mnt/off/30-work/2026-11_kld-reference-datasets/` (2026-11-06). For Flash Next: **(a)** `jyohukuchan/qwen38-flash-next-bf16-logits` (exllamav3 BF16, FP32 full-vocab, 21 cases, 31,809 scored positions, model rev `de4b8e4…`; local copy in `vene:backends-ab/kl-ds/`); **(b)** `nitinpanj/Qwen3.8-Flash-Next-reference-logits` (BF16 full-vocab, 5,656 positions, made by a *different* engine in f32 on CPU, and the only set crossing the 2,048-token QSA budget, at 4,096). **Split by case:** tune = (a) WikiText-2 rows + short prose/arithmetic/structured cases; held-out = (a) agent, code and both 4,097-token cases + all of (b), so held-out also differs in engine. Log every held-out read. **Capture warning from (a)'s card:** chunked prefill vs serial capture moves mean KL by ~0.06, so score each case as one prefill, as the references were made. (a)'s candidate-path noise floor is 0.0149. Token-id corpora for future references: `Vemloir/Qwen3.8-Flash-Next-evaluation` (agentic + multilingual), turboderp's `qbench_prompts.json` | split file committed, checksums pinned |
| O2 | Fidelity metrics | Mean KL, top-1, KL p99, EAR, ΔNLL over the valid vocab in f64, matching `compare.py` exactly. Paired per-position differences, block bootstrap | reproduces the published EXL3 3.05 candidate's numbers from its logits |
| O3′ | **CPU reference modules** (in use while O3 is unavailable) | A slow, plain Rust f32/f64 implementation of each module (EXL3 dequant, hyper-connections, GDN, QSA indexer + attention, MoE, n-gram/PLE, head), ported from the transformers reference. GPU kernels are tested against it on random and real inputs. End-to-end KL vs the published references (O2) checks that our shared reading of the model is right | every module has a CPU reference with unit tests |
| O3 | **Engine-parity oracle** | exllamav3 (MIT) runs **our exact pinned quant** on `vene` (forcing its **sequential expert path**: a KV study on this model found exllamav3's fused MoE path non-deterministic, KL 0.0048 FP16 vs FP16) and dumps per-layer activations (sublayer inputs/outputs, router picks, QSA selections, logits) for a few short prompts. Our modules are tested against these numbers layer by layer, tighter than end-to-end KL can resolve. exllamav3 is an offline measuring tool only | dump files for 3 prompts × all 48 layers |
| O4 | Workload runner | W1–W5 from `backends-ab` against any OpenAI endpoint, interleaved A/B with medians (DESIGN §9) | reproduces a Strata run within its noise |
| O5 | Determinism check | same seed → identical tokens with batch size, step width and prefill chunking varied (DESIGN §4.7) | runs in CI-style `bespoke eval` |

## 4. Modules for M0

Scaffold (Rust, shared across bundles):

| Module | Content |
|---|---|
| `core` | CUDA via `cudarc`: device, streams, events, pinned host memory, VRAM arena, kernel loading (nvcc-built cubin/PTX, sm_86) |
| `loader` | safetensors + index, EXL3 tensor sets (`trellis`, `suh`, `svh`, `mul1`), config → architecture binding, n-gram table file mapping |
| `text` | HF `tokenizers`, `minijinja` chat template (model default + override), Qwen tool-call parsing (`<tool_call>` XML/JSON), reasoning split into `reasoning_content` |
| `server` | `axum`: `/v1/chat/completions`, `/v1/completions`, streaming SSE incl. `tool_calls` deltas |
| `sched` | single active sequence plus queue for M0 (`wait` policy), prefill chunking, stop conditions |
| `sampler` | CPU first for M0: temperature, top-k/p, min-p, penalties, seed. The full set and GPU sampling come later |
| `prefix-cache` | exact prefix reuse in VRAM: attention KV + indexer keys per block, GDN state + conv + n-gram history snapshot at the end of each served prompt |

Specialist (Flash Next × sm_86):

| Module | Content | Prior art to port (licence) |
|---|---|---|
| `exl3-cuda` | EXL3 trellis GEMV (decode) and GEMM (prefill) for any K, incl. mixed per-tensor widths; Hadamard in/out stages | exllamav3 `exllamav3_ext/quant/*` (MIT) |
| `hc` | gated-residual mix + inject, fused with neighbouring norms | exllamav3 `modules/hyperconnections.py`, `test_hc_mix_fused` (MIT) |
| `gdn` | conv1d + gated delta rule: recurrent (decode) and chunked (prefill), gated norm | exllamav3 `gdn.cu` (MIT); JunkInfer GDN fusion (design) |
| `qsa` | indexer (block-pooled keys, scores, top-512), sparse attention over selected tokens, KV layout for later window residency | exllamav3 `qsa_indexer.py`, `qsa_triton.py`, `cache/qsa.py` (MIT); RadianceMemory (design) |
| `moe` | router + top-10, **expert cache in VRAM** (byte-sized slots, frequency policy, seeded from routing traces), miss path: GPU zero-copy from pinned RAM vs CPU AVX2 compute vs both. Chosen by measurement | JunkInfer expert hierarchy (design); exllamav3 `cpu/moe_handoff.cu` (MIT) |
| `ngram` | hash ids on the GPU or CPU, gather from the **BF16 PLE table on NVMe** (io_uring / pread, async one step ahead: the ids for token t+1 only need tokens ≤ t), PLE layer | exllamav3 `ngram.cu`, `ngram_embedding.py` (MIT) |
| `head` | embedding lookup, final mixer, LM head GEMV + logits | — |
| `step` | the whole decode token as **one CUDA graph** (JunkInfer's one-shot token on CUDA), per-step params in device memory | JunkInfer JDE (design) |

## 5. Order of work

1. **Skeleton + oracle O1/O2** (Rust workspace, `cargo deny`, reference reader, metrics), verified against the
   published candidate logits. No GPU needed.
2. **Toolchain on `vene`** (rustup, CUDA toolkit for driver 610.57), the pinned quant download, exllamav3 for O3,
   and the parity dumps.
3. **Correct-first forward pass**: every module in a plain CUDA form, all experts streamed (no cache), each module
   checked against the O3 dumps, then end-to-end KL on the tune split. Speed doesn't matter yet.
4. **Speed to M0**: expert cache + miss overlap, CUDA-graph decode step, large-ubatch prefill with layer-ahead
   expert upload, fused hc/norm/gdn kernels. Measured per step with roofline reporting.
5. **Serving**: tokenizer/template/tool parsing, server, prefix cache, sampler. W1–W5 runner against our endpoint.
6. **M0 gate**: ≥ 50 / ≥ 500 t/s on W1–W5, KL/top-1 on held-out recorded (the Strata bar comes from the re-baseline),
   determinism check passes.

## 6. Risks and how they're handled

- **Expert hit rate decides decode.** If the steady-state hit rate is well below ~70 %, 50 t/s without MTP may be
  out of reach. Mitigations in order: CPU computes part of the misses in parallel, placement seeded from routing
  traces, eviction tuned in a trace simulator. If still short, MTP moves into M0, and the STATUS entry says so.
- **QSA selection must match exactly.** A different top-512 choice changes outputs discretely. Ties and score
  precision must follow the reference (f32 scores), checked against O3 selections.
- **N-gram hashing** uses 64-bit integer arithmetic with wrap-around. It's bit-exact or wrong, so it's checked
  against exllamav3's `test_qwen4_ngram_parity` cases.
- **`vene` is also a daily machine, and its 3090 has fallen off the bus before.** Runs are resumable, and `dmesg` is
  checked after heavy runs.
