# Ling-3.2-air core on VENE (`vene-ling32-cuda`): plan

Owner: 2026-11-23. Facts checked; all design decisions in §4 pinned by the owner on 2026-11-23.

Sources: inclusionAI's checkpoint (`huggingface.co/inclusionAI/Ling-3.2-air`, released 2026-11-23): `config.json`,
`modeling_bailing_moe_v3_vl.py`, `model.safetensors.index.json`, `README.md`, `chat_template.jinja`,
`generation_config.json`. Copy on VENE: `/mnt/chonker/models/Ling-3.2-air/` (`fetch.sh` / `fetch.log`, public download,
no token). Upstream inference: SGLang (`lmsysorg/sglang:dev-Ling-3.0-flash-VL`, NEXTN MTP) and vLLM
(`github.com/inclusionAI/vllm-ling-v3`). **No llama.cpp / GGUF support exists**, so there is no reference engine like
Strata or Maya on VENE: the reference is the FP8 checkpoint itself (§3, P0.3).

**Goal:** a new VENE core for Ling-3.2-air with our own quantization of the FP8 checkpoint, served by a new shell
config. Targets (D1, pinned 2026-11-23): **≥ 80 tok/s sampled decode, ≥ 2,000 tok/s prefill, 256k context.**

---

## 1. What we know

### 1.1 The architecture (`bailing_moe_v3`, same family as Ling-3.0-tiny)

The same family as `docs/LING-CORE-PLAN.md`'s Ling-3.0-tiny (`bailingmoe3`; that core, `cherry-ling-cpu`, is only a
skeleton, LOG L-001), scaled up and inside a VL wrapper (`BailingMoeV3VLForConditionalGeneration`).

- **Backbone:** 42 layers + 1 MTP layer (layer 42), hidden 2,560, vocab 157,184, untied head, RMSNorm eps 1e-6.
  Layers 0-1 dense SwiGLU (6,144); layers 2-41 MoE. Max position 262,144.
- **Layer kinds:** `layer_group_size` 6 → **MLA on layers 5, 11, 17, 23, 29, 35, 41** (7 layers); **KDA on the other
  35**.
- **KDA (Kimi Delta Attention):** 32 heads × 128 (q, k, v each 2,560 → 4,096), short causal conv (kernel 4, SiLU) on q /
  k / v, per-channel decay gate `f_proj` 2,560 → 4,096 with `A_log` (32) + `dt_bias` (4,096), `safe_gate`, lower bound
  −5.0, `beta = sigmoid(b_proj)` (2,560 → 32), q / k L2-normalized in the kernel, output `o_norm` = gated RMSNorm with a
  sigmoid gate from `g_proj` (2,560 → 4,096), then `o_proj` 4,096 → 2,560. No LoRA on f / g (`no_kda_lora`). Reference:
  fla's `chunk_kda` / `fused_recurrent_kda` (Triton). State: 32 × 128 × 128 per layer (2 MiB in F32) + conv tails.
- **Gated MLA:** 32 heads, **no q LoRA** (`q_proj` 2,560 → 32 × 192), `kv_a_proj_with_mqa` 2,560 → 512 + 64,
  `kv_a_layernorm`, `kv_b_proj` 512 → 32 × (128 + 128), qk 128 nope + 64 rope, v 128, scale 192^-0.5. **Head-wise
  sigmoid output gate** `g_proj` 2,560 → 32 (kept BF16 in the checkpoint). `dense` 4,096 → 2,560. RoPE theta 6e6,
  64 rotary dims, interleaved (`rope_interleave`); M-RoPE sections [8, 12, 12] reduce to 1-D for text. Cache per token
  per layer: 512 latent + 64 rope.
- **MoE:** router 2,560 → 512 in F32 (`router_dtype` fp32), sigmoid scores + `expert_bias` for selection, **grouped
  top-k**: 8 groups, group score = sum of top-2, keep 4 groups, top-8 experts; weights normalized (+1e-20) and scaled by
  2.5. Experts SwiGLU 2,560 → 768 → 2,560. One shared expert (768). **SwiGLU clamps** (gate ≤ L, |up| ≤ L): routed
  experts L = 4 on layers 35-41; shared expert L = 5 on layers 34-39 and 7 on 40-41; none elsewhere.
- **MTP:** one NEXTN layer (enorm / hnorm / eh_proj 5,120 → 2,560, MLA + MoE, final_layernorm), used by SGLang's
  NEXTN speculative decoding.
- **Vision:** Qwen3-VL-MoE-style ViT (27 layers, 1,152, patch 16, merge 2), 329 tensors, BF16, plus `linear_proj`.
  Later.
- **Chat:** `chat_template.jinja` (`enable_thinking` default true → "detailed thinking on"; preserved thinking; tools).
  BOS 156891, EOS 156892 / 156895. Recommended sampling: temperature 1.0, top-p 0.95, top-k 20, thinking on.
  Parsers `ling3` (reasoning, tool calls) in SGLang.

### 1.2 The checkpoint

127.9 B parameters stored: **FP8 E4M3 with 128 × 128 block scales** (`weight_scale_inv`, F32) for every linear except
`modules_to_not_convert`: vision, `linear_proj`, `lm_head`, embeddings, KDA `b_proj`, router `mlp.gate`, and the MLA
`g_proj` of layers 5…41 (BF16). 13 safetensors shards, ~128 GB. It does not fit VENE's 125 GB RAM as is.

### 1.3 The byte budget (decode, one token)

From the config (script in WORKLOG 2026-11-23):

| Item | Parameters | Bytes per token |
|---|---|---|
| Routed experts: 40 layers × 512 × 5.9 M | 120.8 B (2.21 MB/use at 3.0 bpw, 3.13 MB at 4.25) | 320 uses: 0.71 GB (3.0 bpw) … 1.00 GB (4.25 bpw) |
| KDA projections (35 layers) | 2.20 B | 2.2 GB at FP8 |
| MLA (7 layers) | 0.22 B | 0.22 GB at FP8 |
| Dense FFN (2), shared experts (40), router (F32) | 0.19 + 0.24 + 0.05 B | 0.43 GB + 0.21 GB router |
| Head (BF16 in the checkpoint) | 0.40 B | 0.80 GB BF16 / 0.43 GB at 8.5 bpw |
| **Dense total** | **3.21 B** | **≈ 3.4 GB at ~8.5 bpw**, ≈ 2.2 GB at ~5.5 bpw |
| KDA state (fixed, any depth) | | 73 MB read + written |
| MLA latent cache | 8,064 B/token (BF16) | 2.1 GB at 256k (≈ 1.1 GB at q8) |

Active ≈ 5.1 B parameters per token (model card: 5.5 B including the embedding row and norms). Compared with Hy4-Flash
(7.2 GB dense, 656 expert uses of 2.9 MB), **decode moves about a third of the bytes**.

VRAM (24 GB − 0.4 driver − 3.4 dense − 1.1 KV at 256k q8 − ~1.0 scratch) ≈ **18 GB for experts**: 40 % of a 3.0 bpw
expert set (45 GB), 28 % of a 4.25 bpw set (64 GB). Every expert set fits pinned in RAM.

### 1.4 What the hardware allows (rough, plain decode)

Dense at ~880 GB/s ≈ 3.9 ms; misses over PCIe + CPU tier ≈ 58 GB/s together (hy4-core §1.5):

| hit rate h | misses (of 320) | 3.0 bpw | 4.25 bpw |
|---|---|---|---|
| 0.5 | 160 | ~6 ms + 0.6 ms hits → ~95 tok/s | ~12.5 ms → ~80 tok/s |
| 0.7 | 96 | ~8.7 ms → ~115 tok/s | ~10 ms → ~100 tok/s |
| 0.9 | 32 | ~6 ms → ~165 tok/s | ~6.5 ms → ~150 tok/s |

Upper bounds, before launch overhead and the KDA recurrence; the point is that decode is far less offload-bound than
Hy4. Prefill: ~10.2 GFLOP of GEMMs per token → ~5,000 tok/s at 50 TF sustained; streaming the ~30-45 GB of
non-resident experts once per pass (1.3-1.9 s at 24 GB/s) needs passes of ≳ 8k tokens to hide. The chunked KDA kernel
is new work on our side (Flash Next's Gated DeltaNet kernels are the nearest relative).

---

## 2. Rules for this track

- New core `bespoke-infer/cores/vene-ling32-cuda` (library `bespoke-ling32-cuda`, binary `vene-ling32-cuda` with
  `serve`, `gpu-forward`, `kld`), its own `engine/SPEC.md` and `engine/LOG.md` (A-001…). Shell config
  `bespoke-infer/configs/shell-vene-ling32.toml`.
- Base it on the existing VENE cores: the Hy4 core's structure (MLA, MoE expert cache over a pinned host store, CPU
  tier, prompt path) and the Flash Next core's generic parts (`gguf.cu` kernels, staging / DMA pump, CPU tier, upload,
  prefill ring, Gated DeltaNet kernels as the starting point for KDA). Move shared code one module at a time; **every
  move leaves the Flash Next and Hy4 bundles byte-identical.**
- Rust from scratch: no llama.cpp / ggml at runtime. PyTorch / fla / vLLM only offline, for the reference (§3 P0.3).
- Quantization through the quant kit (`bespoke-infer/tools/quantkit`), logged in `docs/QUANT-DESIGN.md`.
- Every optimization is a toggle with a LOG entry; kernels get `kernel-kb` records. One engine on VENE at a time,
  `flock /mnt/barbara/bespoke/gpu.lock`; never build during a benchmark. The Hy4 track shares VENE's GPU.

---

## 3. Phases (proposed)

**P0 — inputs and the reference (no engine code).**
- P0.1 Download (running) and verify shard hashes against the HF index.
- P0.2 Tokenizer and template through `sdk/tokenize` (HF `tokenizer.json`); check BOS / EOS / thinking tags.
- P0.3 **FP8 reference logits.** A layer-streamed PyTorch reference on the 3090 (HF modeling code + fla
  `chunk_kda`, FP8 block-dequant to BF16 one layer at a time, activations held on the GPU / host between layers) that
  writes llama.cpp-layout KLD files (tokens + log-probs) over a 4 × 4,096 corpus (code, prose, templated chat with
  thinking, tool calls). This is the "BF16" reference every quant and every kernel is judged against. Cross-check the
  first logits against vLLM-ling-v3 if it builds for sm_86 (optional).
- P0.4 Routing profile from the reference run: per-(layer, expert) counts → hit-rate curves and residency sets.

**P1 status (2026-11-23):** Q4_K_M GGUF written (`/mnt/barbara/bespoke/models/Ling-3.2-air-Q4_K_M/`, 77.0 GB incl.
MTP; 14.6 min on VENE). KL vs the FP8 reference (softplus gate, 16 × 4,096): **0.091**, top-1 91.1 % (code 0.018,
prose 0.071, chat 0.074, tool 0.202). Groups alone: embedding (Q4_K) 0.034, experts 0.055, attention 0.067, head
(Q6_K) 0.0003. Noise floor: a 0.4 % random perturbation of the embedding alone gives 0.026 (the KL is tail-dominated:
median per-token KL ≈ 0.01; a few positions flip). Free improvement on the table: embedding rows at Q6_K / Q8_0 (it is
a row lookup from host RAM, no decode cost) → ≈ the floor for that group.

**P1 — quantize.** Quant kit run over the FP8 checkpoint (§4 D2), KL vs the reference, ≤ the R8 GPU budget.

**P2 kernel inventory (checked 2026-11-23 in `vene-flashnext-cuda/engine/kernels/gguf.cu`, shared by Hy4):**
Q6_K has the whole int8 family (`GQ_KERNELS` token GEMV, `GQ_MOE_KERNELS` gate/up + down, `GQ_GEMV2`,
`GG_MOE_GEMM*` prompt GEMMs); **Q4_K has only the float `GG_KERNELS` (gemv / deq rows / deq f16)** and Hy4's
`HY_F_KERNELS`. P2 adds Q4_K to the gq families (dp4a over int8 activations, llama.cpp `vec_dot_q4_K_q8_1` as the
reference design), the CPU tier's AVX2-VNNI Q4_K / Q6_K dots, and new kernels: KDA recurrent step (32 heads × 128 × 128
F32 state, per-channel decay, L2-normed q / k, delta rule), short conv (kernel 4) with a rolling tail, gated RMSNorm
(sigmoid gate), head-wise sigmoid MLA gate, grouped top-k routing (8 groups, top-2 sum, keep 4, top-8, sigmoid +
bias), SwiGLU clamps. Prompt path: chunked KDA (fla `chunk_kda` as the reference design, chunk 64, WY form).

**P2 — a correct core.** Every layer kind on the GPU, experts resident / staged / CPU tier, KL gate vs the reference
and vs the quantized model run through the reference (to separate quant error from engine error).

**P3 — speed.** Decode (graphs, fused KDA step, expert cache policy), prefill (chunked KDA, expert GEMMs, streaming),
depth points 8k / 32k / 128k / 256k.

**P2 / P3 standing (2026-11-23, VENE, `gen` hash-map prompt, greedy, 160 tokens; core LOG A-001…A-004):**

| Step | Decode | Prefill | Engine KL vs harness |
|---|---|---|---|
| A-001 correct path (every expert over PCIe, float GEMVs) | 15.5 tok/s | 30 | 0.0054 (code 512) / 0.0108 (prose 4k) |
| A-002 static residency (28.6 % of experts, calib profile) | 23.0 | 51 | same |
| A-003 adaptive cache (Hy4 hy_plan2 + hy_fetch), hit 0.83 | 43.6 | 56 | same |
| A-004 int8 activations (Q4_K unit with min term) | **56.4** (57.4 with reserve 700 MB, 32 staging) | **69** | 0.0070 / 0.0129 |

Per decode token now (nsys `sim/ling/dec3`): hy_fetch 9.4 ms of ~19 ms GPU (≈ 60 missed experts × 3.5 MB over PCIe
at ~22 GB/s); dense Q4_K GEMV 3.2 ms (~690 GB/s); expert kernels ~2 ms; head + Q6_K 0.8 ms; attention 0.55 ms; small
kernels ~2.5 ms. Cache decay 0.9-0.98 makes no difference.

A-005 (CPU tier, PCIe share 0.5): decode 59.2 tok/s — small win; decode is bound by ~8 ms/token of misses (≈ 58 ×
3.5 MB over PCIe) serially on top of ~9.6 ms of GPU work. Reaching 80 needs more tokens per pass (MTP, P4) and less GPU
work per token; prefill (≈ 80 tok/s vs 2,000) is the larger gap and goes first.

**Prompt-path design (2026-11-23, numbers from the byte budget):** prompt chunks of 8,192 tokens. KDA: the token-path
step kernel over the whole chunk in one launch (sequential per head, 32 blocks; ≈ 0.2 s per 4k tokens for 35 layers) —
no chunked kernel needed for 2,000 tok/s. Dense projections: f16 tensor-core GEMMs with K-quant tiles dequantized in
shared memory. MLA: non-absorbed (kv_b decompressed per head: d_k 192, d_v 128) causal flash attention, f16 MMA.
Experts: tokens grouped per expert (≈ 128 tokens per expert per layer at 8k), per-expert GEMMs; non-resident experts
(~70 % of 1.7 GB per layer) streamed host → VRAM ring on a copy stream one layer ahead, double-buffered (≈ 50 ms per
layer at 24 GB/s → 2.0 s per 8k chunk, hidden behind ~2 s of compute at ~40 TF). Reference designs: Hy4 `prompt.rs`
and Flash Next `prefill.rs` (prefill ring, staging halves, `gg_moe_gemm*`).

**Standing 2026-11-23 (late; LOG A-006…A-010):** prefill (8k chunks, 262k context) 32k 2,695 · 64k 2,739 · 128k 2,247
· 256k 1,651 tok/s — **parked by the owner** ("good enough"); remaining items listed in LOG A-010. Decode 51.5-57.3 tok/s
depending on how much VRAM the prompt path holds (A-010); target 80.

**P3 next, in order:**
1. ~~CPU tier~~ done (A-005, small win).
2. **Prompt path** (prefill ≥ 2,000 tok/s), design above: (a) KDA over whole chunks with the step kernel + chunk-wide
   conv; (b) f16 tensor-core GEMMs for Q4_K / Q6_K dense weights; (c) MLA prompt flash attention; (d) expert grouping +
   per-expert GEMMs over a streamed ring. Each step KL-gated with `engine_kl.py`.
3. **Decode:** CUDA graphs + small-kernel fusion, then MTP drafts (P4) for ≥ 80 tok/s.
4. Depth points 8k / 32k / 128k / 256k (MLA split-K attention at depth; q8 latent 1.1 GB at 256k).

**P4 — MTP drafts** (the checkpoint's NEXTN layer). **P5 — vision**, Flash Next features.

---

## 4. Decisions (open until the owner pins them)

| # | Question | Proposed | Pinned |
|---|---|---|---|
| D1 | Targets: decode / prefill tok/s, context | ≥ 80 tok/s sampled decode, ≥ 2,000 tok/s prefill, 256k | **2026-11-23 owner: as proposed** — ≥ 80 tok/s sampled decode, ≥ 2,000 tok/s prefill, 256k context |
| D2 | Expert weight format and bits | Own format per QUANT-DESIGN §4 at ~3.5-4.25 bpw, by sensitivity | **2026-11-23 owner: "literally just do a Q4_K_M quant to start with".** llama.cpp's Q4_K_M type rules as the spec (Q4_K base, Q6_K for `use_more_bits` ffn_down / attn_v layers and the head), no imatrix, encoded by our quant kit from the FP8 checkpoint (block-dequant → Q4_K / Q6_K); experts ≈ 68-72 GB, fit pinned in RAM. Own format later |
| D3 | Dense weights | Keep FP8 blocks as is (lossless vs the checkpoint, ~3.4 GB), dequant in-kernel | Subsumed by D2 (2026-11-23): dense follows the Q4_K_M rules too; KDA tensors have no llama.cpp rule → Q4_K (q/k/v/f/g/o), F32 for `A_log` / `dt_bias` / conv / norms / router |
| D4 | Reference | FP8 checkpoint, layer-streamed PyTorch + fla on VENE (P0.3) | **2026-11-23 owner: accepted.** PyTorch + fla + Triton in a venv on VENE; FP8 reference KLD over 4 × 4,096; the same harness on the Q4_K_M weights separates quant error from engine error |
| D5 | Priority vs the Hy4 track (shared GPU) | — | **2026-11-23 owner: Ling is first priority; the owner manages the GPU; this is the only session running.** Still one engine at a time and check for running engines before a launch |
| D7 | KDA gate form (found 2026-11-23, P0.3) | **softplus** g = −exp(A_log)·softplus(f + dt_bias) — not the config's `kda_safe_gate` form g = −5·sigmoid(exp(A_log)·(f + dt_bias)) that inclusionAI's HF code, their vLLM fork, llama.cpp's `bailingmoe3` and fla ≥ 0.4.2 implement. Evidence (FP8 reference, eval 16 × 4,096): NLL with the shipped gate *rises* with context (code 0.48 → 0.59 first → last 1k, prose 1.75 → 2.01, tool 2.34 → 4.09) and the model fails plain copies past ~1-2k tokens (row 12 pos 2232 "outr→anks": p = 0.0000 at 2,233 tokens of context, 1.0000 at 1,024 / 256 / 64); with softplus NLL falls with context (code 0.50 → 0.31, prose 1.74 → 1.50) and is lower in every class (code 0.424 → 0.352, prose 1.956 → 1.656, chat 2.088 → 1.937, tool 3.429 → 2.164). Independent judge: the checkpoint's own MTP head (MLA + MoE, no KDA) predicts t+2 better from softplus hidden states in every class (nll 0.444 → 0.429, 2.181 → 1.997, 2.033 → 1.992, 2.926 → 2.250). Not a kernel bug: fla's chunked (safe) kernel matches its sequential kernel to 0.2-0.45 % on all 35 layers with either gate. Engine: gate form is a toggle, softplus default. **Reopen if** inclusionAI publishes a fix / statement, or SGLang's day-0 image disagrees | **2026-11-23 owner: confirmed softplus** ("use the better, correct one that doesn't degrade at long context") |
| D8 | Embedding precision | Q6_K / Q8_0 / BF16 by measured KL | 2026-11-23 owner: any of them, up to BF16, whatever helps (row lookups cost nothing) — measured below |
| D9 | Quant v2 | — | **2026-11-24 owner: "fuck it, sure" (imatrix + Q8 attention) / "maybe grab a quant off the web"** → bartowski's imatrix + layout re-made by the quant kit in the engine's format (`bq4km`, `Ling-3.2-air-BQ4_K_M`): KL 0.089 → 0.047 (tool 0.196 → 0.105). Served |
| D6 | MTP / vision in v1 | Neither (P4 / P5) | **2026-11-23 owner: agreed** — v1 is text only, plain decode; MTP in P4, vision in P5 |
