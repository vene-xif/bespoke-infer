# LING CORE — plan for `cores/cherry-ling-cpu`

Draft, 2026-11-20. Owner: vene. Ling track. Two other sessions share the tree: the VENE Flash Next agent
(`cores/vene-flashnext-cuda`) and the CHERRY quant-study agent. This track touches neither.

## Goal

Serve **Ling-3.0-tiny** (inclusionAI, `bailingmoe3`, 7.9B total / 1.3B active) on **CHERRY's CPU** (Ryzen 5 5500,
AVX2, DDR4-3200 dual channel) through the shell, as a from-scratch Rust core. Target (owner, 2026-11-20): **parity
with TinyInfer's engine (TIE) on the same `i-quality` GGUF, then beat it**, the way the VENE core chases Strata.

TinyInfer is a llama.cpp fork, so it is a **specification and a baseline, not code** (bespoke-infer/CLAUDE.md).
Source docs: `cherry:/mnt/off/30-work/2026-11_tinyinfer/tinyinfer/docs/` (`PLAN.md`, `engineering-log.md`,
`P1-cpu-decode.md`, `P2-cpu-prefill.md`, `decode-efficiency.md`, `P4-sparse-attention.md`) and
`~/ling3-cpu-optimization-plan.md` (ik_llama analysis, int8 ceilings, KDA kernel notes).

## Milestone-1 scope (owner, 2026-11-20)

- Single stream. Decode and prefill, contexts up to **32k**.
- Served through `sdk/serve` + the shell (OpenAI-style chat), with the chat template and thinking switch.
- Weights: the existing **`i-quality` GGUF as is** (Q6_K / Q5_K / IQ4_XS / Q8_0 / F32). No quant decisions here; an
  own format can come later from the quant-study track.
- Gated on KL against TinyInfer's BF16 reference.

Non-goals (v1): 2-4 streams, 128k context, Vulkan, speculative decoding, sparse MLA attention, own quant format.
They stay possible: shapes stay batch-ready where it costs nothing.

## Verified state (checked 2026-11-20)

| Fact | Value |
|---|---|
| Weights | `/mnt/dura/models/Ling-3.0-tiny-i-quality.gguf` (5.76 GB). Also `i-compact` (3.98 GB, KL 6.4× worse) |
| Arch | 24 layers, hidden 1536, vocab 157,184, untied head, no MTP, rope base 6e6, rms eps 1e-6, ctx 131,072 |
| Attention | 18 **KDA** layers (16 heads × 128, short conv 4 on q/k/v, safe gate, lower bound −5); 6 **MLA** layers 3/7/11/15/19/23 (16 heads, q_lora 256, kv_lora 512, rope 64, key 192, value 128, latent 576 per token) |
| FFN | layer 0 dense 4608; layers 1-23 MoE: 128 experts × 512, top-8 + 1 shared, sigmoid grouped routing (8 groups, top 4) with `exp_probs_b` bias, norm + scale 2.5 |
| Tensor types | KDA/MLA projections, head, embedding: Q6_K; `attn_k_b`: Q8_0; shared experts: Q8_0; routed experts: Q6_K (9 layers) / Q5_K (10) / IQ4_XS (4); norms, conv, `ssm_a`, `dt_b`, router: F32 |
| Tokenizer | GGUF says `gpt2` / pre `bailingmoe2`. `sdk/tokenize` loads HF `tokenizer.json`: copy it from VENE `/mnt/chonker/ai/models/Ling-3.0-tiny` |
| BF16 reference | TinyInfer `data/bf16_c4096_3ch.kld` (1.9 GB, 3 × 4096) and `bf16_c32768_1ch.kld` (5.2 GB, 1 × 32768): llama.cpp KLD files (tokens + BF16 log-probs) |
| BF16 weights | VENE `/mnt/chonker/ai/models/Ling-3.0-tiny` (HF) and `Ling-3.0-tiny-BF16.gguf`. Policy (2026-11-20): new BF16 references are produced on VENE (when its GPU is free; not now); on CHERRY BF16 is only ever mmap'd or layer-streamed, never loaded resident |
| Machine | CHERRY: Ryzen 5 5500 (Zen 3, 6C/12T, AVX2 + FMA + F16C, **no VNNI / AVX-512**), 31 GB RAM, measured read ceiling 45.4 GB/s |
| Reusable | `sdk/weights` (GGUF loader + dequant), `sdk/tokenize`, `sdk/sample`, `sdk/serve` (`Backend` trait), shell, `crates/oracle`, `crates/cpu` (spin pool; its GGUF kernels assume AVX-VNNI, so they need an AVX2 `maddubs` path) |

## Baseline to match (TIE on CHERRY, TinyInfer PLAN / log, 2026-11-04)

| Metric | TIE | ik_llama |
|---|---|---|
| decode, server, 1 stream, short | 43.5 t/s | 37.6 |
| decode, llama-bench, short / 8k / 32k | ~42 / ~35-37 / ~25-26 t/s | 42 / ~35 / ~23 |
| prefill pp512 d=0 | ~306 t/s | ~300-320 |
| prefill 9.5k / 27.6k (server) | 269 / 195 t/s | 199-230 / 158 |
| KL vs BF16 at 4k / 32k | 0.0140 / 0.0130 | 0.0142 / 0.0125 (stock) |

These numbers are 2 weeks old and CHERRY is a desktop (±5-10 %). **Step 0 re-measures TIE here, interleaved with
ours, on today's machine state.** The parity bar is that re-measurement.

## Where the time goes (spec)

Decode is memory-bound: ~920 MB/token (projections 319, routed experts 309, head 198, shared 58, rest 36), plus
~38 MB/token of KDA state reads and writes. 45.4 GB/s → ~49 t/s at 100 % read efficiency. TIE runs ~84-90 % of that.
Prefill is compute-bound: ~1.8 GOP/token of int8 weight matmuls against a measured ~490 GMAC/s AVX2
`maddubs` + `madd` + `add` ceiling. Depth is MLA attention: ~0.21 MFLOP per context token per decoded token.

## Layout (the VENE / Sage core flow)

```
bespoke-infer/cores/cherry-ling-cpu/
  Cargo.toml            thin bin: serve | gen | forward | kld | bench
  src/main.rs
  engine/               lib `bespoke-ling-cpu`: weights, state, step program, kernels
    SPEC.md  LOG.md
    src/{lib.rs, model.rs, kda.rs, mla.rs, moe.rs, head.rs, pool.rs, kernels/{q6k,q5k,iq4xs,q8_0,act}.rs}
bespoke-infer/configs/shell-cherry-ling.toml
```

The engine implements `sdk/serve::Backend` (reset / step / prefill / snapshot / restore / checkpoints). The KDA
conv + recurrent state (~19 MB) and the MLA latent cache form a checkpoint. Every optimization is an env toggle with
a LOG entry (speed, memory, KL).

## Steps

Each step ends with a LOG entry (done / measured / reproduce command / learned / next) and passes its gate.

| # | Step | Gate |
|---|---|---|
| 0 | **Baselines and oracle access.** Re-measure TIE (llama-bench tg/pp at 0 / 8k / 32k; server 1-stream decode + prefill 9.5k / 27.6k) on today's CHERRY. Reader for llama.cpp KLD files in `crates/oracle` (or the core's `kld` command). Copy `tokenizer.json`. Bandwidth probe → `machines/cherry.toml` CPU section, if stale | baseline table recorded; KLD reader round-trips TIE's own file |
| 1 | **Scaffold + loader.** Crates, GGUF tensor map for `bailingmoe3`, weights in anonymous memory with THP (TinyInfer: +2 % vs mmap; mmap fallback when RAM is short), tokenizer + chat template check against llama.cpp's tokenization of the corpus | token ids identical on the KLD corpus |
| 2 | **Reference forward (scalar f32, dequantized rows).** The full step program (P1 doc): KDA conv + gated delta rule, MLA absorbed decode attention, grouped sigmoid routing, dense layer 0, head. Simple, slow, readable: the in-repo float reference | teacher-forced KL vs BF16 on the 4k file ≈ 0.014 (within noise of TIE's 0.0140) |
| 3 | **Decode engine v1 (AVX2).** Persistent pinned spin pool (6 threads); fused KDA input GEMV (q/k/v/f/g/beta in one phase); per-type GEMV kernels against q8 activations (Q6_K, Q5_K, IQ4_XS, Q8_0); MoE gate+up for 8 + 1 experts as one phase, down with row-owned summation; BF16 router copy (exact); fused KDA recurrence per state row; blocked MLA decode attention (3 cells × 4 heads, vectorized softmax) | KL ≤ gate; decode ≥ TIE short / 8k / 32k |
| 4 | **Prefill engine.** int8 GEMMs (per-type direct kernels, repack where measured faster); chunked KDA prefill (key-major state slices, ik formulation); non-absorbed MLA prefill with the decompressed-KV block cache; last layer only for output rows; router as a tiled GEMM | KL ≤ gate incl. engine prefill; prefill ≥ TIE at pp512 / 9.5k / 27.6k |
| 5 | **Serve.** `Backend` impl, KDA-state checkpoints for the prompt cache, shell config, sampler top-k prefilter, thinking switch; server-level A/B vs TIE (`ling3_cpu_tie` flags) | chat works end to end through the shell; server decode / prefill ≥ TIE |
| 6 | **Beat TIE.** Candidates, each a toggle measured on its own: two-stage head (T1: q3_K/q2_K candidates + exact rows, +7-11 % decode in TIE), f16/bf16 KDA state (halves ~38 MB/token; KL check over long generations), per-phase load balance, prefetch during compute-bound stretches (est. ≤ 1-2 %), KDA prefill fusion, attention at depth | each toggle: KL gate + interleaved A/B; target **+10 %** over re-measured TIE on decode and prefill, short and at 32k |

## Gates and methodology

- **Quality:** teacher-forced KL vs the BF16 KLD files (4k file for every change; 32k file for attention / KDA /
  depth changes). Ranking approximations: KL vs our own exact-engine run (TinyInfer's lesson: KL vs BF16 cannot rank
  variants near the quantization floor).
- **Speed:** warm up; medians; interleave ours with TIE on the same machine state; report % of the read ceiling
  (decode) and of the int8 ceiling (prefill) per phase.
- **Determinism:** greedy fingerprints run to run.

## Machine rules for this track

- `va-llm-ling.service` (the voice assistant's LLM, TIE on :5050) is **stopped and stays stopped** (owner,
  2026-11-20). TIE baselines run as one-off processes, never alongside our engine.
- One 5.8 GB model process at a time. RAM is tight: ~3.8 GB available on 2026-11-20 with the desktop, `strata-poly`
  and Firefox resident. Check `free` before loading. Anonymous-memory loading needs the room; otherwise use mmap.
- CHERRY is shared with the quant-study session (its own clone) and the ASR service on the GPU. CPU benchmarks are
  noisy; interleave.
- Stage only this track's paths.
