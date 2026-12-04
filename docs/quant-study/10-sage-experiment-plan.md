# 10 · Sage-first quantization experiment plan

Written 2026-11-20 (agent, from the design session with the owner). Status: **E0.1-E0.3 and E0.5 built and
validated; E0.7 partly (scalar tables + IQ lattice formats); first E1 runs in progress** — see §13 and the kit's
`bespoke-infer/tools/quantkit/README.md`.

This document is meant to be executed by an agent with **no other context**. It explains what we are building, why,
where everything is, and — step by step — how to verify or falsify every technique in the current quantization design.
Read §0-§4 once before starting any experiment; each experiment in §6-§10 is then self-contained.

---

## 0. How to use this document

- **Order:** §5 (infrastructure) first, then experiments in the order of §11. Each experiment lists its dependencies.
- **Every experiment has the same shape:** *Tests* (which design decision), *Claim*, *Setup*, *Procedure*, *Measure*,
  *Keep / kill rule*, *Outputs*, *Cost estimate*, *Pitfalls*. Cost estimates are the planning agent's guesses; replace
  them with measured numbers in §13.
- **Where results go** (all three, every time):
  1. this file's §13 (one row per experiment run, plus a short note);
  2. the owning core's `engine/WORKLOG-*.md` (a dated entry: what was tried, result, next step — owner's standing rule);
  3. `docs/QUANT-DESIGN.md` §6 — update the status / evidence column of the decision the experiment tests, and §4 if
     the design changes. Never delete decision rows; mark them superseded.
- **If a result contradicts this plan,** the result wins: update the plan, note why, and continue.
- **Ask the owner before:** downloading anything large not listed here, spending GPU time beyond an experiment's
  estimate by more than ~2×, or changing the design's direction (e.g. dropping stage B). Otherwise proceed.

## 1. Background: what we are doing and why

**Project.** Bespoke (repo `/home/vene/Projects/Bespoke`, canonical git on VENE `/mnt/chonker/projects/bespoke`) is a
model-optimization factory for local LLMs on the owner's consumer machines. Two inference engines matter here: the
VENE engine (CUDA, Qwen3.8 Flash Next, 3090) and the CHERRY engine (Vulkan, Sage A1.5, RX 6900 XT). Both run large
mixture-of-experts (MoE) models whose experts don't fit in VRAM, so many experts are served from system RAM and decoded
on the **CPU** (AVX2). A weight format must therefore be cheap to decode on GPUs *and* on CPUs.

**Goal of the quantization track.** Our own weight format and quantization pipeline that beats existing quants on
quality per byte (KL divergence to the BF16 model) at **2-3 bits per weight (bpw)**, is producible on VENE alone
within **≤ ~6 GPU-hours for a Flash-Next-sized model** (requirement R8), and decodes fast on CUDA, Vulkan and AVX2.
The full design and its decision log: `docs/QUANT-DESIGN.md` (requirements R1-R12 in §3, design in §4, decisions
D-001… in §6). **Read QUANT-DESIGN §3, §4 and §6 before changing anything.**

**Why Sage first (owner, 2026-11-20).** Sage A1.5 (35B total, ~3B active) is ~4-5× smaller than Flash Next (≈168B
total), so every experiment runs several times faster, the whole BF16 model fits in VENE's RAM, and CHERRY needs a Sage
quant anyway (its current EXL3 quant is being dropped because EXL3 is too slow to decode on CPU, D-010).

**The design under test (QUANT-DESIGN §4, "v0"), in one paragraph.** Two stages. **Stage A (quantization):**
choose bits per tensor/expert (allocation) → rotate weights with a randomized Hadamard transform so outliers spread out
(folded into neighbouring weights, QuaRot-style) → quantize to a grid (non-uniform 16-entry tables at 4 bits; small
lattice or learned codebooks at 2-3 bits) → with GPTQ-style error compensation, using a Hessian weighted by how much the
final output cares about each token (GuidedQuant), optionally with an output-side Hessian (YAQA-1) and a cheap
coordinate-descent polish (Flip-Refinement). **Stage B (piecemeal QAD):** distil each expert separately toward the
BF16 expert, on recorded inputs, against drift (quantized inputs → BF16 targets), with a loss weighted by the
block-output Fisher matrix F, then a short whole-block pass. Router frozen. All statistics come from **one streamed
BF16 backward pass**.

## 2. Glossary (terms used throughout)

| Term | Meaning |
|---|---|
| **bpw** | bits per weight, counting codes + scales + codebooks + any side data, divided by the number of weights in the quantized tensors. Comparisons are always at **matched bpw**. |
| **KL** | mean over eval positions of KL(p_BF16 ‖ p_quant) of the next-token distributions, full vocabulary. Lower is better. The primary metric. |
| **RTN** | round-to-nearest: quantize each weight / vector independently, no error compensation. |
| **GPTQ** | quantize a weight matrix column by column (input feature by feature) and push each column's rounding error onto not-yet-quantized columns via the inverse of the Hessian H = XᵀX of the layer inputs X; minimizes ‖XW − XŴ‖². |
| **BlockLDLQ** | GPTQ for vector codebooks (QuIP#): a group of d columns is quantized at once, error fed back block-wise via an LDL decomposition of H. |
| **Hadamard rotation** | multiply a weight's input dimension by a randomized Walsh-Hadamard matrix (random ±1 signs, then WHT). Spreads outliers, makes weights near-Gaussian. In a deployed model the rotation is folded into neighbouring weights (QuaRot, D-029); in this harness we emulate it exactly (§5.6). |
| **GuidedQuant (D-035)** | Hessian Xᵀ·diag(s)·X instead of XᵀX, where s_t = squared gradient of the end loss w.r.t. the layer's output at token t, averaged over output channels ("g = 1"). Tokens the final output is sensitive to count more. |
| **Real Fisher** | gradients computed from the log-probability of a token *sampled from the BF16 model's own output distribution* (not the true next token). Its expectation is the Hessian of the KL, our target metric. |
| **YAQA-1 (D-036)** | GuidedQuant's input-side Hessian H_I plus an output-side Hessian H_O = E[dyᵀdy · (x H₁ xᵀ)] from the same pass, used by YAQA's Kronecker rounder (LDLQ with feedback along outputs as well as inputs). |
| **F (D-037)** | per transformer block, the d × d matrix E[g gᵀ] of real-Fisher gradients g at the block output. Δyᵀ F Δy estimates how much an output error Δy costs in KL. Stage B's training loss. |
| **Router-weighted coverage (D-042)** | for rarely routed experts, also accumulate Hessian statistics from tokens where the expert scored high but was not selected, weighted by router probability. |
| **Flip-Refinement (D-042)** | after GPTQ, repeatedly move single codes to an adjacent grid value when the closed-form gain 2Δg − Δ²H_jj > 0 (g = H r, r = residual). |
| **Stage B / piecemeal QAD (D-024)** | per-expert (then per-block) training of the quantized weights' rounding and scales to reproduce BF16 outputs on recorded hidden states. |
| **Two streams** | hidden states of the same calibration text recorded through the BF16 model and through the partially quantized model; stage B trains quantized experts on the *quantized* stream to hit BF16 outputs from the *BF16* stream ("against drift"). |
| **Noise floor** | how much KL / ΔKL moves for reasons unrelated to the change being tested; claims are judged against it (§4). |

## 3. Machines, paths and ground rules

**VENE** (where everything here runs): i5-12400F (AVX2 + AVX-VNNI, no AVX-512), 128 GB RAM, RTX 3090 24 GB (with
"gpu-unlock": f16/bf16 tensor-core math with f32 accumulation at full rate, ~125 TFLOP/s), NVMe. SSH:
`vene@192.168.1.2`. **CHERRY** (this workstation): Ryzen 5 5500 (AVX2), 31 GB RAM, RX 6900 XT; only used for the CPU
/ Vulkan decode microbenchmarks (E1.6).

**Ground rules (owner's standing rules; violating them has cost real time before):**
- **The owner uses VENE as a desktop** while experiments run. Before loading the 72 GB model check free RAM
  (`free -g`); never push the box into swap. If another job is using the GPU, wait.
- **GPU work runs under the GPU lock:** `flock /mnt/barbara/bespoke/gpu.lock <command>`.
- **One engine process at a time** on VENE; check for the owner's own processes first; **never kill processes you
  did not start**. Never use `pgrep -f` / `pkill -f` with a pattern that also appears on your own command line (it
  matches your own shell). No `sudo`.
- Long runs go in the background with logs on disk (`nohup … > log 2>&1 &`), and are polled, not watched.
- **Git:** commit only your own files (`git add <paths>`, never `-A`; other agents' uncommitted edits exist, e.g. in
  `docs/WORKPLAN.md`). Commit messages end with the line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **The quant kit is a reusable tool, not one-off scripts** (owner's rule, R9): a documented package with a CLI, usable
  later for Flash Next and other models.

**Paths:**

| What | Where |
|---|---|
| Sage BF16 checkpoint | VENE `/mnt/barbara/bespoke/models/Sage-A1.5-bf16/` (HF `InternScience/Sage-A1.5`, downloaded 2026-11-20; 14 `model-000NN-of-00014.safetensors` shards + `model-mtp.safetensors`, `model.safetensors.index.json`, `config.json`, tokenizer files) |
| Quant kit code | repo `bespoke-infer/tools/quantkit/` (Python package + CLI `python -m quantkit …`; README lists modules and commands). Run on VENE from an rsync'd copy at `/mnt/chonker/bespoke-data/quant/kit/quantkit` (the IQ tables are read from `/mnt/chonker/bespoke-data/quant/sdk/weights/src/gguf_tables.rs`, a copy of the repo file) |
| Python environment | VENE `/mnt/barbara/bespoke/venv-quant` (Python 3.12, `--system-site-packages` for torch 2.12 + CUDA; transformers 5.23 with `qwen3_5_moe`, safetensors, datasets, accelerate). Always `export HF_HOME=/mnt/chonker/bespoke-data/hf-home` (keeps caches off the 105 GB root drive) and `pip install --no-cache-dir` |
| Datasets | VENE `/mnt/chonker/bespoke-data/datasets/` (~0.5 GB): WikiText-103 raw (test, validation, train shard 0), UltraChat-200k (test_sft, train_sft shard 0), Hermes function calling v1 (`func-calling.json`, `func-calling-singleturn.json`); code from VENE's cargo registry (`~/.cargo/registry/src`, 213 crates) and the Python 3.12 stdlib. Also on VENE, unused so far: `/mnt/chonker/projects/calibration_dataset/calibration_unified.jsonl` (pile-10k / code / GSM8K / tools / multilingual / UltraChat mix, ~1.5 M tokens) and `/mnt/chonker/bespoke-data/scratch/calib-v0.txt` (134 M chars, mostly the owner's xolotl code + Bespoke docs) |
| Eval / calibration token sets | `quant/sage/eval/eval-v1.npy` (64 × 2,048: 16 code, 16 prose, 16 chat, 16 tool) and `quant/sage/calib/calib-v1.npy` (2,048 × 2,048 ≈ 4.2 M tokens, 512 per class, rows ordered by class; the 0.25 M / 1 M sets are per-class prefixes), each with a `.json` manifest; disjoint by construction (other splits / files / crates) |
| BF16 reference cache | `quant/sage/ref/eval-v1.final_hidden.pt` (final normed hidden states, 0.5 GB) |
| Experiment data root | VENE `/mnt/chonker/bespoke-data/quant/sage/` (NVMe, ~730 GB free on 2026-11-20): `eval/`, `calib/`, `ref/`, `stats/`, `streams/`, `runs/<experiment-id>/`, `results/` |
| Existing reference builds of Sage | AWQ-INT4 g32 (HF `cyankiwi/Sage-A1.5-AWQ-INT4`, 28.4 GB; not downloaded — ask the owner first); EXL3 4.0 bpw on CHERRY `/mnt/off/30-work/2026-11_bespoke-data/models/Sage-A1.5-exl3-4.0bpw` (19 GB) |
| Existing prior work to read | `bespoke-infer/crates/quant/LOG.md` (L-001..L-003: Q4L / IQ4_NL-grid RTN, learned codebooks, and **GPTQ with pooled per-layer Hessians was worse than RTN** for experts until damped to 30 %); `bespoke-infer/crates/cpu/src/gguf.rs` (AVX2 GGUF expert kernels incl. IQ formats); `docs/quant-study/01`-`09` |

## 4. Measurement methodology (applies to every experiment)

**4.1 Eval metric.** KL(p_BF16 ‖ p_quant) averaged over all positions of the eval set (§5.3), full vocabulary, computed
exactly (reference logits are recomputed from stored final hidden states, §5.3). Also report top-1 agreement (fraction
of positions where argmax matches) and KL per text class (code / prose / chat / tool).

**4.2 Deciding "better".** Compare two configurations **on the same eval positions** (paired). Compute per-sequence
ΔKL and a 95 % confidence interval by bootstrap over sequences (≥ 1,000 resamples). A change is a **gain** only if
(a) the CI excludes 0 and (b) the relative improvement is ≥ 3 % of the baseline KL (the practical threshold; the owner
may change it). "Within noise" means either fails. Report: baseline KL, candidate KL, ΔKL, CI, relative change.

**4.3 Matched bytes.** Every comparison of formats or methods is at equal bpw (±0.02). Count everything: codes,
scales, zero points, codebooks (amortized over the tensors that share them), side matrices. Report bpw with every KL.

**4.4 What is quantized.** Unless an experiment says otherwise: **only the routed experts** (gate_proj, up_proj,
down_proj of all 256 experts in all 40 layers; ≈ 32.2 B of ≈ 35 B parameters) are quantized. Kept in BF16: attention
and Gated DeltaNet projections, shared experts, the router (`mlp.gate`), `shared_expert_gate`, norms, embeddings,
`lm_head`. The vision tower (`model.visual.*`) and the MTP layer (`mtp.*`) are not used. E10 decides what happens to
the non-expert tensors.

**4.5 Bit-width anchors.** Expert budgets of ~2.06, ~2.5, ~3.06 and ~4.25-4.5 bpw. 3 bpw is the main frontier.

**4.6 Determinism.** Fixed seeds for Hadamard signs, sampling (real Fisher), data order. Record seeds, git commit,
and the exact CLI in each run's `runs/<id>/run.json`.

**4.7 Timing and extrapolation to Flash Next.** Every timed step (statistics pass, rounding, stage B) records
wall time, GPU busy time, peak VRAM, peak RAM and disk written, **per component**. Each component is then scaled to
Flash Next by its own factor, because the two models differ in different ways:

| Component | Scales with | Factor Flash Next / Sage |
|---|---|---|
| Forward / backward compute per token | active parameters (≈6B vs ≈3B) | ≈ 2× |
| Expert Hessian accumulation per token | (experts per token) × (expert input dim)² = 11 × 2560² vs 9 × 2048² | ≈ 1.9× |
| Weight streaming from disk per pass | BF16 checkpoint size (≈336 GB vs ≈72 GB) | ≈ 4.7× |
| Rounding (GPTQ etc.) | expert parameters × input dim (≈121 B × 2560 vs ≈32 B × 2048) | ≈ 4.7× |
| Tokens needed for equal per-expert coverage | 1 / (fraction of tokens each expert sees): 10/512 vs 8/256 | ≈ 1.6× more tokens |
| Stage B training | expert parameters × tokens per expert | ≈ 4.7× (× coverage factor if tokens scale) |

So "timed and extrapolated to Flash Next" means: measure each component on Sage, multiply each by its factor, sum,
and compare against R8 (≤ ~6 GPU-hours total). Validate the factors once when Flash Next work starts.

## 5. Phase E0 — infrastructure

### E0.1 Environment and kit skeleton — DONE 2026-11-20
- **Purpose:** a place for all code, installable and versioned.
- **Procedure:** create `bespoke-infer/tools/quantkit/` with `__init__.py`, `__main__.py` (argparse CLI with
  sub-commands added as they are built), `README.md` (what each command does, inputs / outputs). Create the venv on
  VENE: `python3 -m venv --system-site-packages /mnt/barbara/bespoke/venv-quant` (reuses system torch), then
  `pip install transformers safetensors numpy` (a transformers version that has `Qwen3_5Moe` — check
  `transformers.models` for `qwen3_5_moe`; if absent, install from source or implement the layer, see E0.2).
  The kit's code lives in the repo; on VENE run it from the canonical checkout or an rsync'd copy.
- **Done when:** `python -m quantkit --help` runs on VENE in the venv.
- **Cost:** < 1 hour.

### E0.2 Layer-streamed forward harness (the core tool) — DONE 2026-11-20 (see §13)
- **Purpose:** run the model one decoder layer at a time over many tokens, with any expert weight replaceable by a
  fake-quantized copy, recording whatever we need. Everything else builds on it.
- **Sage architecture** (from `config.json`, `model_type: qwen3_5_moe_text`, class
  `Qwen3_5MoeForConditionalGeneration`): 40 layers, `layer_types` = 3 × `linear_attention` (Gated DeltaNet) then 1 ×
  `full_attention`, repeated (layers 3, 7, …, 39 are full attention). hidden 2,048; full attention: 16 query heads, 2
  KV heads, head_dim 256, `attn_output_gate: true`, q/k RMSNorm, partial RoPE (`partial_rotary_factor 0.25`); Gated
  DeltaNet (`linear_attn.*`: in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, conv1d kernel 4, A_log, dt_bias, norm,
  out_proj; 16 key heads × 128, 32 value heads × 128); MoE: router `mlp.gate` (256 experts, top-8), experts
  `mlp.experts.{e}.{gate,up,down}_proj` (2048→512, 2048→512, 512→2048, SiLU-gated), shared expert
  `mlp.shared_expert.*` (FFN 512) with a sigmoid `mlp.shared_expert_gate`; RMSNorm eps 1e-6; vocab 248,320; untied
  `lm_head`. Tensor names are prefixed `model.language_model.`.
- **Recommended implementation:** reuse the HF `transformers` modeling code for one decoder layer (instantiate the
  layer class from the config, load only that layer's tensors from the safetensors shards via
  `model.safetensors.index.json`, move it to the GPU), so the math is the reference math. Replace the MoE block's
  forward with our own grouped implementation (gather each expert's routed tokens, run the expert, scatter-add with
  gate weights) so we can (a) swap expert weights, (b) record per-expert inputs, routing and outputs. Gated DeltaNet
  in HF may need the `flash-linear-attention` kernels for speed; its pure-torch fallback is acceptable for
  2,048-token sequences — measure.
- **Data flow:** hidden states for all sequences of a run live in pinned host RAM or NVMe (`[n_seq, seq_len, 2048]`
  bf16; 131k tokens = 0.5 GB). For each layer: load weights → for each batch of sequences: run layer on GPU → write
  outputs back. Then the final norm + `lm_head` (on GPU, 1 GB bf16) for logits / hidden states.
- **Fake-quant hook:** a function `quantize(tensor_name, W) -> W_hat` chosen by the run config; applied when a layer's
  expert weights are loaded. Hadamard emulation is part of it (§5.6).
- **Validation (acceptance test):** on 4 sequences × 2,048 tokens, compare the harness's BF16 logits with the full HF
  model's logits (load the full model with `device_map="auto"` offloading to CPU — slow but fine for 4 sequences):
  mean KL < 1e-5 and top-1 agreement > 99.9 %. If HF's full model can't be run, compare against layer-by-layer HF
  outputs instead. Record the result in §13.
- **Pitfalls:** RoPE positions must restart per sequence; Gated DeltaNet state is per sequence (don't leak state across
  batched sequences); bf16 vs fp32 accumulation differences — keep the reference path fixed and identical for all
  candidates; the expert order in the router output must match the checkpoint's expert indices.
- **Cost:** 1-2 days.

### E0.3 Eval set and cached reference — DONE 2026-11-20
- **Purpose:** a fixed held-out text set and a cheap, exact KL.
- **Content:** 64 sequences × 2,048 tokens (131k positions), 16 per class: **code** (source files, e.g. from a public
  permissively licensed code corpus and this repo's own Rust / Python — the owner's real workload is agentic coding),
  **prose** (e.g. WikiText-103 test articles), **chat** (multi-turn conversations rendered with Sage's chat template,
  e.g. from UltraChat), **tool calls** (function-calling transcripts rendered with the chat template's tool format,
  e.g. a public function-calling dataset). Candidate datasets must be checked for licence and size; ask the owner if a
  download exceeds a few GB. Store token ids in `eval/eval-v1.npy` with a manifest (source, class, offsets). **Never
  use eval text for calibration.**
- **Reference cache:** run the BF16 harness once; store the **final hidden state after the last norm** per position
  (`ref/final_hidden.bf16`, 131k × 2,048 × 2 B ≈ 0.5 GB). KL of a candidate = for each block of positions, reference
  logits = lm_head(h_ref), candidate logits from the candidate run, KL in fp32 over the full vocabulary. Exact, and
  needs only one quantized forward per candidate.
- **CLI:** `quantkit eval --config <run.json>` → `runs/<id>/kl.json` (overall, per class, per sequence, top-1).
- **Cost:** ~half a day + one BF16 pass.

### E0.4 Noise floor
- **Purpose:** know how much KL moves for no real reason.
- **Procedure:** (a) KL of BF16 vs BF16 with one harmless perturbation (e.g. the MoE computed in fp32 instead of bf16,
  or a different batch composition) — the numeric floor; (b) quantize experts with RTN 4.5-bit twice with two
  Hadamard sign seeds — the seed variance of a real quantized model; (c) bootstrap CI widths for a typical ΔKL.
- **Output:** a short table in §13; sets what "within noise" means for this eval set.
- **Cost:** 3-4 eval runs.

### E0.5 Calibration corpus — DONE 2026-11-20 (`calib-v1`)
- **Purpose:** text for statistics and stage B, same classes as the eval set, disjoint from it.
- **Content:** the same four classes, sizes **0.25 M, 1 M, 4 M tokens** (nested: the smaller sets are prefixes of the
  larger), 2,048-token sequences. `bespoke-infer/oracle-sets/sage-calib-prompts.json` holds routing-calibration prompts
  (not an eval set) — usable as seeds for self-generated text if a class is thin.
- **Cost:** hours.

### E0.6 Statistics pass (forward + streamed BF16 backward)
- **Purpose:** produce, in one pass over the calibration corpus, every statistic stage A and B need; and **time it**
  (§4.7).
- **Forward part** (layer-streamed, BF16): per layer, per expert: H₁ = XᵀX of the expert's routed inputs (gate and up
  share it: 2,048²), H₁ of the down_proj inputs (512²), token counts; router logits (for router-weighted coverage:
  also accumulate, for each expert, XᵀX of tokens where the expert ranked 9-16 weighted by its router probability);
  store the residual stream at every layer boundary (for the backward), fp16/bf16, on NVMe.
- **Backward part:** at the top, for every position sample a token t ~ p_BF16 (seeded) and use loss −log p(t)
  (real Fisher). Then go layer by layer from the last to the first: load the layer, recompute its forward from the
  stored input with autograd, backpropagate the incoming gradient, and with hooks record, per token:
  s_t = mean over output channels of (∂L/∂y_t)² for each expert linear's output (GuidedQuant g = 1), clipped later at the
  99th percentile; ∂L/∂(block output) for F = Σ g gᵀ (2,048², one per layer); and for YAQA-1, H_O = Σ (dyᵀdy)·(x H₁ xᵀ)
  per expert linear (512² for gate/up outputs, 2,048² for down).
- **Accumulated outputs per layer** (fp32, symmetric — store the lower triangle): per expert: plain H₁ (gate/up),
  H₁ (down), GuidedQuant H for gate, up and down separately (each linear has its own s), H_O for each linear; per layer:
  F. Rough size: ~9 MB × 256 experts × 40 layers ≈ 100-200 GB → `stats/` on NVMe.
- **Validation:** gradient check on one layer (autograd vs finite differences on a few tokens); H symmetric PSD;
  s_t distribution plotted (expect heavy tails — that's why the clip exists).
- **Measure:** wall / GPU time and disk per component, at 0.25 M and 1 M tokens; extrapolate (§4.7).
- **Cost:** 2-3 days to build; run time is a measurement (guess: 0.5-2 h at 1 M tokens).
- **Pitfalls:** never keep all layers' activations on the GPU; recompute per layer. Real Fisher needs the BF16
  model's own distribution — sample from the reference logits, not the dataset's next token. Experts with zero routed
  tokens produce zero Hessians: handle (coverage / damping).

### E0.7 Format library (encoders + exact decoders) — PARTLY DONE 2026-11-20 (scalar tables, IQ2_S / IQ3_XXS / IQ3_S fake-quant; learned / additive codebooks, packing and Rust round-trip still to do)
- **Purpose:** every candidate grid as a quantize / dequantize pair with exact bpw, matching what the engines will
  decode.
- **Formats:**
  - `int4-g32`: linear 4-bit, blocks of 32 along the input dim, fp16 scale (+ fp16 min if asymmetric) → 4.5 / 5.0 bpw;
    `int4-sb256`: 256-superblocks with 6-bit sub-scales → ~4.25 bpw.
  - `nl4-g32` (IQ4_NL-like): the 16-entry non-uniform table (llama.cpp `kvalues_iq4nl`: −127 −104 −83 −65 −49 −35
    −22 −10 1 13 25 38 53 69 89 113) × block scale, blocks of 32 → 4.5 bpw; `nl4-sb256` (IQ4_XS-like) → 4.25 bpw.
  - `int3-g32` linear 3-bit → 3.5 bpw; `nl3-g32` 8-entry Lloyd-Max table → 3.5 bpw.
  - `iq3xxs` (lattice, 3.0625 bpw) and `iq3s` (3.4375 bpw), `iq2xxs` (E8-based, 2.0625 bpw) — **bit-exact** with the
    GGUF definitions our engines already decode (`bespoke-infer/crates/cpu/src/gguf.rs`,
    `bespoke-infer/cores/vene-flashnext-cuda/engine/kernels/gguf.cu`; grids from ggml, MIT-licensed).
  - `lcb-d4k256` learned per-block codebooks (D-023): 256 entries × 4 dims, fp16, one codebook per block of N weights
    (N swept: 16k / 64k), 8-bit index per 4 weights + scale → ~2.0-2.3 bpw; `acb-2x8` additive (D-031): two 256 × 8
    codebooks, index pair per 8 weights → ~2.0-2.2 bpw.
- **Validation:** encode → pack → unpack → decode round trip equals the fake-quant output exactly; packed size equals
  the bpw accounting; the GGUF-compatible formats decode identically in the Rust decoder.
- **Cost:** 1-2 days.

## 6. Phase E1 — grid and rotation (RTN first; cheapest falsifiers)

All E1 runs quantize only the routed experts (§4.4), RTN unless stated. Each "run" is one eval (§5.3).

### E1.1 Hadamard rotation on / off (tests D-006 / D-029)
- **Claim:** rotating each expert's input dimension with a randomized Hadamard (one sign vector per layer shared by
  all experts' gate/up inputs, another for all down inputs) lowers KL clearly at 2-4 bpw, for RTN and later GPTQ.
- **Setup:** formats `nl4-g32` (4.5), `iq3xxs` (3.06), `iq2xxs` (2.06); rotation off / on. Emulation in the harness:
  for a weight W (out × in) and rotation R (in × in, orthogonal), quantize W' = W Rᵀ, dequantize to Ŵ', use
  Ŵ = Ŵ' R — mathematically identical to rotating activations at run time.
- **Measure:** KL per configuration; also plain weight error and H-weighted error per tensor (cheap proxies — record
  whether they rank configurations like KL does; if yes, later screening can use them).
- **Keep / kill:** keep D-029 if the gain holds at 3 bpw (and again after GPTQ in E2.1). Kill if within noise at
  3 bpw with GPTQ.
- **Cost:** 6 eval runs.
- **Pitfalls:** the lattice grids were designed for un-rotated, sign-symmetric data; check the codebook usage
  histogram after rotation.

### E1.2 4-bit class: non-uniform table vs linear (tests QUANT-DESIGN §4.1)
- **Claim:** `nl4` beats `int4` at equal bytes (4.5 and 4.25 bpw), with and without rotation.
- **Prior evidence:** crate LOG L-001 (Flash Next experts, plain weight error): IQ4_NL-grid Q4L beat EXL3 3.5-bit;
  learned per-matrix codebooks a further −7 %.
- **Keep / kill:** keep nl4 if better or equal (same decode cost). If int4 wins after rotation, use int4.
- **Cost:** 4 runs.

### E1.3 2-3-bit class: lattice vs scalar
- **Claim:** at ~3.06-3.5 bpw, `iq3xxs` / `iq3s` beat `int3` / `nl3` at equal bytes.
- **Keep / kill:** kill the lattice if scalar is within noise at matched bytes (scalar is simpler to decode).
- **Cost:** 4 runs.

### E1.4 Learned and additive codebooks (tests D-023, D-031)
- **Claim:** per-block learned d4/K256 codebooks (fitted by Hessian-weighted k-means; LNQ-style alternating closed-form
  codebook update + coordinate descent on assignments, D-035) beat the fixed lattice at equal bytes **including the
  codebook overhead**; additive 2 × 8 beats a single d4/K256 at equal bits.
- **Depends on:** E0.6 (Hessians) for the weighting; can start with diagonal weighting from H₁.
- **Keep / kill:** kill if the gain is smaller than what the codebook bytes would buy as extra bits of the fixed grid
  (compare against `iq3xxs` at the same total bpw), or if fitting time extrapolates beyond R8.
- **Cost:** 6 runs + fitting time (measure).

### E1.5 Scale layout and block size
- **Question:** blocks of 32 with fp16 scales vs 256-superblocks with low-bit sub-scales, at fixed total bpw.
- **Output:** the KL-vs-bpw curve for both; pick the better (no kill).
- **Cost:** 4 runs.

### E1.6 Decode-cost gate (tests R2 / R3) — runs in parallel with E1.1-E1.5
- **Claim:** each surviving grid decodes within budget: **CPU ≤ 50 µs per expert** (R3; one gate+up+down expert GEMV
  for one token, AVX2, measured on VENE's i5-12400F and CHERRY's Ryzen 5 5500, single thread and 6 threads), **GPU ≥
  85 % of memory bandwidth** for the expert GEMV (R2; CUDA on the 3090, Vulkan on the RX 6900 XT).
- **Procedure:** extend `bespoke-infer/crates/cpu` (`cpu_gguf_bench`) with each format's AVX2 kernel; for GPU,
  microkernels in each engine's kernel style. Sage expert shapes (2048 × 512 ×3) and Flash Next shapes (2560 × 640 ×3).
- **Keep / kill:** a grid that fails its decode budget is dropped regardless of KL.
- **Cost:** 1-2 days.

## 7. Phase E2 — stage A calibration

Depends on E0.6 (statistics) for everything except E2.1's plain-GPTQ arm.

### E2.1 GPTQ / BlockLDLQ vs RTN (tests D-005)
- **Claim:** error-compensated rounding beats RTN on our grids, most at ≤ 3 bpw.
- **Setup:** per-expert Hessians (not pooled — crate LOG L-003 found pooled per-layer Hessians made GPTQ *worse* than
  RTN for experts until damped to 30 %); damping 1 % of mean diagonal plus a sweep {1, 10, 30} %; column block 128;
  act-order off; BlockLDLQ for vector grids (groups of 4 / 8 columns). Rotation per E1.1's winner.
- **Keep / kill:** kill (fall back to RTN + good scales) if within noise at 3 bpw.
- **Cost:** 4-6 runs + rounding time (measure, §4.7).

### E2.2 GuidedQuant Hessian (tests D-035)
- **Claim:** Xᵀ diag(s) X beats XᵀX. Sub-claims: real Fisher ≥ empirical Fisher (true next token); 99th-percentile
  clipping of s_t helps or is neutral.
- **Keep / kill:** kill if no gain at 2-3 bpw.
- **Cost:** 6 runs (statistics reused; the empirical-Fisher variant needs a second backward pass).

### E2.3 YAQA-1 (tests D-036)
- **Claim:** adding the output-side Hessian H_O and YAQA's Kronecker rounder (LDLQ plus feedback along output
  channels; reference implementation: `github.com/Cornell-RelaxML/yaqa-quantization`, Apache-2.0 — read, then port)
  beats GuidedQuant at equal bpw.
- **Keep / kill:** kill if no gain, or if the rounder costs ≫ 2× LDLQ.
- **Cost:** 3 runs + rounder build (1-2 days).

### E2.4 Flip-Refinement polish (tests D-042)
- **Claim:** after GPTQ / YAQA-1, coordinate descent (per output row: best single move to an adjacent grid value by gain
  2Δg − Δ²H_jj; update g; repeat up to K = 128-512 times; for codebook grids "adjacent" = the 4-8 nearest other
  codewords) lowers KL. Reference: MACaQ (arXiv 2611.10649, Algorithm 1; code `github.com/huawei-csl/MACaQ`).
- **Keep / kill:** kill if within noise.
- **Cost:** 2 runs.

### E2.5 Norm-preserving / least-squares block scales (tests D-019)
- **Claim:** choosing each block's scale after quantization so the block keeps its norm (or the least-squares best
  scale), inside the GPTQ loop, helps. Provenance: arXiv 2603.11021 §3.3.
- **Cost:** 2 runs.

### E2.6 Rare-expert coverage (tests D-042 / R7)
- **Claim:** router-weighted coverage gives the rarest experts better Hessians than damping or layer pooling.
- **Procedure:** rank experts by routed-token count; for the rarest decile, compare held-out output error (on calib
  tokens not used for statistics) and overall KL across: own H only (damped), pooled-blend, router-weighted coverage.
- **Cost:** 2-3 runs.

### E2.7 Sensitive input channels (tests D-021)
- **Claim:** keeping ~1 % of input channels (score H_jj · ‖W[:, j]‖²) in a side matrix (fp16 / int8) helps **after**
  Hadamard by more than the side matrix's bytes would buy as extra bits.
- **Cost:** 3 runs.

### E2.8 Calibration size
- **Question:** KL vs calibration tokens (0.25 / 1 / 4 M) with the best stage-A method — where is the knee? Sets the
  token budget for Flash Next (× the coverage factor of §4.7).
- **Cost:** 3 runs + statistics passes.

## 8. Phase E3 — stage B (piecemeal QAD)

The highest expected gain and the largest cost unknown. **E3.1 decides whether the rest is worth doing.**

### E3.1 One-layer feasibility (tests D-024)
- **Procedure:**
  1. Pick a middle layer (e.g. 20) and a late layer (e.g. 36).
  2. Record two streams of MoE inputs (the `post_attention_layernorm` output) for the 1 M-token calibration set: the
     BF16 model's, and the model with layers < L quantized by the best stage A (E2). ~4 KB per token per stream →
     ~4 GB per stream per layer.
  3. Route both streams with the layer's (frozen) router: for each expert, its tokens and gate weights in the
     quantized stream (what deployment will see).
  4. For each expert e: inputs X_q (quantized stream, its routed tokens), targets y = BF16 expert output on the BF16
     stream for the same tokens. Initialize the quantized expert from stage A. Train rounding + block scales (rounder
     per E3.4; start with STE on latent weights) with loss g_e² · Δyᵀ F Δy (Δy = expert output − target; F = the
     layer's block Fisher from E0.6), Adam, lr ~1e-5 relative to weight scale (tune), batch ~4,096 tokens, 10 % held-out
     tokens for early stopping, a weight-fidelity term ‖Ŵ − W‖² with weight rising as the expert's token count falls.
  5. Block pass: run the whole layer (attention / GDN + router + all experts + shared expert) on the quantized stream
     and train all experts jointly against the BF16 block output with Δyᵀ F Δy, briefly.
- **Measure:** wall time, peak VRAM / RAM, per-expert held-out output error before / after, block-output error before
  / after, and KL with only this layer swapped to its stage-B version (others at stage A).
- **Keep / kill:** continue stage B only if (a) the layer's KL contribution drops clearly, and (b) the extrapolated
  Flash Next cost (§4.7) fits R8 together with stage A. If (a) holds but not (b), report to the owner with the
  numbers (cheaper rounder, fewer tokens, or hot experts only are the levers).
- **Cost:** 1-2 days to build, hours to run.

### E3.2 Drift-aware vs symmetric target (D-024)
- **Claim:** quantized-stream inputs → BF16-stream targets beats BF16 inputs → BF16 targets.
- **Cost:** 2 runs on a few layers.

### E3.3 Loss: F-weighted vs alternatives (D-037)
- **Claim:** g_e² Δyᵀ F Δy beats plain MSE and the GuidedQuant per-token-weighted MSE; variant s_t · F.
- **Keep / kill:** kill F (use the cheaper loss) if within noise.
- **Cost:** 3-4 runs.

### E3.4 Rounder (D-028, D-033)
- **Candidates:** straight-through estimator on latent weights (TVQ style); AdaRound (per-weight up/down variable,
  rectified sigmoid, annealed regularizer); softened quantization (CAT-Q: smooth staircase whose sharpness is annealed
  to hard rounding, hard for the last ~20 %); VQRound (AdaRound's rounding matrix as a 4,096 × 8 shared codebook,
  ~0.1 % of the parameters; arXiv 2602.02151). For codebook grids, AdaRound / VQRound need an adaptation (soft choice
  among the nearest few codewords) — STE and softened quantization apply directly.
- **Measure:** KL, memory, time per layer. **Pick** the cheapest within noise of the best.
- **Cost:** 4 runs.

### E3.5 Over-fitting guards
- Inspect per-expert held-out curves; the rarest experts must not get worse on held-out tokens. Tune the
  weight-fidelity term and early stopping.

### E3.6 Block pass on / off
- **Claim:** the block pass adds over per-expert training. Kill if within noise. 2 runs.

### E3.7 Router drift (D-026)
- **Measure:** per layer, top-8 overlap of routing on the BF16 vs the quantized stream, before and after stage B.
  If agreement drops sharply in late layers *and* KL tracks it, report — a constrained router re-fit (distillation only,
  penalty for straying from BF16 routing) would be reopened. Measurement only.

### E3.8 Gain vs bpw
- **Measure:** stage-B gain at ~2.5, ~3.06 and ~4.5 bpw; decides at which budgets stage B is worth its cost.

### E3.9 Norm-weight re-tuning (D-038, low priority)
- One run in the block pass, router shielded (fold γ/γ′ into the router). Close D-038 if within noise.

## 9. Phase E4 — allocation (bits per tensor / expert)

### E4.1 Predicted vs measured sensitivity
- **Claim:** Δᵀ F Δ (predicted KL cost of a tensor's quantization error, from E0.6) ranks tensors like measured
  per-tensor KL.
- **Procedure:** measure KL with only one tensor group quantized (e.g. all experts of one layer at 2.06 bpw) for ~10
  groups; rank-correlate with the prediction. If poor, the allocator needs direct measurements (expensive).
- **Cost:** ~10 runs.

### E4.2 Routing-frequency weighting (R7)
- **Claim:** giving hot experts more bits and cold experts fewer, at equal total bytes, beats uniform bits.
- **Cost:** 2 runs.

### E4.3 Allocator vs a UD-style baseline
- **Claim:** our allocator + format beats a "UD-style" allocation (Unsloth's dynamic recipe pattern: more bits for
  attention / early and late layers / down_proj) of the same format at equal bytes. Also compare with the AWQ-INT4
  (ask before downloading) and EXL3 4.0-bpw Sage builds at their own sizes.
- **Cost:** 3-5 runs.

## 10. Phase E5 — end to end, and the non-expert tensors

- **E5.0 Non-expert tensors:** quantize attention / GDN projections and shared experts with the best method at 4-8
  bpw; measure their KL cost and bytes; the allocator (E4) includes them from here on. Embeddings and `lm_head`: test
  8-bit and 6-bit only.
- **E5.1** Best pipeline at whole-model budgets matching (a) CHERRY (16 GB VRAM + RAM tiers) and (b) the existing
  builds' sizes: KL, top-1, and a short generation / tool-call sanity check (chat template, a few prompts from
  `oracle-sets/sage-calib-prompts.json`).
- **E5.2** Total wall time and GPU-hours on Sage per component; extrapolated Flash Next total vs R8 (§4.7). This is
  the go / no-go for running the pipeline on Flash Next.

## 11. Order and dependencies

1. E0.1 → E0.2 → E0.3 → E0.4; E0.5 and E0.7 in parallel.
2. E1.1, E1.2, E1.3 (RTN, no statistics needed); E1.6 decode microbenchmarks in parallel.
3. E0.6 statistics pass (timed) → E2.1 → E2.2 → E1.4, E1.5.
4. **E3.1 stage-B feasibility** as soon as E2.1 works on one layer.
5. Then by expected value: E2.3, E2.4, E2.6, E3.2-E3.4, E3.6, E3.8, E2.5, E2.7, E2.8, E3.5, E3.7, E4, E5, E3.9.

Milestones to report to the owner: (M1) harness validated + noise floor; (M2) grid / rotation verdicts + decode gate;
(M3) stage-A best method; (M4) stage-B feasibility verdict with the Flash Next extrapolation; (M5) end-to-end result.

## 12. Run record format

Each run directory `runs/<experiment-id>-<short-name>-<n>/` contains:
- `run.json`: git commit, CLI, config (formats per tensor, rotation seed, calibration set, method parameters), seeds,
  machine, start / end times, per-component timings, peak VRAM / RAM, bytes written;
- `kl.json`: overall / per-class / per-sequence KL, top-1, bpw (experts only and whole model);
- `notes.md`: anything surprising.

## 13. Results

**Paused 2026-11-20 (owner).** Batch scripts `quant/sage/runs/batch1.sh` (scalar formats ± Hadamard, seed variance) and
`batch2.sh` (IQ2_S / IQ3_XXS / IQ3_S ± Hadamard) were stopped; only `e1-nl4-g32` finished, and `e1-iq2s` was left to
complete on its own. To resume: remove finished formats from the scripts' `for f in …` lists and rerun them
(`nohup ./batchN.sh > batchN.log 2>&1 &`), then `python -m quantkit report "…/runs/e1-*" --baseline e1-nl4-g32`.

**E0.2 validation (2026-11-20).** Per layer (GDN layers 0 and 20, attention layer 3; 2 × 512 tokens): bit-identical
to HF's `Qwen3_5MoeDecoderLayer` once gate and up are one fused matmul as in HF. Full model (2 × 512 tokens): KL 0.0,
top-1 100 % vs HF's full model with `experts_implementation="eager"`; **with HF's default `grouped_mm` experts kernel,
KL 0.0066 / top-1 96.4 %** — a pure BF16 kernel difference, i.e. a numeric noise-floor data point (routing flips
amplify tiny differences). **Speed:** BF16 forward of eval-v1 (131k tokens) in 55 s (10 s weight loading from the page
cache, 40 s compute). Fake-quant cost per layer (all 256 experts stacked, on the GPU): scalar tables 2.6 s, IQ3_XXS
23 s, IQ2_S 36 s.

| Run | Experiment | Config | bpw | KL | ΔKL vs baseline (95 % CI) | Time | Note |
|---|---|---|---|---|---|---|---|
| e1-bf16 | E0.4 sanity | bf16 | 16 | 0.0 | — | 1 min | exact zero, as expected |
| e1-nl4-g32 | E1.2 baseline | NL4 table, g32, fp16 scales, RTN with scale search, no rotation | 4.5 | 0.01567 (top-1 0.962; code 0.0077, prose 0.0156, chat 0.0119, tool 0.0274) | — | ~3 min | first quantized point; routed experts only |
