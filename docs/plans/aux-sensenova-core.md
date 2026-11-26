# Plan: `aux-sensenova-vulkan` — SenseNova-Loop-9B v3 on one RX 580 (AUX1)

Owner decisions (2026-11-25): AUX1 = 2× RX 580 gfx803 (GCN); model fits on **one** card, token embeddings in host RAM.
Model: `drofn/SenseNova-Loop-9B-8GB-v3-GGUF`, file `SenseNova-Loop-9B-8GB-v3.gguf` (not HQ). Replaces `aux-inkling2` on AUX1
(inkling files and unit kept, only stopped/disabled). Target v1: **1 slot, 64k context, q8_0 KV**, text only.
Gates: KL vs reference; decode ≥ 85 % of measured memory-bandwidth roofline, prefill ≥ 85 % of measured compute roofline (both before MTP).
Code: worktree `~/Projects/Bespoke-sensenova`, branch `aux/sensenova` off `inkling/aux` @ `b4e6a94` (has aux-inkling2 + gfx803 KB; main lacks them), core at `bespoke-infer/cores/aux-sensenova-vulkan`.
Reference: fork `mission-deny-the-mission/llama.cpp-sensenova-loop` @ `cd78d55` on the same v3 file (unless published logits exist).
Read-only references: `cores/aux-inkling2-vulkan` (gfx803 kernels, dq.glsl, mmv*, tuning, oracle tools, deploy), cherry-inkling2 source
in `~/Projects/Bespoke-inkling` (never edit), `sdk/vk` (gdn_step, conv_step, gdn_gates, rope, attn), `sdk/weights` (GGUF + CPU dequant incl. IQ4_XS), `sdk/serve` (Qwen dialect), `kernel-kb/` (gfx803 facts + dead ends).

## How phases run
- One feature per phase. Each phase is split into **worker tasks** (W-n): one module or one tool each, own plan file, own self-check command. Worker never gets more than one W at a time.
- Claude writes the W plans, verifies each with one chained command, commits on `aux/sensenova` at the end of each phase, appends `engine/LOG.md`, reports to owner, then continues.
- Builds happen on CHERRY (toolchain) and the binary is scp'd to AUX1 (inkling's `deploy/install.sh` pattern); all GPU runs on AUX1 card A (`06:00.0`, PCIe3 x16).
- Every kernel attempt gets a `kernel-kb/records/` entry (repo rule 0).

## VRAM budget (card A, 8 GiB, keep 512 MiB safety per kb `memory-hazards.md`)
| item | size |
|---|---|
| weights on GPU (file 6.19 GB − token_embd 1.08 GB) | ~5.11 GB (less if the file stores looped layers twice and we load once — P0 finds out) |
| KV q8_0, 14 full-attn executions × 4 kv heads × 256 × (K+V), 64k tokens | ~2.0 GB |
| GDN recurrent state f32 (42 linear executions × 32 heads × 128²) + conv state | ~0.09 GB |
| scratch / activations / logits | remainder, ~0.2–0.4 GB |
**This is tight.** If it doesn't fit, P3 reports the exact numbers and the owner picks: smaller prefill chunk, KV 56k, or k6v6.

---

## P0 — Worktree, model file and tensor inventory
**Feature:** a pinned model file on AUX1 + CHERRY and a written inventory of every tensor.
- W0.1: create worktree + branch; empty core crate (`Cargo.toml`, `src/main.rs` with `inventory` subcommand) wired into the workspace; SPEC.md/LOG.md from `docs/templates/`.
- W0.2: download v3 GGUF (+ sha256) to CHERRY `/mnt/off/bespoke/models/sensenova/` and AUX1 `~/sensenova/models/`.
- W0.3: `inventory` = `sdk/weights` GGUF dump → `engine/tensors.md`: name, shape, quant type, bytes, per-block grouping; answers: are looped layers stored once or twice? total GPU bytes; all quant types present.
**Gate:** sha256 matches HF on both machines; inventory sums to file size; list of quant types (expected Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, F32).

## P1 — Reference oracle
**Feature:** fixed prompt set + reference logits + per-layer hidden-state dumps for one prompt.
No published logits exist for the v3 file (research 2026-11-25: drofn's `.kld` bases were never uploaded; AtomicChat ships only a manifest), so we generate our own.
The fork has Vulkan kernels for all its custom ops (mHC route/merge, gated DeltaNet, ssm conv; F32 only) with CPU fallback for anything unsupported.
- W1.1: build the fork @ `cd78d55` with Vulkan + CPU backends (build on CHERRY, copy to AUX1). Smoke on AUX1 GPU: generates coherent text.
- W1.1b: trust check — logits of 2 short prompts from fork-Vulkan-on-AUX1 vs fork-CPU: KL < 1e-3, top-1 identical. If it fails, reference runs on AUX1's CPU instead.
  **Result 2026-11-25: FAIL as written (Vulkan vs CPU mean KL 0.0041, top-1 97.5 %, Vulkan deterministic). Owner decision: reference = fork Vulkan on card A.** ggml CPU quantizes activations to 8 bit for quantized matmuls, Vulkan keeps them in f32/f16 and scores lower PPL (5.395 vs 5.439); our core computes like Vulkan. 0.004 is the noise floor between two valid implementations.
- W1.2: prompt set `engine/refs/prompts.json`: 16 tune + 16 held-out prompts (chat-templated; code / prose / multilingual / tool-call / long 8k), held-out from a different domain.
- W1.3: reference logits per prompt (all positions, f32) via a port of inkling's `tools/ref_logits.cpp` + `cmp_logits.py` (KL, top-1, NLL).
- W1.4: per-layer dump for 1 short prompt (post-block hidden states for all 56 executions + mHC streams) via `llama-eval-callback`-style hook → `refs/layers/`.
- W1.5: coherence check — fork on AUX1 generates real answers (greedy + default sampling, thinking on and off) for 8 prompts: a factual question, a reasoning/math problem, a short code task, a tool call with a given tool schema, a multilingual reply, a multi-turn follow-up, a summary of the 8k prompt, a refusal-free creative task. The worker **reads every answer** and writes `refs/coherence.md`: per answer the full text, a verdict (coherent / degraded / broken) and the reason, checking for repetition loops, wrong language, garbage tokens, broken `<think>` / `<tool_call>` markup, ignored instructions, wrong facts. Claude reads the verdicts and spot-reads at least 3 answers.
**Gate:** two reference runs bit-identical; `cmp_logits.py ref ref` = 0; all 8 coherence answers judged coherent (anything else stops P1 and goes to the owner — a bad reference poisons every later gate).
**Result 2026-11-25:** reference 26 coherent / 6 degraded / 0 broken (Polish non-words + language switch in all 4 Polish variants, 2 sampled creative oddities) — model/quant behaviour, owner accepted. **Later gates compare against the reference answers (`refs/coherence.md`): our core fails only on problems the reference doesn't show.**
**Reused later:** the same 8-prompt coherence check, with the same reading and judging, is added to the gates of P6, P7, P8, P9, P10 and P11 — run on our core, so a KL pass alone never counts as "works".

## P2 — Ceilings (roofline)
**Feature:** measured single-card ceilings and the per-token byte/FLOP budget for this model.
- W2.1: reuse inkling `mem-bw` + an FMA peak test on card A at deployment power cap → GB/s, GFLOP/s.
- W2.2: from the inventory: bytes read per decoded token (loop layers ×2) and FLOPs per prefill token → targets: decode ms/token at 85 %, prefill tok/s at 85 %. Write into SPEC.md.
**Gate:** numbers repeatable within 2 % across 3 runs.

## P3 — Weight loader + VRAM plan
**Feature:** all tensors resident in card A in their GGUF quant layout; embeddings in host RAM; KV and state pools allocated for 64k.
- W3.1: loader (mmap GGUF → upload, looped layers loaded once, aliased per execution), VRAM accounting printout.
- W3.2: allocate KV (q8_0, 64k, 14 executions) + GDN/conv state + scratch; fail loudly if over budget.
**Gate:** loads on AUX1, readback checksum of 10 random tensors matches file; free VRAM ≥ 512 MiB after all allocations.

## P4 — Mat-vec kernels for every quant type (incl. new IQ4_XS)
**Feature:** decode mat-vec for Q4_K, Q5_K, Q6_K, Q8_0 (ported from inkling `dq.glsl`/`mmv*`) and **IQ4_XS** (new, derived from IQ4_NL).
- W4.1: port existing four types + selftest G1 (GPU vs `sdk/weights` CPU dequant, every distinct tensor shape in the model).
- W4.2: IQ4_XS mat-vec + selftest; kernel-kb record.
**Gate:** G1 max-rel-err within tolerance for all types; per-kernel % of bandwidth logged (no tuning yet).

## P5 — Non-loop layers: GDN block, full-attention block, dense FFN
**Feature:** single-token decode of prelude layers 0-3 matching the reference dumps.
- W5.1: gated DeltaNet block (conv4, gates, delta step f32 state, ssm_norm, out) — adapt `sdk/vk` shaders to gfx803 (wave64, f32).
- W5.2: full-attention block (QK-norm, partial RoPE 0.25 with interleaved MRoPE sections, YaRN, output gate, q8_0 KV write/read).
- W5.3: dense FFN (SwiGLU) + RMSNorm + residual wiring; `layer-check` command comparing against `refs/layers/`.
**Gate:** layers 0-3 per-layer rel-err vs reference within tolerance for every position of the dump prompt.

## P6 — Loop + mHC → full forward
**Feature:** all 56 executions (prelude, 24 layers ×2 with own state/KV per visit, coda) with 2-stream mHC route/merge (Sinkhorn 20 iters, f32), head → logits.
- W6.1: mHC route/merge kernels + check vs reference stream dumps.
- W6.2: execution schedule + per-visit state/KV indexing; `forward` command dumping logits.
**Gate (correctness):** on the held-out set, mean KL ≤ 0.01 and top-1 agreement ≥ 97 % vs reference (token-by-token decode). **+ 8-prompt coherence check on our core, every answer read and judged coherent (W1.5).**

## P7 — Prefill path
**Feature:** batched prompt processing (quant GEMM, chunked GDN, chunked attention), same logits as decode path.
- W7.1: quant GEMM for all 5 types (port inkling `gemm2`), selftest.
- W7.2: chunked GDN + attention prefill; KL(prefill path, decode path) ≈ 0.
**Gate:** P6 KL gate still passes with prefill; 64k prompt runs without OOM. **+ 8-prompt coherence check on our core, every answer read and judged coherent (W1.5).**

## P8 — Serving + deployment (replaces inkling on AUX1)
**Feature:** OpenAI-compatible endpoint via bespoke-shell on AUX1 :8080.
- W8.1: hook the core up to `bespoke-shell` exactly the way every other bespoke core does — **no new serving code**. Copy the pattern of `cores/aux-inkling2-vulkan/src/serve.rs` + `main.rs serve` (core contract endpoint via `sdk/serve`, `/capabilities`, `/health`), the shell spawns the core per a `configs/shell-aux-sensenova.toml` modeled on `configs/shell-aux-inkling2.toml`. Chat template from the GGUF and the existing Qwen dialect in `sdk/serve` (`<think>`, XML tool calls). 1 slot, 64k. Any contract gap found is reported, not worked around.
- W8.2: bundle manifest + `deploy/install.sh` + `aux-sensenova.service`; stop/disable `aux-inkling2.service` (files kept, switch-back documented).
**Gate:** chat, streaming, reasoning split and a tool call work end-to-end from CHERRY to `192.168.1.4:8080`; 64k-token request succeeds; survives restart. **+ 8-prompt coherence check on our core, every answer read and judged coherent (W1.5).**

## P9 — Prefill to 85 % compute
**Feature:** prefill tok/s at the P2 target. GEMM tiling/tuning, chunk size, GDN chunk kernel.
**Gate:** ≥ 85 % of P2 prefill roofline on a 4k and 32k prompt; KL gate unchanged. **+ 8-prompt coherence check on our core, every answer read and judged coherent (W1.5).**

Goes before decode work: every depth test (16k/64k) starts with a long prefill, so a fast prefill makes all later testing cheaper.

## P10 — Decode to 85 % bandwidth
**Open item from P6 (W6.4, 2026-11-26):** one 1,474-dispatch command buffer per token intermittently wedged the compute ring past ~8.4k tokens with real state (never with random state, no page fault, no thermal cause). Provisional workaround: submit+wait at each of the 56 execution edges (−0.8 %). Root cause unknown. **Reopen when** doing command-buffer replay / submit reduction here: reproduce with the W6.4 `hang-probe` + real 12k `forward`, and find the cause before removing the edges.
**Feature:** decode ms/token at the P2 target. Iterative, one optimization per worker task, each a ledger toggle with KL re-check: per-tensor kernel tuning (inkling `tune.rs`), dispatch/barrier fusion (gfx803 ~13 µs/dispatch), fused GDN/norm kernels, command-buffer replay.
**Gate:** ≥ 85 % of P2 decode roofline at depth 0 and report at 16k/64k; KL gate unchanged. **+ 8-prompt coherence check on our core, every answer read and judged coherent (W1.5).**

## P11 — MTP drafting
**Feature:** speculative decoding with the built-in MTP head (`blk.56`, `eh_proj`), verify in batch.
**Gate:** greedy output identical to non-MTP; measured acceptance and net decode speedup; ledger toggle. **+ 8-prompt coherence check on our core, every answer read and judged coherent (W1.5).**

## Later (not planned in detail)
4 slots with shared paged KV pool · context beyond 64k (k6v6 / 4-bit KV) · second card use · vision (mmproj).

## Risks
- VRAM: 64k q8_0 + full weights on one 8 GB card leaves little scratch (see budget).
- Reference fork's Vulkan path is unvalidated on gfx803 (W1.1b catches it; CPU fallback on AUX1 is slow but fine for 32 prompts).
- gfx803: no fp16 packed math, wave64 only, 4 GiB max single allocation, runtime-indexed arrays spill to scratch (kb).
- GPU hang reboots AUX1 (~6 min); worker runs use timeouts and small repros first.
