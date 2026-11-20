# Bespoke

Bespoke is a **model-optimization factory** for local LLMs on small-to-medium consumer hardware. It is not one hyper-specific backend. It is the machinery that produces, verifies and re-produces machine+model-specific ones, plus a harness that tunes itself per model.

The target user is the author: a single person with three very different homelab machines (for example two RX 580s on `aux1`). There are no datacenter ambitions.

## Components

- `bespoke-infer/`: **Bespoke-Infer**, the inference backend. It specializes per (machine, model) and owns everything about tokens, kernels, KV cache, batching and decoding tricks.
- `bespoke-harness/`: **Bespoke-Harness**, the local-first agent harness. Its per-model tuning mode searches over prompts, tool presentation and sampling, scored by an eval suite. **Out of scope since 2026-11-16 (owner): don't work on it.**
- `docs/DESIGN.md`: the full design brief. **Read it before making architectural decisions.**

Each component has its own `CLAUDE.md` with component-specific rules.

**Current focus (owner, 2026-11-16):** the VENE engine only (`bespoke-infer/cores/vene-flashnext-cuda`, unsloth UD-IQ3_XXS GGUF): parity with Strata, then +10 % on decode, prefill and depth. Plan: `docs/WORKPLAN.md`; start with `docs/HANDOFF.md`. The cherry engine is built by a different agent.

## Ground rules (apply everywhere)

0. **Kernel work builds on itself.** Every kernel or GEMM attempt, on any core or platform, is recorded in `bespoke-infer/kernel-kb/` (schema in its README; owner 2026-11-20). Read the index, the platform's hardware facts and the dead ends before writing a kernel.

1. **Pin everything.** A deployment is a sealed *bundle*: machine + model + backend build + kernel params + harness config. Nothing changes inside a bundle except through a deliberate regeneration.
2. **Regenerate, don't maintain.** Specialized code and configs are produced by a loop (agent and/or autotuner) against an oracle. When something must change, re-run the loop. Don't hand-edit specialized output.
3. **The oracle is the product.** No optimization, kernel or harness config lands without passing the relevant eval: correctness first, then speed or task score.
4. **Every optimization is a toggle in the ledger** with measured effects on speed, memory and quality. If a trick stops paying for itself, delete it.
5. **Respect the boundary.** Decoding tricks, caching, KV management, chat templates and tool-call parsing are backend concerns: the backend exposes an OpenAI-compatible chat completions API, like llama.cpp's server. What goes into the messages (prompts, which tools, descriptions, few-shot) is a harness concern. The harness talks to the backend only through the defined API.
6. **Scope down aggressively.** Single user, modest concurrency (subagents, tuning runs), consumer GPUs. Do not add datacenter features.
