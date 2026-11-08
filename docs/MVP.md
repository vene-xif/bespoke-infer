# Bespoke MVP: complete end-to-end serving

Owner's goal (2026-11-08): Bespoke serves the model **completely** as soon as possible, before the
quant/prefetch work (`docs/research/2026-11-08-plan-so-far.md`). This file pins MVP scope as it's
decided; update it as answers come in.

## Decided

- **Clients that must work**:
  - **Pi agent** is the baseline: everything Pi does must be supported.
  - Chat UIs.
  - Third-party coding agents speaking OpenAI chat completions with tools.
  - Not Anthropic-API-only clients.
- **A full web UI like Strata's is part of the MVP: reuse Strata's app** (owner's project at
  `/mnt/chonker/projects/strata/apps/host`), pointed at Bespoke and adapted where it's coupled to the
  Strata engine.
- **Concurrency**: one request at a time, others queue. Keep a cached prompt state per conversation
  so alternating sessions (e.g. subagents) don't re-prefill. Parallel decoding later.
- **Vision**: text only for the MVP (vision tower stays skipped).
- **Deployment**: started manually for now; service setup later.

## Already in the server (2026-11-08)

- `/v1/chat/completions` (streaming and not), `/v1/completions`, `/v1/models`.
- Jinja chat templates (minijinja, HF `apply_chat_template` semantics), `chat_template_kwargs`,
  `reasoning_effort: none`.
- `<think>` → `reasoning_content`; Qwen3-Coder XML tool calls → OpenAI `tool_calls` with
  schema-typed arguments (streaming and non-streaming).
- Sampler: temperature, top-k, top-p, min-p, presence/frequency penalties, `logit_bias`, seed,
  stop strings, `max_tokens` / `max_completion_tokens`; usage and llama.cpp-style `timings`.
- Single-snapshot prefix reuse at turn start; generation stops on client disconnect.
- Speculative decoding (MTP), exact for greedy and distribution-exact for sampling.

## Missing, needed for the MVP

1. **Constrained decoding**: `response_format` (`json_object`, `json_schema`), `tool_choice`
   (`auto`, `required`, named function, `none`), grammar-enforced tool-call arguments.
   Shape: CPU grammar automaton → token mask applied on GPU, overlapped; masks per draft row.
2. **Multi-conversation prompt cache** (per-conversation cached state; RAM/disk snapshots).
3. **Context overflow handling**: clean error (or a truncation policy).
4. Whatever Pi uses that we lack (to audit).
5. Strata-app compatibility (see audit notes below).

## Open questions

- Pi audit: exact request features (stream options, roles, tool formats, reasoning fields).
- Logprobs, `n > 1`, llama.cpp extras (`/tokenize`, `/props`, `/slots`, `/health`): needed by any
  of the target clients?

## Strata app: first look at what it expects from an engine (2026-11-08, partial)

- `/v1/chat/completions` with `stream_options: {include_usage: true}`, reading `timings`
  (`predicted_per_second`, `prompt_per_second`) and cached-token counts.
- `/v1/status`: how it recognises a Strata worker (vs a bare OpenAI listener).
- `/metrics` (Strata's own JSON, polled every 2 s; `?requests=all`): live prompt-read progress (the
  agent's stall watchdog uses it), per-request records, drafting/speed numbers for the Monitor.
- `/v1/messages` and `/v1/messages/count_tokens` (Anthropic protocol): used by the app's agent
  (context fitting) and its gateway. To check whether the app's agent talks Anthropic to the local
  engine directly or translates.
- `/props` (llama-server style) for vision detection; optional.
- Engine lifecycle (supervisor / native-control start and stop the Strata engine): needs a Bespoke
  adapter or manual mode.
- Full audit pending.
