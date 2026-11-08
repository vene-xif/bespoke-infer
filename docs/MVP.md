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
- **Strata app integration: full parity** (managed local engine: `/v1/status`, `/metrics`,
  start/stop adapter). Gap 10 is required.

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

## Audit findings (2026-11-08)

Sources: Pi (`badlogic/pi-mono`, packages `ai` and `coding-agent`) and Strata's app
(`/mnt/chonker/projects/strata/apps/host`). **Strata's agent ("Harness") is built on Pi's `pi-ai`**
and reaches the local engine with `api: openai-completions`, so Pi compatibility covers it.

How they call us:
- Pi, local llama-server compat: `stream: true`, `stream_options.include_usage`, `max_tokens`, no
  `store`, no developer role, no top-level `reasoning_effort`, `strict` omitted; thinking via
  `chat_template_kwargs.enable_thinking`. Generic OpenAI compat may send `developer` role,
  `max_completion_tokens`, `strict: true` tools, `tool_choice`.
- Strata's agent: `chat_template_kwargs: {enable_thinking, reasoning_effort}` with efforts
  `low | medium | high` (`max` → `high`). Our template only accepts `xhigh | medium | low`, so
  `high` currently raises a template exception.
- Strata chat: `temperature`, `top_p`, `top_k`, `repeat_penalty`, `seed: -1`, `stream_options`;
  reads `usage.prompt_tokens_details.cached_tokens`, `timings.predicted_per_second`,
  `timings.prompt_per_second` (optionally `timings.hit_rate`, `timings.pcie_share`).
- Long prefills: Pi drops SSE comments (Strata raised its idle timeout to 60 min); keep-alive
  comments are fine.
- Pi detects context overflow by error text, e.g. "Input length (N) exceeds model's maximum
  context length (M)."
- Pi's codemode `models.classify()` on local models uses llama.cpp's native API: `/tokenize`,
  `/apply-template`, `/completion` with `n_predict: 1` and `n_probs`. Pi's optional `/llama`
  extension uses llama-server router endpoints (`/models`, `/props`, load/unload).
- Strata app, managed local engine: `/v1/status` (identifies a Strata worker), `/metrics`
  (prompt-read progress for the stall watchdog, per-request records, speed and drafting numbers),
  engine start/stop. As a plain OpenAI "connection" it needs only `/v1/models` and chat
  completions. `/v1/messages/count_tokens` is optional (null result → nothing blocked).

## Missing, needed for the MVP (gap list)

Must have:
1. **Constrained decoding**: `tool_choice` (`auto`, `none`, `required`, named function), strict
   JSON-schema tool arguments, `response_format` (`json_object`, `json_schema`). Shape: CPU grammar
   automaton → token mask applied on GPU, masks per draft row.
2. **Thinking controls**: map top-level `reasoning_effort` and `chat_template_kwargs` efforts
   (`none/off/minimal` → thinking off; `low`; `medium`; `high/max/xhigh` → `xhigh`) onto the
   template, so no client value raises.
3. **Roles and content**: `developer` → `system`; image/video content parts → clean 400 ("text
   only") instead of rendering vision tokens.
4. **Context overflow**: 400 with OpenAI-style text ("Input length (N) exceeds model's maximum
   context length (M).") before any work; clamp `max_tokens` to the remaining context.
5. **Usage**: `usage.prompt_tokens_details.cached_tokens` (the reused prefix).
6. **Sampler**: `repeat_penalty` (llama.cpp semantics); `seed: -1` = random.
7. **Multi-conversation prompt cache**: several cached prompt states (RAM, spill to disk), picked
   by longest prefix match, so alternating sessions and subagents don't re-prefill.
8. `/v1/models` entries carry the context length (`meta.n_ctx`, `context_length`); `/health`.

Pi extras ("everything Pi does"):
9. llama.cpp native endpoints for Pi's classifier: `/tokenize`, `/detokenize`, `/apply-template`,
   `/completion` (`n_predict`, `n_probs` pre-sampling top logprobs); `/props` (`chat_template`,
   `n_ctx`).

Strata app (owner chose full parity):
10. Managed-engine mode: `/v1/status` and `/metrics` in Strata's shapes (live prompt progress,
    request records, speed/drafting), plus a start/stop adapter. Not needed if Bespoke is added to
    the app as an OpenAI connection.

Not needed: Anthropic `/v1/messages` (nobody on the list requires it), `n > 1`, vision.

## Open questions

- None right now. Work order: `docs/WORKPLAN.md` Phase 1.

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

## Client compatibility (WORKPLAN 1.6, 2026-11-08)

| Client | How it connects | Verified |
|---|---|---|
| Pi 1.5.0, generic OpenAI compat | `models.json` provider, `api: openai-completions`, base `http://vene:8095/v1` | bug-fix task: read, edit, bash tool calls over several turns; tests pass (23 s) |
| Pi 1.5.0, llama.cpp-style compat (`thinkingFormat: qwen-chat-template`, `max_tokens`, no developer role / strict) | same | multi-step task (fix + new function + tests), thinking high, ~12 turns, 92–98 % of each prompt reused (69 s) |
| Pi overflow detection | Pi's `isContextOverflow` on Bespoke's 400 | recognised (compaction triggers) |
| Pi classifier (`models.classify()`) | `/tokenize`, `/apply-template`, `/completion` + `n_probs` | flow reproduced in `tools/serve_matrix.py` |
| OpenAI Python SDK (2.x) | `chat.completions` streaming | developer role, strict tool, streamed tool-call deltas, `reasoning_effort`, cached tokens on turn 2 |
| Strata's server + Strata Control (the Strata app's engine path) | `strata-bespoke-flashnext.json` → `bespoke strata-engine` | `runtime start` + `verify` pass; chat, tools, Anthropic `/v1/messages`, `/v1/status`, `/metrics` |
| Strata app GUI | Load "bespoke-flashnext" in the Models screen | **not yet clicked through** (needs the owner's app session); the Control runtime path it uses is verified |

Found and fixed during validation: assistant tool-call `arguments` arrive as a JSON string (OpenAI format) and broke
the template (`cannot convert value into pairs`); they're now parsed before rendering.

Pi setup on another machine (for reference): `PI_CODING_AGENT_DIR=<dir>` with `models.json`:
`{"providers": {"bespoke": {"baseUrl": "http://192.168.1.2:8095/v1", "api": "openai-completions", "apiKey": "none",
"models": [{"id": "qwen3.8-flash-next", "contextWindow": 65536, "maxTokens": 16384, "reasoning": true}]}}}`.
Pi in `--print` mode reads stdin when it isn't a terminal: run it with `< /dev/null` from scripts.

## Cherry (Sage A1.5, Vulkan engine) — MVP scope (owner, 2026-11-08)

The cherry deployment is part of the MVP, not just VENE. Its MVP gaps (none started):

1. **q8 KV cache.** The Vulkan engine stores K/V as **f32** (`crates/vulkan/src/sage.rs`: `kc`/`vc` allocated as
   `max_ctx × nkv × hd × 4` bytes) — 4× q8. At 262k that's ~10.7 GiB for Sage's 10 attention layers and doesn't fit
   the 16 GB card. q8 (int8 + per-block scale, ~2.7 GiB at 262k) is required; the owner wants 262k context on cherry.
   Change the attention shaders (`attn_prep.comp`, `attn_partial.comp`, `p_attn*.comp`) and the allocation; validate
   with KL vs references.
2. **Verification:** run `tools/serve_matrix.py` and a Pi session against `vk-serve` (constrained decoding and tool
   choice assume Flash-Next-style special tokens / Qwen3-Coder XML calls: confirm Sage's template matches).
3. **Multi-conversation prompt cache:** implement `checkpoints` / `export_checkpoint` / `import_checkpoint` for the
   Vulkan backend (today single-conversation prefix reuse only).
4. **Web UI:** covered by the platform work (WORKPLAN Phase P.2); the Strata-app bridge (`strata-engine`) is CUDA-only.

Launch: `bespoke-infer/tools/bespoke-serve.sh cherry-sage.conf` (generic launcher, settings in
`bespoke-infer/configs/cherry-sage.conf`; defaults ctx 65536 until q8 KV lands).
