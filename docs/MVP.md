# Bespoke MVP: complete end-to-end serving

Owner's goal (2026-11-08): Bespoke serves its models **completely**, on VENE (Flash Next) and on cherry (Sage A1.5),
before the long speed / quant work. This file pins MVP scope and its state. Rewritten 2026-11-14 to match the code;
the 2026-11-08 version (pre-shell; Strata's app as the web UI) is in git history.

## Shape (DESIGN §1b)

- **Shell** (`bespoke-infer/shell`, binary `bespoke-shell <config.toml>`): what clients talk to. One TOML config,
  cores started on demand (one at a time, SIGTERM → SIGKILL on switch, no orphans), client dialects normalised to one
  canonical OpenAI subset, streaming passed through, admin API, JSONL request log, per-core logs, and the **web UI**
  (embedded, served at `/`).
- **Core**: one process per (machine, model), serving the contract on a local port. Cores link the **SDK**
  (`sdk/serve`: OpenAI + llama.cpp endpoints, `/health` / `/capabilities` / `/metrics`, speculative decoding loop,
  prompt cache, llguidance grammar, output parsing, Strata engine protocol; `sdk/sample`, `sdk/tokenize`).
- **Web UI is Bespoke's own** (DESIGN §1b.2: Chat, Cores, Monitor; **no agent page**, owner). Strata's app is not the
  UI; it remains usable on VENE through the Strata engine bridge (below).

## Decided scope

- Clients: **Pi** (baseline: everything Pi does), chat UIs, third-party coding agents speaking OpenAI chat completions
  with tools. Not Anthropic-API-only clients.
- One request at a time, others queue; a cached prompt state per conversation so alternating sessions / subagents
  don't re-prefill. Parallel decoding later.
- Text only (vision later). Started manually (service setup later).
- Context: **VENE 256k** (native RoPE, q8 KV; owner 2026-11-14). **Cherry 262k with q8 KV** (owner 2026-11-08).
- Launcher / config settings are **generic inference settings**, never model-specific; default reply limit 65,536
  (clamped to the context left) (owner).
- Thinking effort default **medium**; the client's setting controls it per request.

## VENE (Flash Next, CUDA) — MVP complete

Run: `bespoke-infer/tools/vene-shell.sh start` → shell on :8095 (UI at `http://192.168.1.2:8095/`), core
`vene-flashnext-cuda` on 127.0.0.1:8096. Config `bespoke-infer/configs/shell-vene.toml` (3.18 bpw, pk12 n-gram table,
ctx 262,144, q8 KV + KV streaming, MTP k = 4 / cut 0.70, int4 draft head, prompt cache 8 GiB RAM + spill to
`/mnt/barbara/bespoke/pcache-q8`). `shell-vene-368.toml`: same with the 3.68 bpw quant.

Working:
- `/v1/chat/completions` (streaming and not), `/v1/completions`, `/v1/models` (context length), `/health`.
- Jinja chat template (HF `apply_chat_template` semantics, HF `tojson`), `chat_template_kwargs`; `<think>` →
  `reasoning_content`; Qwen3-Coder XML tool calls → OpenAI `tool_calls` (typed arguments, streamed deltas; string
  `arguments` in history parsed before templating).
- Thinking controls from every dialect (Qwen flag, template kwargs, OpenAI `reasoning_effort`, OpenRouter `reasoning`,
  Anthropic `thinking`) → none / low / medium / high; `developer` → `system`; `max_completion_tokens`.
- Media parts → 400 "text only"; context overflow → 400 with Pi-recognisable text, `max_tokens` clamped.
- Sampler: temperature, top-k, top-p, min-p, presence / frequency / repeat penalties (+ last-n), `logit_bias`, seed
  (`-1` = random), stop strings; counter-based RNG (seed, position).
- Constrained decoding (llguidance): `tool_choice` auto / none / required / named, JSON-schema tool arguments,
  `response_format` json_object / json_schema; masks per speculative row; ~0 speed cost.
- Speculative decoding: MTP drafts, exact for greedy and distribution-exact for sampling; prompt-lookup drafts exist
  (opt-in `BESPOKE_LOOKUP=1`).
- Prompt reuse: live-sequence extension, checkpoints at the last two turn starts (taken mid-prefill), in-prompt
  checkpoints every 16k tokens, multi-conversation cache (RAM + disk spill, LRU), `cached_tokens` in usage,
  llama.cpp-style `timings`.
- llama.cpp extras (through the shell): `/props`, `/tokenize`, `/detokenize`, `/apply-template`, `/completion`
  (`n_predict`, `n_probs`).
- Cancellation: a client disconnect stops generation within a step.

Client compatibility (validated 2026-11-08/09; Pi re-checked through the shell at the port, 2026-11-09):

| Client | How | Verified |
|---|---|---|
| Pi 1.5.0, generic OpenAI compat | `models.json` provider, `api: openai-completions`, base `http://vene:8095/v1` | multi-turn bug-fix task with read / edit / bash tools |
| Pi 1.5.0, llama.cpp-style compat (`thinkingFormat: qwen-chat-template`) | same | multi-step task, thinking high, ~12 turns, 92–98 % of each prompt reused |
| Pi overflow detection / classifier | Bespoke's 400; `/tokenize`, `/apply-template`, `/completion` + `n_probs` | recognised; flow in `tools/serve_matrix.py` |
| OpenAI Python SDK 2.x | chat completions, streaming | developer role, strict tool, streamed tool calls, effort, cached tokens |
| Owner's W1–W5 harness (`backends-ab`) | OpenAI endpoint | runs unchanged |
| Strata app (bridge) | `strata-bespoke-flashnext.json` → `bespoke-infer/tools/strata-engine.sh` → `vene-flashnext-cuda strata-engine` | Strata server + Control runtime verified; **GUI click-through not done** (owner) |

Tests: `tools/serve_matrix.py` (32-check API matrix, run through the shell), `tools/pcache_test.py`,
`tools/strata_proto_test.py`. Pi setup: `PI_CODING_AGENT_DIR=<dir>` with a `models.json` provider
(`baseUrl http://192.168.1.2:8095/v1`, `api: openai-completions`, `apiKey: none`, model `qwen3.8-flash-next`,
`contextWindow 262144`); run Pi with `< /dev/null` from scripts.

Known gaps on VENE (none block the MVP's clients):
- The Strata bridge doesn't get the shell config's engine env (KV streaming, draft head, admit-staged; q8 KV is the
  engine default, so it applies, and the handshake reports `kv=int8` since 2026-11-14); its max context comes from the
  Strata JSON.
- `/health` shows no load stage / progress during the multi-minute load (the core ignores the progress callback).
- `/metrics` `extra` is empty: expert hit rate and KV-streaming counters reach only the core log, not the UI.
- Chat-completions `logprobs` / `top_logprobs` not supported (only `n_probs` on `/completion`); `n > 1` not supported.
- Sampler subset only (no typical-p, top-n-sigma, XTC, Mirostat, DRY, dynamic temperature, GBNF `grammar`).
- `tool_choice: auto` is not grammar-constrained (calls are parsed after the fact).

## Cherry (Sage A1.5, Vulkan, RX 6900 XT 16 GB, 31 GB RAM) — MVP not complete

Today Sage runs on the **old Vulkan engine** (`crates/vulkan` `sage.rs`, CLI `bespoke vk-serve`), started **outside
the shell** with `bespoke-infer/tools/bespoke-serve.sh cherry-sage.conf` (OpenAI API on :8091). Measured 2026-11-07:
decode ~124 t/s (benchmark), ~85–90 t/s in the server at ~3k context; prefill 650–750 t/s at 2–3k. `shell-cherry.toml`
lists only the 0.8B skeleton core.

**Cherry has 31 GB RAM and the owner runs other servers and apps there: check for a running bespoke process first and
never start a second one** (a second copy got the owner's Claude app OOM-killed on 2026-11-08).

Gaps:
1. **q8 KV cache** (required for 262k): the engine stores K / V as **f32** (~10.7 GiB at 262k for Sage's 10 attention
   layers; doesn't fit). Until then the config is ctx 65,536 with 10 GiB of expert VRAM.
2. **Behind the shell:** `vk-serve` already speaks the core contract (`contract::run`), so it can be a `[[core]]` in a
   cherry shell config, which also gives cherry the web UI. Its `/capabilities` wrongly claim `speculation` and
   `logprobs`.
3. **Multi-conversation prompt cache:** the Vulkan backend has only in-engine snapshot / restore (4 slots); no
   `checkpoints` / `export` / `import`.
4. **Verification:** request matrix + a Pi session against it (Sage's template vs the grammar / tool-call assumptions).

Open decision: WORKPLAN Phase S says cherry work is redone in the new shape (a Sage core built on the SDK, S.7, paused
by the owner 2026-11-08); Phase C as written fixes the old engine. Which one closes the cherry MVP is the owner's call.

## Beyond the MVP (DESIGN §1b; not started unless noted)

- Shell: prompt-cache index and RAM / disk tiers in the shell (DESIGN 1b.1; today inside each core, LRU, spill wiped at
  start), GDSF eviction, bundle manifests instead of command lines, settings schema + per-core settings editor in the
  UI, traffic recording, log rotation, Anthropic / Responses / Ollama front-ends, residency rules, N slots.
- Factory: `bespoke ingest / tune / eval / serve` on text bundles, the optimization ledger (today: env vars in the
  core), the technique library, recipe tooling (WORKPLAN S.6), machine profiles (only `machines/cherry.toml`).
