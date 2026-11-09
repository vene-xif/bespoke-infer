# LOG: serve (text layer, parser, sampler)

> Progress artifact (DESIGN §5.4a). Append-only.

## Summary of closed paths

None.

---

## L-001 · Chat template and tokenizer match the references

- **Date:** 2026-11-07
- **Change:** minijinja 3 with trim_blocks + lstrip_blocks, pycompat methods, `raise_exception`; serde_json with
  `preserve_order` (key order matters for `tools|tojson`, and for prefix caching: identical schemas must render
  byte-identically). HF `tokenizers` for tokenization.
- **Result:** Flash Next's `chat_template.jinja` renders **byte-identically** to Python jinja2 configured as HF's
  `apply_chat_template` on 4 cases (plain, tools, tool-call round trip with reasoning_content, enable_thinking=false;
  `tests/template/cases.py` + `ref.py`). Before `preserve_order`, the tools cases differed only in JSON key order.
  Tokenizer: `encode` gives the published ids exactly for nitinpanj's `short` (65 ids) and `code` (1,495 ids)
  passages, special tokens included.
- **Verdict:** ADOPTED
- **Commit:** (this commit)

## L-002 · Server on the Vulkan engine; exact one-pass top-k

- **Date:** 2026-11-07
- **Change:** `bespoke vk-serve` (Sage on cherry): the shared `start_server` runs any `Backend` on an engine thread
  (CUDA `serve` uses it too). Sampler: logits copied only when a penalty applies; top-k ≤ 256 by one pass with a
  sorted buffer (exactly the full-sort order, ties to the lower id; unit test against the full sort). Job log
  reports the mean engine step time.
- **Result (cherry, 6900 XT):** chat with thinking (`reasoning_content`), tool call (`get_weather` → typed
  arguments, `finish_reason: tool_calls`), SSE streaming all work. 200-token story: greedy 104 t/s; with
  temperature 0.7 / top-p 0.9 (top-k 20 default) 66 → 85 t/s after the sampler fix (sampling cost ~4.4 → ~1 ms).
  Prompt processing is still token by token (~100 t/s): batched prefill for Vulkan is next.
- **Verdict:** ADOPTED
- **Commit:** (this)

## L-003 · Multi-turn prefix reuse through recurrent-state checkpoints

- **Date:** 2026-11-07
- **Change:** `Backend::snapshot` / `restore` (default: none / reset). Jobs carry `turn_start` (last `<|im_start|>` of
  the prompt); `run_job` prefills up to it, checkpoints, prefills the rest. A later prompt that does not extend the
  consumed tokens restores the latest checkpoint inside the common prefix. Vulkan engine: conv + GDN states
  (~60 MB) copied to / from GTT slots by a copy shader, 4 slots, oldest reused; attention KV needs no copy
  (positions below the checkpoint are unchanged). A reset drops all checkpoints (KV about to be overwritten).
- **Result (cherry, Sage):** 2-turn chat over a 2.8k-token document: turn 2 reused 2,802 / 2,893 tokens, 1.2 s vs
  5.5 s fresh; greedy reply identical to the fresh run.
- **Verdict:** ADOPTED. (The CUDA engine still resets: needs the same checkpoint hooks.)
- **Commit:** (this)

## L-004 · Flash Next on vene through the server: W1-style numbers; CUDA checkpoints

- **Date:** 2026-11-07
- **Change:** CUDA engine recurrent-state checkpoints (GDN conv + S, PLE history; pinned host, ≤ 4 slots) behind
  the `Backend::snapshot` / `restore` hooks — multi-turn prefix reuse now works on vene too.
- **Result (vene, `bespoke serve`, BESPOKE_MARGIN_MIB=3072, ctx 32k):**
  - W1-style request (8,814-token Rust-code prompt, 512 tokens, temperature 1.0 / top-p 0.95 / top-k 20):
    prefill 358 t/s cold, **539 t/s** warm; decode **33–35 t/s** at that depth (engine step ~29 ms; ~17 ms
    at shallow depth with a warm cache, cuda LOG L-009). Strata on the same class of workload: ~1,100–1,250 /
    ~88–93 (with MTP).
  - 2-turn chat over 3.8k tokens: turn 2 reused 3,895 / 3,920 tokens, 2.8 s vs 9.5 s.
  - Chat with thinking, tool calls: verified earlier this session (vene, port 8095).
- **Verdict:** ADOPTED
- **Addendum (f16 KV, default 1.5 GB margin, ctx 32k):** expert cache 7,070 slots; W1-style request: decode
  33–35 → **36.6 t/s**; prefill 292 t/s on a cold first run (2,048-token passes at this margin; 539 t/s with
  BESPOKE_MARGIN_MIB=3072 and 4,096-token passes). Re-sending the same prompt: 8,807 / 8,814 tokens reused
  (checkpoint at the turn start), 14 s instead of 44 s. The margin is the prefill-vs-decode knob for the tuner.

## L-005 · Request normalization for Pi / Strata / OpenAI agents (WORKPLAN 1.1)

- **Date:** 2026-11-08
- **Change:** `request.rs`: developer → system; media parts → 400 text-only; thinking controls from every client
  dialect mapped onto the template's `xhigh | medium | low` (the template raises on anything else, e.g. Strata's
  agent's `high`); OpenAI-style overflow error (`context_length_exceeded`, Pi-recognisable text) and `max_tokens`
  clamped to the remaining context; `usage.prompt_tokens_details.cached_tokens`; `repeat_penalty`; timings carry
  `prompt_per_second` / `predicted_per_second`; `/health`; context length in `/v1/models`.
- **Result:** `tools/serve_matrix.py` 16/16 on VENE.
- **Verdict:** ADOPTED.

## L-006 · Multi-conversation prompt cache (WORKPLAN 1.2)

- **Date:** 2026-11-08
- **Why:** one live sequence plus in-engine checkpoints meant two alternating conversations (subagents, two chats)
  re-prefilled every turn.
- **Change:** `prompt_cache.rs` (RAM budget `BESPOKE_PCACHE_RAM_MB`, default 8192; spill dir `BESPOKE_PCACHE_DIR`,
  default none; disk budget `BESPOKE_PCACHE_DISK_GB`, default 64; LRU; an entry is replaced by a later turn of the
  same conversation). `run_job_cached`: when a request leaves the live conversation before its latest checkpoint,
  that checkpoint is exported into the cache; a request extending a cached prefix longer than what the live sequence
  offers imports it. Backend trait: `checkpoints`, `export_checkpoint`, `import_checkpoint` (CUDA engine:
  cuda LOG L-040).
- **Result (`tools/pcache_test.py`, two conversations of ~6.4–6.8k tokens alternating 3 turns, greedy):** turn
  prefill 5.0–5.3 s without the cache → 0.66–0.78 s from RAM (save 110–125 ms, load 139–164 ms, ~52 KB/token:
  325–341 MiB per conversation), ~1.5 s from disk spill on `/mnt/barbara`. Greedy outputs vs no cache: 4/6
  identical; the difference is the usual checkpoint + tail vs whole-prompt prefill arithmetic (same as single-
  conversation prefix reuse); cache from RAM vs from disk: identical.
- **Verdict:** ADOPTED. On VENE the serve script sets `BESPOKE_PCACHE_DIR=/mnt/barbara/bespoke/pcache` (empty
  value disables spill).

## L-007 · Constrained decoding with llguidance (WORKPLAN 1.3)

- **Date:** 2026-11-08
- **Change:** `constrain.rs`: per-request Lark grammar for llguidance 1.9 (MIT, Rust; token trie built once per
  server from tokenizer.json with `toktrie_hf_tokenizers`, logits width from config `vocab_size`, EOS =
  `<|im_end|>`, `<|endoftext|>`). `response_format` (`json_object`, `json_schema`) → `%json`; `tool_choice`
  `required` / named function → the model's Qwen3-Coder XML call format with per-parameter values (strings raw,
  string enums as alternatives, other types `%json`; required params mandatory, optional ones optional, schema order;
  parallel calls joined by `\n` unless `parallel_tool_calls: false` or a named function); `tool_choice: none` →
  `<tool_call>` logit -inf. When the prompt ends inside `<think>`, the grammar starts with free text up to the
  `</think>` token. `</think>`, `<tool_call>`, `</tool_call>` are added tokens: grammars reference them by id
  (`<[id]>`), as text they never match. The mask (`compute_mask_or_eos`: EOS-only once the grammar is complete) is
  applied before every sample, including each speculative verify row after committing the rows before it; drafts the
  mask rules out are rejected as usual.
- **Result:** `tools/serve_matrix.py` 26/26 on VENE (forced / named calls with and without thinking, enum respected,
  `none`, JSON schema with and without thinking, JSON object, missing named tool → 400). Speed (500-token JSON list,
  warm, greedy): 98.7 t/s with the grammar vs 98.8 t/s without (acceptance 93–94 %). Unit tests incl. a real-tokenizer
  test (`BESPOKE_TEST_TOKENIZER=<tokenizer.json> cargo test -p bespoke-serve constrain`).
- **Limits:** `tool_choice: auto` isn't constrained (tool calls parsed after the fact, as before); fixed parameter
  order; masks computed on the host (GPU masks with WORKPLAN 2.4).
- **Verdict:** ADOPTED.

## L-008 · llama.cpp native endpoints (WORKPLAN 1.4)

- **Date:** 2026-11-08
- **Change:** `llamacpp.rs`: `GET /props` (`chat_template`, `n_ctx`, `default_generation_settings`, `total_slots`,
  `modalities`), `POST /tokenize` (`with_pieces` optional), `/detokenize`, `/apply-template` (same normalization and
  thinking mapping as chat), `/completion` (string or token prompt, `n_predict`, `n_probs` → llama.cpp-shaped
  `completion_probabilities` with pre-sampling `top_logprobs` from a full-row log-softmax; non-streaming). Jobs with
  `n_probs` run without speculation and record each emitted position's top-n.
- **Result:** `tools/serve_matrix.py` 31/31 on VENE, including Pi's classifier flow (single-token labels from
  `/tokenize "\n"+label`, `/apply-template` with thinking off, `/completion n_predict 1, n_probs 256` ranks both
  labels).
- **Verdict:** ADOPTED. Real-Pi check in WORKPLAN 1.6.

## L-009 · Strata engine protocol: the Strata app manages Bespoke as a native engine (WORKPLAN 1.5)

- **Date:** 2026-11-08
- **Why:** the owner wants full parity with the Strata app (managed engine, monitor, status). The app manages engines
  only through Strata Control, which always runs Strata's own Python server, which spawns the config's `exe` and
  drives it with a stdin/stdout line protocol.
- **Change:** `strata.rs` (`bespoke_serve::strata::run`) speaks that protocol over the same `run_job_cached` as the
  HTTP server (prefix reuse, prompt cache, MTP speculation): `INFO` / `READY <ctx> stop`; `GEN` with sampling keys
  (greedy unless `temperature` is given, like Strata's engine) → `RESUME`, `PP` progress + 5 s heartbeats while a
  prompt is read, `T`, `LP` (logprobs=K), `DONE` (15 positional fields), `ERR`; `STOP` ends generation at the next
  token (DONE counts only emitted tokens); the end-of-reply token is sent as a `T` line (Strata's server derives
  `finish: stop` from it); `VRAM` → ERR (not elastic); `QUIT`. CLI `bespoke strata-engine`, launched by
  `tools/strata-engine.sh` (Strata puts `--serve` first). Strata repo: one added file
  `strata-bespoke-flashnext.json` (exe = the wrapper, args = model / n-gram / max context, Strata's gsq-iq3s pack
  tokenizer: ids identical to ours except 243 padding entries).
- **Result:** `tools/strata_proto_test.py` passes (handshake 23 s, greedy, sampled + logprobs, 230 tokens at
  ~87 t/s, STOP after 10, VRAM refused). Strata's server on it: `/v1/status` (`service: strata, engine: bespoke`),
  chat with reasoning, tool calls (`finish: tool_calls`), Anthropic `/v1/messages` (`end_turn`), `/metrics` request
  records with decode t/s. Strata Control: `models list` shows `bespoke-flashnext` (present, no issues);
  `strata profile create bespoke-test --from-config strata-bespoke-flashnext.json` + `strata runtime start` →
  "ready, config/launch verified, generation checked" (the app's Load path).
- **Limits:** batch slots and session save/restore not supported; Strata's server does its own templating, tool
  parsing and structured output ("prompt_and_validate"), so Bespoke's llguidance grammars apply only on Bespoke's
  own HTTP server.
- **Verdict:** ADOPTED. GUI check in WORKPLAN 1.6.

## L-010 · Merged into the SDK: one serving crate for every core (P0.1)

- **Date:** 2026-11-09
- **Change:** the old `crates/serve` (this LOG's history) becomes `sdk/serve` (`bespoke-sdk-serve`), replacing the lean
  v0 contract server the skeleton core used. Kept: the `Backend` trait, the job loop (speculative decoding, prompt
  cache with checkpoints / export / import, constrained decoding, n_probs, timings), llama.cpp extras, the Strata
  engine protocol, output parsing. Sampler and text are the SDK crates (`sampler` / `text` re-exports; the SDK text
  crate carries the HF `tojson` fix the old copy lacked). New `contract` module (DESIGN 1b.1): `run(addr, CoreInfo,
  engine)` binds at once and loads the engine on its own thread with `progress(stage, fraction)` → `/health`
  (`loading` / `ready` / `failed`, generating endpoints answer 503 until ready), `/capabilities` (contract 1, features,
  grammar reported from llguidance availability), `/metrics` (required counters + last job's timings).
- **Bug fixed (found by the contract's cancellation test):** a streamed request kept generating after the client
  went away — the SSE task ignored failed sends and kept draining the job's token channel, so the worker never saw
  the disconnect (skeleton: a 3,000-token stream cut after 1 s ran to 1,369 tokens / EOS). The task now stops when the
  client side is closed; the job ends at its next token (same test: 81 tokens, `cancelled` 1). Non-streamed requests
  already stopped (the dropped receiver fails the worker's send).
- **Migrations:** skeleton core implements `Backend` (gains the prompt-reuse logic and constrained decoding for
  free); the `bespoke` CLI's `start_server` uses `contract::run`.
- Tests: `cargo test -p bespoke-sdk-serve` 11 passed. Skeleton through the shell on cherry: health, capabilities,
  chat, thinking, metrics, cancellation verified.
