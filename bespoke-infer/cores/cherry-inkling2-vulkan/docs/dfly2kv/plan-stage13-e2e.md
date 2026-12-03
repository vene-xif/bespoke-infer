# Stage 13 (`L-013`): End-to-End Production Readiness Stress Test Suite

## Objective
Run a comprehensive, real-world end-to-end production stress test against the **deployed stack** (`/mnt/dura/inkling/bin/cherry-inkling2-vulkan` + `bespoke-shell` started via `/home/vene/.local/bin/inkling2_bespoke` on `:8088` shell / `:8098` core), verifying every feature, edge case, concurrency/parking path, and resource budget under live HTTP traffic. Fix any bug uncovered, re-verify, log `L-013`, and leave the production stack verified and clean.

## Ground Rules
- Always deploy via `deploy/install.sh` before testing the live stack.
- Check if `/home/vene/.local/bin/inkling2_bespoke status` is already running; restart cleanly (`stop` then `start`, or `restart`) so we test the newly installed binary and `shell-cherry-inkling2.toml`.
- Verify **hard 768 MiB desktop VRAM reserve** (`mem_info_vram_used` / `VRAM ... / 16368 MiB` in core logs and `sysfs` `mem_info_vram_used` on `/sys/class/drm/card*/device/`) stays within budget (`<= 15,600 MiB` engine + desktop headroom, i.e., `>= 768 MiB` free or engine boot log confirming `1088` KV pages with drafter / `CHERRY_RESERVE_MIB=768`).
- Do NOT leave broken/dangling processes or temp files in `/tmp` or `/` when done. Check whether `inkling2_bespoke` should remain running or stopped cleanly (check its initial state before starting; if it was stopped, leave it stopped or cleanly verified — note its final state in the report).
- Do NOT yield while waiting on background commands — run synchronously or wait for completion.

## E2E Test Matrix (via live HTTP against `:8088` shell & `:8098` core)

Write a reusable Python E2E test harness (e.g. `bespoke-infer/cores/cherry-inkling2-vulkan/tools/e2e_stress.py`, committed or kept clean) that tests and asserts every category below, printing PASS/FAIL + exact metrics:

1. **Health, Models & Boot Invariants**
   - `GET /health` → 200 Ready on both shell (`:8088`) and core (`:8098`).
   - `GET /v1/models` → lists `inkling-2-mini` with `vision` modality advertised.
   - Inspect core startup log: confirm `balanced` KV recipe, `1088` KV pages (with drafter), `32 state slots, 4096 pages (192 MiB + 0 MiB allocated on demand)`, `mmproj` loaded in host RAM (0 MiB VRAM), `CHERRY_RESERVE_MIB=768`.

2. **Speculative Decoding Live Verification**
   - Fresh solo chat completion (non-reused prefix, no image): verify core logs show active drafting (`draft_n > 0`, `draft_accepted > 0`), coherent output, and strong tok/s (`>= 60 tok/s`).
   - Verify prefix-reused follow-up turn and vision requests gracefully bypass speculation without error or panic.

3. **Thinking / Reasoning Effort Levels**
   - Test `reasoning_effort` / effort levels (`low`, `medium`, `high` — check exact parameter name supported by `bespoke-shell` / `sdk/serve`) on both streaming and non-streaming `/v1/chat/completions`.
   - Verify reasoning content (`reasoning_content` / `<think>` separation as implemented by shell) and final `content` are properly separated and coherent.

4. **Tool Calling & Structured Output / Grammar**
   - Multi-turn tool call: provide OpenAI `tools` schema (`get_weather`, `calculator`), verify valid `tool_calls` JSON with matching function name & parseable arguments, feed back `role: "tool"` result, verify coherent final answer.
   - Parallel tool calls (prompt requesting 2 tool calls at once) if supported by the model/shell.
   - Structured output / `response_format` (`json_object` / `json_schema` if supported by shell/core) — verify strictly valid JSON output.

5. **Streaming SSE, `logprobs`, Stop Sequences & Edge Cases**
   - Streaming SSE `/v1/chat/completions`: valid `data: {...}` chunks, final `[DONE]`, non-empty `usage` (with `stream_options: {"include_usage": true}`).
   - `logprobs: true, top_logprobs: 3` on both streaming and non-streaming `/v1/chat/completions` AND `/v1/completions`: verify finite `logprob <= 0.0`, `top_logprobs` length `<= 3`, and chosen token matches.
   - Stop sequences (`stop: ["STOP_HERE"]`): generation halts cleanly without emitting the stop string.
   - Edge cases: `max_tokens: 0` → immediate empty response (`finish_reason: length`); empty prompt on `/v1/completions` → clean HTTP 400 (no hang, no panic, server stays `Health::Ready`).

6. **Stream Cancellation / Client Disconnect Safety**
   - Start 2 concurrent streaming requests with `max_tokens: 512`, abruptly close both TCP sockets after receiving ~10 chunks.
   - Immediately send a follow-up request: verify it succeeds (200 OK), no stuck slots, no panic, VRAM/RSS stable.

7. **Prompt Caching, Multi-Turn Reuse & Fork/Branching**
   - Send a ~2k-token shared system prompt + Turn 1, then Turn 2 (continuation) and Turn 2b (forked branch from Turn 1): verify prefix cache hit (`prompt_eval` time drops / core logs show `reused > 0`) and coherent, distinct answers for both branches.

8. **Vision / Multimodal Live E2E**
   - Send a real PNG image (generated cleanly via Python) as base64 `image_url` in `/v1/chat/completions`: verify coherent visual description (200 OK).
   - Repeat with the **same** image: verify SHA-256 vision cache hit (faster) + span-aware prefix reuse.
   - Send a **different** image with the same text prompt: verify prefix reuse does NOT erroneously reuse across the different image span, and description matches the new image.
   - Send a **multi-image** request (2 distinct images in one turn): verify 200 OK and coherent response.

9. **Multi-Agent Concurrency Storm (> Resident Slots → RAM KV Detach / Park / Unpark)**
   - Launch **6 concurrent multi-turn agents** simultaneously (exceeding `--slots 2`), each with a ~4k-token prompt (some sharing a prefix, some unique) doing 2 turns each.
   - Verify **100% 200 OK** (12/12 turns), coherent non-corrupted outputs, zero panics/NaNs, core logs showing slot detach / RAM park / unpark, and bounded RSS/VRAM growth.

10. **Sustained Resource & Reserve Check**
    - After all 9 suites complete, check `/health` (still Ready), `mem_info_vram_used` vs total VRAM (768 MiB reserve respected), process RSS (no runaway leak), and core/shell logs for any `PANIC`, `NaN`, `ERROR`, or unhandled warnings.

## If Any Failure Occurs
- Diagnose root cause, fix cleanly in code (no workarounds!), rebuild `--release`, re-run `deploy/install.sh`, restart the stack, and re-run the failing E2E tests + affected G1–G4 gates.

## Deliverables
- Commit `tools/e2e_stress.py` + any fixes cleanly on `inkling/aux`.
- Log `L-013` in `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md` with exact E2E results, latencies, VRAM/RSS numbers, and production sign-off.
- Return a concise final report summarizing all 10 E2E categories and any fixes made.
