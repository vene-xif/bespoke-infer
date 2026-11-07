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
