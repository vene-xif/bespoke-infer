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
