# Serving: graphs, host gaps, prompt cache, checkpoints

## Prompt cache via recurrent-state checkpoints
- **Mechanism:** hybrid models can't reuse a KV prefix alone; the recurrent state (GDN conv + S, PLE history) has to be
  checkpointed at turn starts. Multi-turn reuse via checkpoints: ADOPTED (serve LOG L-003); multi-conversation cache
  with export / import: ADOPTED (serve L-006, cuda L-040: ~52 KB per token of recurrent state, export ~115 ms).
- **Prefill independent of pass length** (combine order fixed per token): ADOPTED (L-064). This makes checkpoints at
  any position exact.
- **Mid-pass checkpoints** (no segmenting at turn starts): ADOPTED (L-065); the first attempt showed no gain (L-055)
  because prefill then depended on pass length.
- **In-prompt checkpoints every 16,384 fresh tokens** (Strata's `--prompt-cache-every`): ADOPTED (L-069).
- **Prompt-cache RAM 24 GiB** (Strata 40): REJECTED, 8 GiB kept (L-079): bigger RAM cache cost fresh 32k prefills
  5–7 % (less page cache for the n-gram rows).

## Host side of a decode round
- **Graph-captured steps:** ADOPTED everywhere on VENE (L-009); the plain path too.
- **Host gaps on sampled serving** (L-113): n-gram rows fetched in parallel, expert-cache update deferred until after
  the rollback launch, one-sync draft pick, lean draft host path.
- **Persistent-buffer MTP chain in one conditional graph:** deferred (L-121): CUDA conditional bodies can't hold
  memory-allocation nodes; the serving idle it would remove is ~0.4–0.6 ms per round.

## Request handling
- Chat template / tokenizer verified against references (serve L-001); request normalization for Pi / OpenAI agents
  (serve L-005); constrained decoding with llguidance (serve L-007); llama.cpp native endpoints (serve L-008).
- The Strata app bridge (serve L-009) was removed 2026-11-14: Bespoke's own web UI is the front end.
