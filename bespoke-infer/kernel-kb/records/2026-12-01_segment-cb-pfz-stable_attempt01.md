---
task: stabilize the segment_cb replay key on KVarN decode (ROI #10-B, CHERRY_CB_PFZ_STABLE)
platform: gfx1030
stage: refine
state: launch-bound (recorded CB churn every 512 tokens at deep decode)
action: collapse pfz to 0 for non-prefill segments using the full attn_pf predicate on the actual batch size
compiled: yes (whole crate build)
correct: unknown (GPU parity gated)
tolerance: bit-exact (barrier/key only)
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: cargo build --release -p cherry-inkling2-vulkan; cargo test -p bespoke-cherry-inkling2; CHERRY_CB_TRACE / CHERRY_STEP_TRACE on-card 1024-step A/B pending
verdict: inconclusive
---

**Evidence:** `segment_cb` computed `pf_chunks = ceil((pos+1)/512)` for every KVarN visit even though
`attn_pf` is only recorded when `(k.pf() || n >= 2 && pf_fam("attn")) && !emu && !attn_pf_off()`.
The patch uses actual `n` (not the rounded `nb`), keeps prefill bits verbatim, and adds opt-in trace.

**Why it worked or failed:** the key churn is pure replay-cache invalidation; no recorded prefill grid
changes on decode, so collapsing it cannot change device work. A/B still required.

**When to apply:** deep `--ram-kv --qsa` decode past a 512-token boundary.

**When not to apply:** prefill (keeps exact chunk/split bits), emu/no-attn-pf (already off).
