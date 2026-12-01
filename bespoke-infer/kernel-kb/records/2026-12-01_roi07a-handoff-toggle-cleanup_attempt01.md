---
task: greedy GPU speculative handoff toggle cleanup on cherry / Inkling-2-Mini (CHERRY_SPEC_HANDOFF, 300/2040/32000 prompts, W=0..7)
platform: gfx1030
stage: refine
state: unknown
action: keep greedy handoff opt-in with strict case-insensitive parsing, validate the device hand block in spec_round_end, and clear handoff_active at emission stop points without dropping a needed conv rewind
compiled: yes
correct: unknown
tolerance: 0 bit differences in the stream parity gates (owner, not run here)
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: spirv-val (shader set untouched), cargo build --release -p cherry-inkling2-vulkan, cargo test -p bespoke-cherry-inkling2
verdict: inconclusive
---

**Evidence:** release build 0 warnings, 28/28 unit tests green including new strict-toggle parsing cases. `spec_round_end` now rejects `rows != w + 1`, `acc > w` and `final_tok >= vocab_used` before slicing `hand[8..8+w]` or committing. `spec_handoff_stop()` clears `handoff_active` at serve emission stops and at the last spec-check round; `spec_off()` still flushes the truncated round's conv taps first.

**Why it worked or failed:** no paired GPU A/B was run in this slice, so the default stays `=1` opt-in (L-027's neutral verdict stands); empty/garbage env values must not arm a speculative path. `spec_clear_rewind()` cannot be called at an emission stop: it would drop the rewind needed by `spec_off` before the end-of-turn drafter snapshot.

**When to apply:** whenever a device-written hand block feeds host slicing or sequence commit; whenever a toggle gates a correctness-sensitive path.

**When not to apply:** do not flip the default on static evidence only; require the interleaved paired wall A/B from the spec (G3), plus 7b's f64-exp parity result before sampling handoff.
