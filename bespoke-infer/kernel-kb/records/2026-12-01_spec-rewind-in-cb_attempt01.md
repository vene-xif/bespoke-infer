---
task: fold the pending guarded conv rewind into the next plain tick CB (ROI #10-C, CHERRY_SPEC_REWIND_MERGE)
platform: gfx1030
stage: refine
state: sync-bound (dedicated submit + fence per partial-accept tick)
action: host-only arm (ctl[3/4/SPEC_SLOT] + Engine.rewind_armed mirror); guarded dispatch at head of armed plain CBs; retire after wait
compiled: yes (whole crate build)
correct: unknown (spec-check / spec-mt gated)
tolerance: bit-exact
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: cargo build --release -p cherry-inkling2-vulkan; cargo test -p bespoke-cherry-inkling2; spec-check widths 0..7 and spec-mt pending
verdict: inconclusive
---

**Evidence:** the conv_rewind shader already guards on ctl[3] at replay time. The host arm writes that
word without submitting; an extra replay-key bit keeps armed/unarmed CBs distinct. Every ctl[3]
writer/clearer also updates the mirror: run_cb after wait, spec_off (synchronous fallback),
spec_clear_rewind, and draft/handoff rounds (flush-before-overwrite).

**Why it worked or failed:** removes one submit/fence pair per pending rewind without changing math.
The mirror is the invariant that prevents a lost or stale restore.

**When to apply:** partial-accept speculation followed by a plain tick.

**When not to apply:** no pending rewind; rollback paths that restore conv state directly.
