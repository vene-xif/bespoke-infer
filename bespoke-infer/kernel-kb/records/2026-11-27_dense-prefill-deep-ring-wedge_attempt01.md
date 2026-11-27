---
task: inkling2 dense prefill (run_many chunked, --chunk 512) at prompt depth 160000 / 200000 / 250000 tokens on the cherry VRAM pool
platform: gfx1030
stage: draft
state: unknown
action: no code change - located a pre-existing failure: dense prefill at prompt >= 160k dies mid-prefill with a compute-ring job timeout (amdgpu "ring comp_1.2.0/1.3.0 timeout, signaled seq=N emitted seq=N+1", recovered by ring reset, Vulkan client sees ERROR_DEVICE_LOST)
compiled: yes
correct: no
tolerance: n/a
latency_ms: unknown (wedges ~380 s into the run, i.e. late in the prefill)
speedup_vs_baseline: n/a
verifier: cherry-inkling2-vulkan sparse-probe deep260096.tokens --prompt {160000,200000,250000} --modes dense - reproduced IDENTICALLY on unmodified HEAD 24111bf (git worktree); prompt 131072 completes clean (18.37 ms/step decode), journalctl shows self-recovering resets only at >= 160k
verdict: inconclusive
---

**Evidence.** Two binaries (HEAD and L-017 worktree, dense path byte-identical) fail at the same wall time (~380 s) for 160k/200k/250k prompts, always DURING prefill (no decode output); the kernel never returns and amdgpu resets the ring - the card survives (reset succeeds), the process gets ERROR_DEVICE_LOST. Not a hang loop in attn_pf (all loops bounded); consistent with one job exceeding the 10 s compute job timeout near the end of prefill - but the per-chunk cost model predicts ~3-5 s worst case at these depths, so the mechanism is unresolved.

**Why it worked or failed** unknown - filed as a locator, not a diagnosis. Next candidate evidence to gather: AUX_DEBUG=1 record-mode trace at prompt 160k (per-dispatch names) to identify the timed-out kernel, or CHERRY_NO_REPLAY per-dispatch fences.

**When to apply** this is the depth ceiling for real corpora above ~131k until fixed: probe/gate corpora must stay <= 131072 prompt; capacity runs above it must use the synthetic prefill-free bench-ram path.

**When not to apply** QSA, KV-pool placement and drafter work are exonerated (HEAD reproduces); do not bisect L-017 changes for it.
