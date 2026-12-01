---
task: ROI #20 follow-up on cherry / gfx1030 - decouple CHERRY_CONV_KV_ROPE from CHERRY_ATTN3_QB so the K/V clip+FWHT arm can be A/B'd alone on all 48 layers
platform: gfx1030
stage: refine
state: unknown
action: split the visit predicate into kv_fuse (conv K/V only, QSA included) and afuse (kv_fuse + attn3 QB/TAB), pass kv=kv_fuse to conv_kv_fused, dispatch qkvr with spec KV=0 in the K/V-only arm, and split the replay arm bits
compiled: yes
correct: unknown
tolerance: bitwise equality vs the unfused conv+qkvr+reltab path for the K/V-only arm (selftest --filter conv_kv_rope covers hd=0/128, modes 0/2, rot 0/2/4/6); full-fuse gates unchanged (GPU fixtures not run in this static-only task)
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml; cargo test --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/engine/Cargo.toml --lib
verdict: inconclusive
---

**Evidence.** `conv_kv_fuse_arm(k)` (conv_kv_fuse && conv_kv_rope && !emu && !pf && !attn_pf_off && !skip("conv")) is evaluated before the conv group. `afuse` is now that predicate plus attn3_qb, `!AUX_NO_ATTN3` and the existing non-QSA-full exclusion. `conv_kv_fused_mode` receives `kv = kv_fuse`, and every `!afuse` visit dispatches `g.pipe("qkvr", &[(!kv_fuse) as u32])`: KV=1 for plain visits, KV=0 (Q/R heads only) when conv_kv_fused owns K/V. reltab remains in place in the K/V-only arm; the full arm still skips qkvr + reltab and uses the 9-word attn3 spec and 212-B push. Replay identity has three states via bit 6 (`ARM_CONV_KV_ROPE`, K/V-only) and bit 5 (`ARM_ATTN_FUSE`, full), so an env flip cannot replay a CB recorded under the other arm. Both toggles remain strict boot-time 0/1 opt-ins with default 0. Static gates green for this follow-up set: release build 0 warnings, 31/31 lib tests, shader compile + spirv-val on all four touched shaders.

**Why it works.** qkvr's K clip (`mul = 1.0`) and V rmsnorm + optional rot&2/rot&4 FWHT are already implemented verbatim inside conv_kv_fused's kv=1 path; nothing in that path needs attn3's Q clip or inline reltab bias. Removing the K/V heads from qkvr leaves its Q (0..23) and R (40..63) heads untouched, so reltab's input and the merge are unchanged. QSA full visits now benefit too: they keep `attn_qsa`, but no longer pay qkvr's per-key inline relb loads for K/V they no longer perform.

**When to apply.** Decode/verify batches on gfx1030 with either `CHERRY_CONV_KV_ROPE=1` alone (K/V-only A/B) or both toggles on (previous full fuse). Boot-time toggle parsing and the replay arm bits keep the two configurations isolated.

**When not to apply.** Prefill / attn_pf / emu / `AUX_SKIP=conv` (the shared shape predicate) stay on the plain conv+qkvr KV=1 + reltab route. `AUX_NO_ATTN3` only blocks the full fuse: with CHERRY_CONV_KV_ROPE=1 the K/V-only arm still applies while attn3 falls back. No default flip or GPU binary was run here: the owner must run `selftest --filter conv_kv_rope`, `spec-check --widths 0,1,2,3,4,7`, full selftest and paired `bench-ram 32768` A/B before adopting either arm.
