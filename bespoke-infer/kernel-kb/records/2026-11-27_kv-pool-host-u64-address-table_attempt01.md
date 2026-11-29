---
task: host-RAM KV pool for inkling2 cherry engine - let kv.glsl pool addressing (cache_loc / kvn_tile) read pool pages living in pinned host memory while pages stay 256-key chunks in an arbitrary chunk list
platform: gfx1030
stage: draft
state: sync-bound
action: added a `layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U64 { uint64_t v[]; }` chunk-address table read inside kv.glsl pool_page() (page -> host chunk base), all shaders including kv.glsl got the new U64 declaration
compiled: yes
correct: no
tolerance: n/a - the card died before correctness could be measured
latency_ms: unknown (GPU wedged)
speedup_vs_baseline: unknown
verifier: selftest (died at "attn2 fmt 1/1 tcap 512", "m 0 vs 14.0" then comp_1.3.0 timeout); repro 2/2; bisected via git worktree HEAD 24111bf (green, rc=0) vs HEAD+U64 (dead)
verdict: rejected
---

**Evidence.** Any build whose kv.glsl contained the pool_page() u64 deref wedged the RADV compute ring on the first selftest attention check (amdgpu: ring comp_1.3.0 timeout, Ring reset failed -> cold reboot). Deleting pool_page and the U64 declaration - keeping the rest of the Phase B host plumbing - returned selftest to 75 ok / rc=0. The U64 declaration with buffer_reference_align=8 alone bisected safe; the dereference body was the killer.

**Why it worked or failed** unknown at mechanism level (RADV/CS anomaly - likely the scalar u64 buffer_reference layout on this driver combination). The outcome that matters: an indirection table read from within a widely-included shader header is not viable on this stack.

**When to apply** never put table-driven indirection inside shader headers compiled into every kernel on RADV/gfx1030.

**When not to apply** n/a. The replacement: one contiguous `Place::Host` arena for the whole pool - the pushed Cache.base is just a device address, so host placement needs ZERO shader changes (plain VRAM addressing over GTT).
