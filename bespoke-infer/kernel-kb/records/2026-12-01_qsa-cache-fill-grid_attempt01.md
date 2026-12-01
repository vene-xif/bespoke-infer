---
task: cherry-inkling2-vulkan QSA block-VRAM-cache fill grid overhaul (L-041b): enq-side tag hits, compact dirty-set worklist, vkCmdDispatchIndirect fill, deterministic RowDesc visit clock
platform: gfx1030
stage: refine
state: launch-bound (measured 0.386 ms/step warm, 2046 WGs + 2046 device-scope head exchanges per layer; new on-card numbers unknown)
action: replaced the always-on one-WG-per-set fill with an enq-built compact dirty-set worklist + atomicMax indirect args and a self-resetting fill WG0; moved the LRU clock from a device-local serial counter to the host-written RowDesc word 9 so enq can bump hit stamps race-free
compiled: yes
correct: unknown
tolerance: trunc16 f16 payload vs exact dequant (selftest cmp_part: rel m <= 1e-3, rel l <= 5e-3, accrel <= 5e-3); byte-identity for warm repeat D and replay clock-only rewrite
latency_ms: unknown (0.386 baseline; target ~0 warm, cold burst 256-1024 dirty sets)
speedup_vs_baseline: unknown (GPU A/B owner-pending)
verifier: glslc -O --target-env=vulkan1.3 -Ishaders + spirv-val --target-env vulkan1.3 (qsa_cache_enq/fill); cargo build --release -p cherry-inkling2-vulkan (0 warnings); cargo test -p bespoke-cherry-inkling2; on-card selftest --filter qsa_cache / qsa-cache-miss / qsa-cache-collide (D/E/F + multi-row + replay) pending
verdict: inconclusive
---

**Evidence.** Static validation green: `qsa_cache_enq.comp` / `qsa_cache_fill.comp` compile with `glslc --target-env=vulkan1.3` and pass `spirv-val --target-env vulkan1.3`; release build 0 warnings, unit tests green. The `glslc` memory-semantics overload rejected `atomicAdd/atomicMax(..., gl_StorageSemanticsBuffer, gl_SemanticsRelaxed)`; the shipped form uses `gl_StorageSemanticsNone, gl_SemanticsRelaxed` (device-scope relaxed, published by the enq→fill Rec barrier) and validates. No GPU run in this task; all on-card claims remain unknown.

**Why it should work.** enq already owns each set's chain-head exchange; `prev == 0` identifies exactly one thread per dirty set. That thread reserves a dense slot (`wcnt` relaxed atomicAdd), writes `worklist[slot] = set`, and lifts `args.x` (relaxed atomicMax). Warm requests are tag hits resolved in place (stamp = row clock, `stat7`), so they never link or reserve a slot. `dispatch_indirect` with `x == 0` is a Vulkan no-op: no WG, no meta preload, no device-scope atomic. Fill WG g reads `worklist[g]`, and WG0 restores `wcnt`/`args.x` for the next visit. The per-visit clock in RowDesc word 9 makes concurrent hit stamps identical, preserving byte-deterministic repeats; all values come from the tick block / device buffers, so recorded CBs replay correctly with only word 8/9 rewritten.

**When to apply.** Any set-associative GPU cache whose fill grid is static but whose dirty-set count is tiny/zero on the hot path, when the producer already performs a per-set first-link exchange that can double as the slot reservation. Requires an inter-dispatch barrier that covers INDIRECT_COMMAND_READ (Rec::sync does) and a proven single indirect-args fetch per dispatch (RADV/RDNA CP parse-time fetch, spec §7.3).

**When not to apply.** Without a host-rewritable per-visit tick value (hit bumps would need a device clock and cross-WG coordination); with no barrier between producer and indirect consumer; on drivers that re-read the indirect buffer after WGs start (the self-reset would then race — fallback: reset in the always-dispatched attention kernels). Do not add `qc_ctl_bytes` to `Qsa::cache_bytes`: that accounting excludes every qcache buffer.

**Rejected alternatives (also in deadends.md):** static min(8·kblk, sets) grid with stale-tag exits, gridsync + one writer, tiny finalize dispatch, host readback/CPU grid choice. See spec §3 for the measured/argued reasons.

**Owner gates before adoption:** selftest D stat0 delta 0 (zero fill WGs), E partial miss, F epoch invalidation, multi-row hit/miss mixing with worklist step snapshot, recorded-CB replay with clock/epoch rewrites; then AUX_PROF A/B (MIB 0/128/256, warm decode fill timestamps < 2 us/layer, step -0.35 ms class), probe `enq-misses` / `enq-hits` counters, and spec-check/KL parity.
