---
task: ROI #16 — n=1 F32 router GEMV (128x2304) + promoted max8 top-8 in one dispatch, gfx1030
platform: gfx1030
stage: refine
state: launch-bound
action: Added router_gemv1.comp (n=1 mmv FMT=0 body + relay + router.comp tail with empty-ballot guard) and wired it behind strict CHERRY_ROUTER_GEMV1 as replay-key arm bit 4, with in-CB rdone fill and a two-submission selftest.
compiled: yes
correct: unknown
tolerance: bitwise (rlog f32 bits, ids u32, rw f32 bits, rdone == 0) — GPU fixture written, not executed in this pass
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders router_gemv1.comp; spirv-val --target-env vulkan1.3 --scalar-block-layout router_gemv1.spv; cargo build --release -p cherry-inkling2-vulkan; cargo test -p bespoke-cherry-inkling2; selftest --filter router_gemv1 (supervisor GPU gate)
verdict: inconclusive
---

**Evidence.** Prototype evidence (`/tmp/router_gemv_opt_report.md`, attempt 2026-11-30): 16/16 seeds bit-exact, hot 8.240 -> 7.040 us (1.170x), cold 9.320 -> 6.880 us (1.355x); projected 48-visit saving 0.0576 hot / 0.1171 cold ms/step, NOT the 0.11176 ms/step byte floor. Static gates in this pass: glslc + spirv-val clean, release build 0 warnings, 28/28 Rust unit tests pass. GPU selftest / shaderstats / spec-check / paired bench-ram A/B are deferred to the supervisor (no GPU commands run here).

**Why it should work / risks.** The GEMV body keeps mmv.comp's FMT=0, NB=1 unit order and wg_sum; the tail is router.comp's max/ballot selector with the `k > ne` empty-ballot guard the raw prototype lacked. The Device AcquireRelease relay elects one closing WG without polling; that WG resets rdone with Release. `rec.fill` is recorded inside the CB, so replay poisons cannot leak a stale count; arms bit 4 rides the replay key (and clears bit 0 when both toggles are set), so an env flip cannot replay an old arm. Push is 104 bytes, asserted in engine.rs and selftest.rs.

**When to apply.** n=1 decode visits only, F32 router tensor (`fmt == 0`, `row_bytes == k*4`), tuned `mmv_eff == 0`, decode/non-emu/non-profile. Keep opt-in until paired GPU A/B wins in every rep.

**When not to apply.** n>=2 (serial closing-WG tail does not pay — see deadends.md 2026-11-30), K-split, dedup variants, EMU, prefill, profile mode.
