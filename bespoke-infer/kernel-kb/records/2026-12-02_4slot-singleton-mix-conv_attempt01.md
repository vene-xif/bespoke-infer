---
task: cherry/gfx1030 4-slot plain decode (n = 4, four distinct singleton runs) - deferred-conv depth-mix fusion validity and first-live-tick CB replay
platform: gfx1030
stage: refine
state: unknown
action: make mix_a_conv(_32) read each batch row's own seq/r0/nseq and run conv_row(row, r0, seq, 0, c) for singletons, capture/ commit per row, widen the fuse gate to spec=0 && nrun==n, fix ctrl_ks8 to n<=15, and warm distinct-sequence decode CBs at 2/3/4 rows
compiled: yes
correct: unknown
tolerance: bitwise vs conv.comp mode 2 + mix_a(_32) + mix_b(_32) on y / conv_state / chist / partials / dst (new selftest filter arms; GPU fixture not run in this CPU-only task)
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout (4 shaders); cargo build --release -p cherry-inkling2-vulkan from /home/vene/Projects/Bespoke; cargo test --manifest-path engine/Cargo.toml (54 CPU tests, 0 GPU)
verdict: inconclusive
---

**Evidence:** all four edited shaders compile and validate; release build and all 54 CPU-only engine tests pass. The gate is now `k.n <= 8 && (k.spec == 2 && k.runs1 || k.spec == 0 && k.nrun == k.n as u16)`; `n == 1` is subsumed by `nrun == n`. Single-run spec=2 stays on the old path: its tick rows all carry row 0's `(seq, r0=0, nseq=n)`, so `conv_row(r0+b, r0, seq, b, c)`, WG-0-only capture and the row-0-only phase-2 commit are unchanged. For singleton rows (`nseq == 1`) each workgroup reads its own `(seq, r0=b, nseq=1)`, calls `conv_row(b, r0, seq, 0, c)`, captures its own history slot and commits its own three taps over the channels it owns; `mix_b(_32)` skips n == 1 (inline commit already done) and keeps the multi-row run owner at row 0.

**Why it worked or failed:** the old shaders hard-coded row 0's descriptor and committed only when `nseq >= 2`; for four distinct singleton sequences that reads the wrong history/tokens and leaves every conv state uncommitted. Per-row descriptors are the only source that can address four independent sequences, while branching on `nseq == 1` keeps the already-verified single-run tree untouched. `ctrl_ks8` was dead at n = 16 (`pf()` is true once n >= gemm_min() = 16), so the honest range is n <= 15; widening it is an owner-gated arm.

**When to apply:** plain spec=0 decode batches of 2..8 distinct singleton sequences on gfx1030; the same gate also admits n == 1. Distinct-sequence CB keys (`multi=false`, `runs1=false`, `nrun=n`) are now warmed at boot for 2/3/4 actual rows; n = 3 rounds to nb = 4 but keeps its own `nrun` key. CHERRY_MIX32 and CHERRY_GATE_UP_SOA stay default OFF; the wave32 path only runs with the existing opt-in.

**When not to apply:** spec=2 batches with more than one run (verify keeps its old gates), prefill, and tap-dump runs. Do not claim adoption before the owner runs `selftest --filter mix_a_conv` / `mix_a_conv_32` on card (0 bit diffs including the new singleton arm), `shaderstats` (0 spills / 0 scratch, VGPR <= twin + 8), `spec-check --widths 0,1,2,3,4,7`, KL vs the pre-#19 binary and a 3-rep paired `bench-ram 32768` A/B at >= +2 %. No GPU was touched and no speed number was measured in this task.
