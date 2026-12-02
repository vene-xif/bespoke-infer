---
task: cherry mode-0 short-conv prefill (gfx1030): C=2304, n>=64, SLIDE=32 tokens per invocation, w[c][0..3] loaded once, one xin() call per token
platform: gfx1030
stage: refine
state: unknown (no ncu/nsys; owner spec estimates conv 57.25 ms from AUX_PROF)
action: add `conv.comp` specialization constant SLIDE (constant_id 1, default 0) with a 32-token sliding window re-primed on seq/r0 boundaries, engine dispatch spec [RUNGRID, SLIDE] and grid.y=ceil(n/32) behind `CHERRY_PF_CONV_SLIDE`, replay bit 22
compiled: yes
correct: unknown on GPU; in-memory NumPy f32 model matched 149,436/149,436 outputs bitwise over 8 configurations including multi-run batches, MoE combine, dynamic taps and residual
tolerance: exact bitwise f32
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout (100/100 .comp); cargo build --release -p cherry-inkling2-vulkan; cargo test --manifest-path engine/Cargo.toml (52/52); CPU model (throwaway, not committed)
verdict: inconclusive (default 0 pending owner ABBA/KL/spec-check)
---

## Evidence

All shaders compile and validate, the release build is warning-free, and all 52 CPU tests pass (two new tests pin the pure gate and the distinct replay bit). The host-side f32 model compares `conv_out` against `conv_slide` at n = 64, 100, 2048 and 2049, with run lengths 1/3/5/7/8/31/32/33/63/64/128/300, `flags` 0..3 (residual and MoE combine), `k` = 1/4/8 experts, dynamic taps on/off, and every 32-row tile: 149,436/149,436 identical bit patterns. No GPU dispatch was made; speed, VGPRs and KL remain unmeasured here.

## Why it should work

`xin()` is the dominant read: for the MoE combine it sums `k` expert rows, and the shipped path calls it 4x per token. Keeping `xs[1..3]` in registers and shifting after each token reduces that to one call per token with the same per-token operand values. The `j = 0..3` and `lag = 0..3` accumulation chains and the `(xs[0] + o) * norm` / residual expressions are written in the same order as `conv_out`, and any run boundary re-primes `xs[1..3]` from `xin`/`past` exactly as the first row of a run does in the shipped shader.

## When to apply

Plain prefill (`k.pf()`, `spec != 2`, no emulation, `k.n >= 64`, mode 0 only) with the strict opt-in `CHERRY_PF_CONV_SLIDE=1`. `AUX_PROF=1` deliberately keeps the arm enabled so the `conv` tag can be timed. Replay bit 22 separates the changed pipeline spec and grid.

## When not to apply

Toggle 0 (the default), mode 1/2, decode, speculative verify (`spec == 2`), emulation and short batches (`n < 64`) keep the shipped pipeline and grid byte-for-byte.

## Reopen / gate

Owner must run a paired ABBA 4096-token prefill with bitwise/KL 0, `short.ref.f32` KL <= 0.003506, `bench-ram 32768` decode regression, `spec-check --widths 0,1,3,7` (0/128) and cold-cache shaderstats. Keep the default at 0 until those pass; the 57.25 -> 18-24 ms number is a spec estimate, not a measurement.
