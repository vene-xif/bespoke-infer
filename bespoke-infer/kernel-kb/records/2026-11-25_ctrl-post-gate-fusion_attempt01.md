---
task: Inkling 2 loop-control post stage, decode, D = 2304, rank 64: ctrl_gain + ctrl_forget F32 [64 -> 2304] mat-vecs
+ the gate out = (cur - tanh(forget)*cur) + tanh(gain)*msg (+ optional RMS-norm), 4 controls x 48 slots per token
platform: gfx1030
stage: refine
state: launch-bound
action: one fused kernel ctrl_post (128 threads, 64 rows x 2 lanes, cgate staged in LDS, one shuffleXor per row)
replaces ctrl_gain + ctrl_forget (2 mmv dispatches) + barrier + ctrl mode-1 (single-workgroup pass over the whole
step); a separate rmsnorm dispatch follows where the control ends in a norm; ctrl mode 0 split over grid.y = 2
(one half per workgroup, 1 wg_sum instead of 2 sequential); decode-only (prefill / emu keep the split stages),
toggles CHERRY_NO_CTRL_POST=1
compiled: yes
correct: yes
tolerance: G3 multi-check / decode-check and G4 state-check bit-identical across reps at k8v8 and k6v6; G2 (prefill path untouched) unchanged vs golden: short k6v6 KL 0.0052 top1 97.79 %, long k6v6 0.0059 / 96.59 %
latency_ms: ctrl stages 2.32 -> 1.41 ms/step ungrouped at depth 0 (ctrl 1.07+gf 0.63+down 0.62 -> ctrl 0.31+post 0.50+down 0.60); dispatches 480 -> 288 per token; step-level paired A/B n=3: nopost 10.90 / 12.10 / 13.00 / 16.30 / 20.50 vs on 10.80 / 12.00 / 12.90 / 16.30 / 20.40 ms
speedup_vs_baseline: 1.01 step (stage 1.6 on the control kernels)
verifier: cherry-inkling2-vulkan selftest 83/83, multi-check, decode-check, state-check, bench-depth paired blocks, AUX_NO_GROUPS=1 AUX_PROF=1
verdict: adopted
---

## Evidence
mode 1 was one workgroup per (control, row-of-batch): 2,304 tanh pairs applied serially on 256 threads while 79 of
80 CUs idled; the gain / forget mat-vecs round-tripped 2 x 9 KB per control through VRAM. ctrl_post dots both weight
matrices from LDS-staged cgate (2,304 rows x 72 F32 reads, 36 workgroups) and applies the gate in-register. Stage
timers: ctrl (mode 0, now grid.y = 2) 1.07 -> 0.31; gain + forget + mode-1 (1.17) -> ctrl_post 0.50 (+ the rmsnorm
showing up in the shared rmsnorm stage). The step-level gain is smaller than the stage sum because part of the old
mode-1 time overlapped other stages' tails in the recorded pipeline.

## Why it worked or failed
Fusing a dot into its consumer is free when the operand is already staged (cgate in LDS once per workgroup, weight
rows read straight to registers); it removes 96 dispatches + 2 barriers + 2 x 44 KB VRAM round-trips per token. The
mode-0 split is bit-identical (same per-thread 12-element sums, same wg_sum), halved live registers, one barrier.

## When to apply
Small-M (64) tall (M = 2,304) F32 projections whose result is consumed by an elementwise epilogue; per-row
transcendental gates where the old form serialized the epilogue on one workgroup.

## When not to apply
Prefill (grouped gain / forget GEMMs raced in mixed loads, root cause open LOG L-020 - keep the split stages there)
and the oracle-emulation path. Do not expect a large step-level win once stages already overlap: measure the stage,
then verify the step.
