---
task: mmv7 MOE grouped-decode grid - waves per workgroup (rows/wg = 8 * waves; spec [fmt, NB=8, K/32, waves, 64*waves, MOE=1]) for the expert GEMMs ffn_gate_up_exps (2304 rows x K 2304) and ffn_down_exps (2304 rows x K 1152), UD-IQ3_XXS, 128 experts x top_k 8, batched decode n = 2 / 4 / 8 rows
platform: gfx1030 (RX 6900 XT)
stage: refine
state: memory-bound
action: swept waves 1/2/4/8 against the hardcoded waves=4 plus a grouped-off (CHERRY_MOE7=0, mmv_moe) baseline; kept waves=4, no code change
compiled: yes
correct: yes
tolerance: bit-identical outputs across waves (per-(expert row, pair) dot order is waves-independent)
latency_ms: n=8 depth 8192, median of the last 32 of 64 steps: w1 42.29 / w2 33.38 / w4 31.94 / w8 32.33 / grouped-off 39.95 ms/step
speedup_vs_baseline: w4 vs grouped-off 1.25x at n=8, 1.03x at n=4; w4 vs next-best grid (w8) 1.01x
verifier: throwaway in-process bench (engine/examples/bench_moe7.rs, Engine::new + run_many_cands, one microbatch of n rows, AUX_NO_REPLAY=1 AUX_PROF=1), deleted after logging; kernel split at w4 n=8: moe_gate_up 6.29 + moe_down 3.62 + moe_route 0.52 ms/step
verdict: adopted
---

**Evidence** (waves | ms/step n=2 | n=4 | n=8, profiled run so no replay-cache reuse):
grouped-off 19.12 / 25.64 / 39.95 · w1 26.96 / 31.92 / 42.29 · w2 22.41 / 25.71 / 33.38 ·
**w4 22.06 / 24.96 / 31.94** · w8 22.32 / 25.60 / 32.33. Kernel-level (n=8): w4 gate_up+down 9.91 ms/step
vs grouped-off 18.57 - the grouping itself is the win, the grid on top of it is fine.
Bandwidth: ~50 distinct experts per tensor per layer-pass at n=8 (64 pairs, 128 experts), ~5.4 GB of expert
weights per step in 9.9 ms = ~550 GB/s effective, at/above the 507 GB/s streaming roofline thanks to the
Infinity Cache (see hardware/gfx1030/membw_and_matvec_baseline.md) - the kernel is at the roofline, so the
grid knob has almost no headroom left.

**Why it worked or failed**: the expert pass is pure weight-bandwidth at these batch sizes; waves only trades
workgroup size (64..512 threads) against per-row load redundancy inside a workgroup. 256 threads (waves=4)
saturates the memory pipeline; 64-thread groups (w1) starve it (-32 % at n=8), larger groups add nothing.
Notable second finding: at n=2 the *grouped path itself* loses to ungrouped mmv_moe (22.06 vs 19.12 ms/step:
moe_route 0.5 ms plus underfilled row tiles with <= 2 pairs per expert). Left unchanged: switching the
n=2 threshold changes the expert-sum order and therefore logits (L-012 exemption logic), outside a grid sweep.

**When to apply**: any re-tune of the grouped MOE decode grid on gfx1030 - start from waves=4 and measure
n=8; the n>=4 optimum is flat (w4..w8 within 1.2 %).
**When not to apply**: speculative-verify batches (n=2 rows) run ungrouped by the L-012 exemption, the grid
there is moot; prefill uses gemm_moe tiles, not this grid.
