---
task: Hy4-Flash decode, hide PCIe expert misses behind compute by predicting layer L+1's routed experts during layer L (41 MoE layers x 16 of 512 experts, ~4.4 misses per layer at hit 0.725)
platform: sm86
stage: draft
state: memory-bound
action: Pre-gating prefetch. In layer L's FFN, run layer L+1's F32 router + top-16 on L's FFN input; a one-thread planner on a side stream lists the predicted non-resident experts (rank-major, at most P) and a fetch kernel copies them into a 2-bank staging area; layer L+1's plan treats prefetched experts as hits (and admits them by a device-to-device copy). Events order main and side streams inside the CUDA graph.
compiled: yes
correct: yes
tolerance: weights only move; outputs identical by construction
latency_ms: 32.73 (rank cut 4) vs 31.76 off (per decode token, 96 forced tokens, pinned CPU tier, quiet machine)
speedup_vs_baseline: 0.97
verifier: sim/hy4/bench.sh HY4_PREFETCH=0|8 HY4_PF_RANK=0|1|2|4|8|16, repeated and interleaved (VENE)
verdict: rejected
---

## Evidence
All 16 predicted picks (P=8): 203 experts prefetched per token, 72 used (precision 35 %, 40 % of misses covered); effective
hit 0.725 → 0.853, but 45.6 vs 31.5 ms/token: the prefetch moved 590 MB/token over PCIe. Rank cuts: rank 1 / 2 / 4 / 8
prefetch 6.5 / 13.4 / 30 / 76 experts per token, use 4.0 / 8.5 / 18 / 39. Rank 0 (prediction computed, nothing fetched)
costs 32.88 vs 31.76 ms (+1.1 ms: the extra F32 router GEMV + top-k per layer). Rank 4 saved 0.15 ms of that.

## Why it worked or failed
The routing of layer L+1 is poorly predicted from layer L's FFN input on this model (4 HC streams; the next router reads a
different mix of them after another attention block). Wrong predictions cost the same PCIe bytes as right ones, and PCIe
plus the CPU tier already saturate host DRAM (~40 GB/s), so every wasted byte delays a real miss. The prediction itself
(0.26 GB of F32 router weights per token) costs more than the few hits it buys.

## When to apply
Models whose next-layer routing is well predicted from the current residual (measure precision AND recall with plan
counters first: here recall at precision ≥ 60 % was ~10 %), and only when host DRAM has spare bandwidth.

## When not to apply
Hyper-connection models (several residual streams mixed per layer) without a measured predictor; any setup where PCIe
or host DRAM is already the bottleneck.
