---
task: Hy4-Flash decode miss fetch (pinned host → VRAM, 2.71-3.76 MB blobs, 1-4 per layer)
platform: sm86
stage: refine
state: memory-bound
action: hy_fetch with 4 independent 16-byte loads in flight per thread, and 32 / 64 / 128 / 256 blocks per job.
compiled: yes
correct: yes
tolerance: byte copy
latency_ms: 38.7-39.9 (all misses over PCIe, every variant, per decode token)
speedup_vs_baseline: 1.00
verifier: sim/hy4/bench.sh HY4_CPU=0 HY4_FETCH_BLOCKS=32|64|128|256 (VENE)
verdict: rejected
---

## Evidence
With the CPU tier off, 180 misses × 2.9 MB = 522 MB per token; 39 ms − ~15 ms of GPU work ⇒ ~22 GB/s, the PCIe ceiling
measured for pinned copies (24.4 GB/s). No variant moved it. (An earlier nsys estimate of ~9 GB/s per fetch was profiler
overhead.)

## Why it worked or failed
The original kernel (32 blocks/job, one load in flight per thread) already saturates PCIe Gen4 x16 reads.

## When to apply
—

## When not to apply
Do not tune the fetch kernel further on this card; reduce miss bytes instead.
