---
task: Inkling 2 decode mat-vec (same shapes), LDS staging per 256-value tile
platform: gfx803
stage: refine
state: latency-bound
action: 8 rows per 256-thread workgroup, per tile: dword loads of the rows' raw bytes and the x tile into LDS, decode from LDS
compiled: yes
correct: yes
tolerance: max rel err < 1e-5 (selftest)
latency_ms: 32-token decode GPU mmv total 5.9 s vs 1.8 s naive
speedup_vs_baseline: 0.31
verifier: forward t32 --chunk 1 with AUX_PROF=1
verdict: rejected
---

## Evidence
3x slower than the naive kernel. 41 KB of LDS (worst-case x tile and full codebook table) limited occupancy to one
workgroup per CU, and every 656-byte tile paid two barriers.

## Why it worked or failed
Per-tile barriers serialize tiny loads; low occupancy hides nothing.

## When to apply
—

## When not to apply
Do not stage tile by tile when the tile is a few hundred bytes; stage whole rows (mmv3).
