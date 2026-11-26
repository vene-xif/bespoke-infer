---
platform: gfx1030
source: experiment (dspark_attn phase-2 pair-coverage failure pattern, 2026-11-25) + RDNA1 wave64 default
verified_on: 2026-11-25, RX 6900 XT, RADV (Mesa)
---

- RADV on RDNA1 (NAVI21) runs **64-lane subgroups** (wave32 is not the default). In a 256-thread workgroup there
  are only **4 subgroups**, not 8: any shader that partitions work as `gl_SubgroupID` over an assumed 8 (or
  strides lanes by 32) silently skips work — the skipped slots are uninitialized LDS, not zero.
- Portable partition: `uint nl = gl_SubgroupSize;` and stride by `nl` / `256u / nl`.
- Debug signature: per-partition invariants (softmax sum >= 1, count sums) written to a BAR mirror and read
  host-side catch this exactly; NaN-based checks do not.
