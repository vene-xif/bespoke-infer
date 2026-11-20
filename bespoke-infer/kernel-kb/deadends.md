# Dead ends

<date> | <platform> | <operator> | <what failed> | <why> | <do not retry if>

2026-11-20 | sm86 | hy4 MoE decode misses | zero-copy expert GEMVs reading the pinned host store directly | scattered small PCIe reads (~11 GB/s) and stalled SMs | do not retry if misses can be copied by a coalesced fetch kernel first
2026-11-20 | sm86 | hy4 MoE decode misses | expecting CPU tier + PCIe to add up (22 + 36 GB/s) | both read the same host DDR4 (~40 GB/s total); the split only moves the bottleneck | do not retry if host DRAM is the shared source
