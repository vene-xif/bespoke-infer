# Dead ends

<date> | <platform> | <operator> | <what failed> | <why> | <do not retry if>

2026-11-20 | sm86 | hy4 MoE decode misses | zero-copy expert GEMVs reading the pinned host store directly | scattered small PCIe reads (~11 GB/s) and stalled SMs | do not retry if misses can be copied by a coalesced fetch kernel first
2026-11-20 | sm86 | hy4 MoE decode misses | expecting CPU tier + PCIe to add up (22 + 36 GB/s) | both read the same host DDR4 (~40 GB/s total); the split only moves the bottleneck | do not retry if host DRAM is the shared source
2026-11-20 | sm86 | hy4 adaptive expert cache | sizing the fetch kernel's job grid by the staging-slot count | admissions are not bounded by staging slots; jobs past the grid were never copied, slot tables went stale | do not retry if any admission path can exceed the grid; size the grid by the maximum unique experts per window
2026-11-20 | sm86 | hy4 validation | comparing two internal paths that read the same cache state | a corrupted shared table makes both agree | do not retry if a cache or table is shared; validate each path against an external reference
