---
platform: gfx1030
source: RDNA2 ISA §3.6.6 (LDS allocation granularity) and §2.3.1 (64 banks x 4 B); Vulkan 1.3 maxComputeSharedMemorySize; RADV/ACO shaderstats on Mesa 26.0.8 (RX 6900 XT, 2026-12-01/02)
verified_on: 2026-12-02, cherry RX 6900 XT toolchain (static derivation; per-arm shaderstats rows still pending the GPU gate)
---

Hardware facts used by the Wave B `attn_pf` LOWREG design. These supersede the numbers in the
internal `spec_pf_attn_vgpr.md` draft; that spec must not be the sole source of hardware facts.

- **LDS allocation is 1 KiB, not 4 KiB.** RDNA2 ISA §3.6.6: 256 Dwords, 1,024-B alignment per
  allocation block. `RADV_DEBUG=shaderstats` **floors** its reported LDS to that block, so the
  acceptance test is `reported + 1023 >= analytic_true`, and occupancy must use
  `ceil(true / 1024) * 1024`, never the floored reported value.
- **64 LDS banks x 4 B** (RDNA2 ISA §2.3.1), not 32. With the 5-vec4 (20-Dword) row stride used by
  the staged relb vectors, `qi` has period 16 and the leading vec4 of successive rows hits **16
  distinct banks**: no 2-way read-broadcast conflict on gfx1030. The 2-way claim in the draft came
  from a gfx803 (32-bank) artifact; keep stride 5, drop the mod-32 numbers.
- **65,536 B is the Vulkan per-workgroup cap** (`maxComputeSharedMemorySize`), not a physical CU
  limit (the CU file is 512 KiB). The 16-wave32 / 2-workgroup-at-256-threads ceiling is **measured
  RADV/ACO behaviour on this toolchain** (VGPR 128 x 256 threads = 65,536 register slots and 16 wave
  slots exactly), not an architectural law. Future levers must come from the <=32 KiB LDS and
  <=128 VGPR budgets, not a third workgroup.
- The draft's claim that the KVarN 2-bit 152-VGPR shape is limited to 1 WG is
  `[MEASURED occupancy pending]`: no shaderstats/wave-count run at 152 VGPR + 34 KiB was performed.
  The Wave B clamp is a conservative safety decision independent of that claim.

## Corrected analytic attn_pf LDS (f16 kvarn6 unless labelled)

The draft's §0 and §1 disagree on LOWREG=2 by 32 B; adopt the §1 convention (24,892) everywhere and
record the 32-B difference here. All rows include the +4 B `seg_end` and the dead 16-B `LRL`
placeholder that HEAD's `LOWREG=0` specialization also carries.

| arm | true (B) | allocated (B, ceil/1 KiB) | 2 WGs (B) | status |
|---|---:|---:|---:|---|
| HEAD | 16,624 | 17,408 | 34,816 | fits |
| LOWREG=1 | 20,660 | 21,504 | 43,008 | fits |
| LOWREG=2 (§1 convention; §0 said 24,924) | 24,912 | 25,600 | 51,200 | fits |
| LOWREG=2 + f32 block | 31,056 | 31,744 | 63,488 | fits, 2,048-B margin |
| LOWREG=1 + f32 KVarN | 29,844 | 30,720 | 61,440 | fits |
| LOWREG=2 + f32 KVarN | 34,128 | 34,816 | 69,632 | **does not fit** -> clamp to LOWREG=1 |
