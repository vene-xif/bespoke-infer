---
task: cherry-inkling2-vulkan, fmt 9 (IQ3_XXS) ffn_gate_up_exps, 13 layers x 128 experts, K=2304, rows=2304; IN-PLACE block-major BSOA for both pf2 prefill (RAW=0, SOA=2) and mmv6 decode (SOA=2)
platform: gfx1030
stage: refine
state: in-place-retained-v27-tune
action: keep ONE in-place BSOA tensor (d / [sb][ib][half][row] qs / [sb][ib][row] aux); CANDIDATES_VERSION stays 27 so only `-bsoa`-tagged shapes tune fresh
compiled: yes
correct: prefill bit-exact (owner gate); decode bit-exact in selftest; v28 global re-tune removed, owner decode/spec re-gate pending
tolerance: bitwise (prefill Q8_1 byte stream and decode f32 bits); negative controls require >=1 differing bit with finite nonzero output
latency_ms: prefill gemm_gu_situ_q8 655.7 -> 599.8 ms (owner, bit-identical); decode 14.97 ms/step measured with v28, TRUE in-place decode with v27 pending owner gate
speedup_vs_baseline: prefill -55.9 ms; no decode claim until the v27 in-place A/B + spec-check re-run
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val on 99/99 .comp and BSOA specializations; cargo build --release --bin cherry-inkling2-vulkan; cargo test --release -p bespoke-cherry-inkling2 (44/44); owner GPU decode/spec gate still pending
verdict: in-place layout retained; dual-copy variant rejected (3,225 MiB VRAM, GTT spill)
---

## Evidence

- Expert planes: d @ 0 = 41,472 B, qs @ 41,472 (1,327,104 B), aux @ 1,368,576 (663,552 B), total
  2,032,128 B = `98 * 9 * 2304` exactly; zero padding, zero extra VRAM (arena `eb * nexp + 64` unchanged).
- Enumeration from the GGUF header: 13 fmt 9 gate_up tensors (blk 9,10,11,13,14,15,16,17,19,20,21,22,23),
  29 of 48 slot visits; every one has a down tensor of fmt 10/11. Boot asserts enumerate those tensors before
  `upload_card`, not a constant layer.
- Prefill (standalone `/tmp/guprobe` harness, reported by the design spec, NOT re-measured here): shipped RAW=1
  5.0550 ms vs pf2 4.2186 ms at 2048 tok / RN=4 / cap 64, same YHASH `cd80cfcfe4a4be00`; static shaderstats
  VGPR 128, SGPR 108, 0 spills, Scratch 0, LDS 16,384 B. These numbers are unverified in-engine until the
  cold-cache RADV shaderstats gate runs with the 124-B push and 11 spec words.
- Decode sector argument (unverified): RPW=8 / 8 lanes per row makes each BSOA `(bi,half)` load one full
  32-B sector per wave at SITU=0; SITU=1 needs waves>=2 to complete those sectors, hence the post-`min_wgs`
  clamp. Line granularity and end-to-end ms/step remain a hardware gate.
- Local verification this session: 99/99 shaders compiled and validated, release build and host tests green;
  no GPU dispatch, no full-model benchmark, service untouched.

## Why it worked or failed

Byte permutation preserves dequant values and the FP expression tree is copied from the shipped IQ3 branches
(`wp[k4] -> Wi`, `s += gd(...)`, `d * (0.5 + aux>>28) * 0.5`). Across the K span the prefetch hides the two extra
qs dword loads; decode's extra dword load per group is expected neutral only if the sector identity holds.
The replay bit and `-bsoa` tune key prevent a CB or tuned WAVES choice recorded under row-major bytes from
being replayed against block-major bytes.

## When to apply

fmt 9 gate_up on gfx1030 with `CANDIDATES_VERSION=27`, after the in-engine shaderstats, `selftest --filter bsoa`,
prefill-KL and TRUE in-place decode + spec-check gates pass. Keep `CHERRY_GU_BSOA=0` until then. Decode uses
`mmv6` `SOA=2` / `group_dot_bsoa`; there is no duplicate tensor.

## When not to apply

Any other format or tensor, AUX_EMU=1, MMQ/XQ/GU-fuse/SITU-Q8 off, dedup-GU/TN128/A256 on, wave32, ff % 64 != 0,
or a model without fmt 9 gate_up plus down fmt 10/11: boot refuses with an explicit message. Do not append a
spec word to `gemm_mmq.comp` (deadends: 128-K raw records / word 11) or add a BSOA reader to `mmv6_moe_dedup`.

## Post-mortem (L-065, 2026-12-02): v28 regression and the rejected dual-copy fix

- The 0.34 W=0-only logit split was NOT in `group_dot_bsoa` (selftest is bit-exact for SITU 0/1 and all
  WAVES/TLDS). `CANDIDATES_VERSION=28` globally re-tuned every shape; e.g. `f1-m32-nb1` changed 0 -> 104,
  while `K::mmv_eff` rewrites 100..4000 choices to choice 0 at `nb > 1`. Verify therefore used mmv and the
  n=1 step used mmv4. Version 27 is retained: only `-bsoa`-tagged shapes tune fresh.
- W=1 +9.2 / W=7 +3.8 ms came from the same v28 re-tune of unrelated dense / MoE-down shapes. The remaining
  +0.77 ms/step may be 64-B line amplification in the block-major layout (q01/q23 ~9 KiB apart, aux on a
  third line, `[row][sb]` d shares no line across superblocks) versus row-major SoA's 98 B in two lines.
  This is a HYPOTHESIS: the true in-place decode with v27 has NOT been measured yet.
- Dual-copy fix REJECTED and reverted: a prefill-only `.bsoa` twin costs 2,032,128 B x 128 experts x 13
  layers = 3,225 MiB, not 260 MiB (that was one layer). Production measured weights 10,863 -> 14,088 MiB,
  VRAM 16,365/16,368 MiB and GTT spill at 31.37 ms/step. In-place, one tensor, zero extra VRAM is mandatory.
- Owner gate still open: TRUE in-place `bench-ram 32768` <=14.25 ms/step, W=7 ~10.2, spec-check 0/128,
  all with `CANDIDATES_VERSION=27`. No decode speed claim until then.
