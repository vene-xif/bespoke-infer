---
task: cold-cache MoE autotune + SGN=1 mmv6 candidate arm on cherry / Inkling-2-Mini gate_up f6..f9 and down f10/f11 (CANDIDATES_VERSION 24 -> 25)
platform: gfx1030
stage: refine
state: unknown
action: add ic_flush.comp (64 KiB per WG, one sink word per WG) to MoE tune reps with a free-VRAM-checked 256/192/144 MiB scratch fallback, encode SGN=1 as 2000+flags*100+waves, and rank all of it behind CHERRY_TUNE_COLD
compiled: yes
correct: unknown
tolerance: 0 bit differences for SGN=0 vs 1 (selftest --filter sgn / situ_fuse, owner, not run here)
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: spirv-val --target-env vulkan1.3 ic_flush.spv, cargo build --release -p cherry-inkling2-vulkan, cargo test -p bespoke-cherry-inkling2
verdict: inconclusive
---

**Evidence:** `ic_flush.comp` reads dwords (507 GB/s streaming baseline) from a read-only scratch; every WG stores its XOR into `sink[gl_WorkGroupID.x]`, so no DCE of 4095 WGs and no atomics/races. Scratch allocation checks `g.vram_sysfs()` free VRAM and keeps 768 MiB headroom; it steps 256 -> 192 -> 144 MiB and finally falls back to the unchanged warm loop. The candidate profile is keyed by pipeline name in the shared Rec, so `ic_flush` timestamps cannot contaminate the candidate mean. No extra `Rec::barrier`: ungrouped `Rec::dispatch` already emits the full barrier. `mmv6_spec_full` takes `sgn` in place of the hardcoded index 7; all decoders accept both 2000..3000 and 3000..4000 while the SoA asserts stay 3000-only. Unit tests pin flags/waves/base decoding and min-wgs base preservation. Signed-zero selftest fixture uses an all-(-0.0) IQ3_XXS row with zero sign indices, so both SGN arms must return bit-identical -0.0.

**Why it worked or failed:** the old tuner's eight back-to-back reps kept each 16 MiB expert set in the 128 MiB Infinity Cache; runtime reads 128 experts cold. Cold ranking and the SGN arm are candidate-set changes only; no cross-family family selection is forced. GPU oracle, flush bandwidth and paired wall A/B are owner gates and were not run here.

**When to apply:** MoE tune keys on 16 GiB gfx1030 with at least 768 MiB free VRAM beyond the sweep; escape hatch `CHERRY_TUNE_COLD=0` reproduces the v24 warm ranking in the same binary.

**When not to apply:** dense keys stay warm-ranked; do not allocate scratch when sysfs is missing or free VRAM is below the reserve; do not hand-edit cached choice JSON (the version bump invalidates it).
