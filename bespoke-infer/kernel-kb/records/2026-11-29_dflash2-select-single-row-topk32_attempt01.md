---
task: dflash2_select rank-256 DFlash-2 candidate selector; Q8_0 pred/succ codebooks [201024,256], 7 slots, p.topk 16 -> 32 (CHERRY_DFLASH2_TOPK), plus utility-calibrated adaptive W on the host
platform: gfx1030
stage: refine
state: unknown
action: replace the 16x16 edge tile with the single active predecessor row folded into g_e (SH_PG), split up to 32 candidates over 8 lanes each, pin chosen-candidate confidence to out_q[224..230], and add CHERRY_ADAPTIVE_W util / Threshold modes
compiled: yes
correct: unknown (GPU oracle not run: :8088 live; CPU unit tests passed)
tolerance: GPU oracle pending; host unit tests use exact integer / 1e-6 assertions, no GPU tolerance claimed
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Ishaders -o /tmp/dflash2_select.spv shaders/dflash2_select.comp && spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/dflash2_select.spv; cargo test --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/engine/Cargo.toml --lib; cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml
verdict: inconclusive
---

**Evidence** — Shader compiles and validates (0 errors); push layout stays 88 B. Engine lib tests 7/7 pass, including new `adaptive_w_select` Threshold/Util and env-parse tests; release build succeeds. GPU selftest (`selftest --filter dflash2`, now covering topk 16 and 32 with the fixed confidence offset) and spec-check were deliberately NOT run: the live :8088 service owns the GPU.

**Why it worked or failed** — The sequential walk only ever reads the row of the previously chosen predecessor, so computing all 16x16 edges per slot wasted 15/16 of the dequantize+LDS traffic. Folding that one row into `SH_PG` and assigning 8 lanes per candidate keeps 256 threads busy while covering the full top-32 candidate set. The confidence move to words 224..230 decouples adaptive W from the variable-size q rows. Expected utility is `E(w)=1+sum_{k=0..w-1} prod_{j=0..k} confs[j]` divided by the calibrated per-width ms curve; w is clamped to >= 1 because spec verification needs a draft row.

**When to apply** — DFlash-2 decode with topk <= 32, especially when the selector's dequantize/LDS work is measurable; util mode once per-width ms costs have been calibrated on the target card.

**When not to apply** — Any run where the GPU oracle (greedy stream vs W=0, sampled acceptance path) has not been re-run; sampled topk < 16 needs the selftest draw distribution checked. No speedup is claimed without A/B timings.
