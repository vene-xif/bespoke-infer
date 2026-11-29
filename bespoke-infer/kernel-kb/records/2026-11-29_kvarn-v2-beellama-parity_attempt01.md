---
task: KVarN seal 128x128 f16 tile, BeeLlama dual-axis variance balancer, 2..8 bit codes + axes; pinned 128-token sink tile, f16 tail / batch, WHT default-on (cherry gfx1030)
platform: gfx1030
stage: draft
state: unknown
action: port kvarn.cu::kvarn_quantize_tile verbatim (immutable f16 LDS tile, unbiased std, log clamp, 16 Gauss-Seidel iterations, best iterate) and switch tail/batch to f16 with a pinned tile-0 mapping
compiled: yes
correct: unknown
tolerance: unknown (GPU oracle not run in this worker; selftest fixtures updated for the coordinator)
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc --target-env=vulkan1.2 -O + spirv-val --target-env vulkan1.2 (8/8 shaders PASS), same at vulkan1.3, cargo build --release (0 errors/warnings); GPU selftest/bench pending
verdict: inconclusive
---

**Evidence.** All eight modified shaders compile and validate at Vulkan 1.2 and 1.3 with zero diagnostics;
`cargo build --release` also compiles every shader via `build.rs` and is clean. LDS budget is ~39.2 KiB
(33024 B `M[128][129]` f16 + 6144 B float scratch), safely below the RDNA2 64 KiB workgroup limit.
No GPU timing or KL was collected: the coordinator owns the service and will run the oracle.

**Why it should work.** BeeLlama keeps the source tile in half precision and never rewrites it; 32 prior
iterations in our old sealer compounded f16 re-rounding on every pass. Exact mean-centered / unbiased
variance, `[1e-3,1e3]` std clamp, `[-0.3,10]` log clamp, `<=` best-iterate selection (epsilon `1e-8`) and
a final `1e-10` scale floor reproduce `kvarn.cu`. Pinning tile 0 at the head of the tail removes the
lossy quantized copy of the sink tokens; fmt 7 f16 batch cells are bit-identical to the tail source, so
spec=2 verify reads should have 0.00e0 drift. Divergence from CUDA: `roundEven` instead of `roundf`
(ties-away), per the v2 plan.

**When to apply.** KVarN pools on RDNA2 where sink-token loss and repeated half re-rounding dominate KL;
WHT on by default, with `CHERRY_KV_ROT=0` as the A/B escape hatch.

**When not to apply.** Until GPU KL / spec=2 / benchmark gates pass, do not deploy this bundle. If a
bit-parity oracle against `kvarn.cu` is added, revisit the `roundEven` vs `roundf` tie rule first.
