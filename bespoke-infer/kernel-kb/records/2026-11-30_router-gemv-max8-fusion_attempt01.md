---
task: Inkling-2 n=1 router F32 GEMV 128x2304 + exact top-8; compare K-split and one-dispatch GEMV+max8 against mmv+promoted-router
platform: gfx1030 (cherry, RX 6900 XT, RADV NAVI21)
stage: refine
state: launch-bound (128-row GEMV is above its byte floor; fusion saves a dispatch/barrier but closing-WG top-k remains serial)
action: prototyped /tmp/router_gemv_opt_fused.comp with the exact mmv F32 accumulation/reduction followed by a barrier-free count-then-exit relay and the promoted max8 selector; rechecked prior K-split prototype
compiled: yes
correct: yes
tolerance: bit-identical IDs and routing-weight bits versus mmv(F32)+promoted router; 16/16 seeds
latency_ms: final locked interleaved medians, 64 warm-up + 128 samples/arm: hot mmv+max8 8.240 us vs fused 7.040 us; cold rotating 192-copy 226 MB pool 9.320 vs 6.880 us
speedup_vs_baseline: 1.170x hot / 1.355x cold full chain; projected 48-visit saving 0.0576 / 0.1171 ms per step
verifier: glslc -O --target-env=vulkan1.3 + spirv-val; gcc -O2 /tmp/router_gemv_opt_test.c -lvulkan -lm; flock /tmp/cherry-inkling2-gpu.lock /tmp/router_gemv_opt_test all; locked /tmp/p22_router_test bench recheck
verdict: inconclusive (promising n=1 prototype; no .rs wiring or production adoption; n=2..8 not implemented)
---

## Evidence

- Fused shader compile/validation clean. Differential 16/16 seeds: exact IDs and weight bits, `rdone` returns to zero. Log: `/tmp/router_gemv_opt_bench_final.log`.
- Two fresh fused runs agreed: run 1 hot 8.400/7.160 us, cold 9.440/7.080 us; final hot 8.240/7.040 us, cold 9.320/6.880 us (baseline/fused).
- Prior K-split recheck (`/tmp/router_gemv_opt_p22_recheck.log`): hot 17.040 us baseline vs KS2 17.280 / KS4 17.240; cold 25.720 vs KS2 28.400 / KS4 23.880 with p90 33.640 us. No robust K-split win; changed reduction order is not bit-exact.
- Full-chain byte floor is 0.11176 ms/step at 507.1 GB/s. Best fused cold projection is 6.880 us x 48 = 0.33024 ms/step, so fusion improves latency but does not reach the bandwidth roof.
- `mmv_l` dispatches the tuned router GEMV; F32 uses one wave64 per each of 128 output rows (128 waves, not one wave). The bucket is not literally starved by a single 128-thread workgroup.

## Why it worked or failed

The fused kernel preserves mmv's per-lane operation order and wave reduction, so logits remain bit-identical. It removes one dispatch/barrier and uses the O(k) max8 tail. The final workgroup still performs the whole row's top-k after all GEMV workgroups publish, so a serial tail remains. The earlier dedup fusion was slower because it also serialized the worklist and used the old rank scan; removing dedup and replacing the tail changes the n=1 result.

## When to apply

Revisit as an n=1-only production candidate after adding n=2..8 support or an explicit n==1 gate, engine selftest/spec-check, and end-to-end A/B measurement. Prototype and report: `/tmp/router_gemv_opt_test.c`, `/tmp/router_gemv_opt_fused.comp`, `/tmp/router_gemv_opt_report.md`.

## When not to apply

Do not claim the 0.112 ms floor is reached. Do not deploy the current prototype for n>1: it reads one activation row and serializes one row's selection. Do not revive K-split without a bit-exact reduction and a repeatable cold-cache win.
