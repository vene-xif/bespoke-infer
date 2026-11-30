---
task: Inkling-2 MoE exact top-k tail for n=1..8 and every prefill n=1024..2048; all ne=1..128 and k=1..min(ne,16) at decode/prefill boundary shapes
platform: gfx1030 (cherry, RX 6900 XT, RADV NAVI21)
stage: refine
state: sync-bound (old O(ne^2) LDS rank scan; replacement is k subgroup rounds)
action: promoted a generalized wave64 max/ballot/min-index selector into engine/shaders/router.comp with no Rust changes; bounds-guard ne<128 and track chosen experts explicitly so -Inf ties cannot reselect an ID
compiled: yes
correct: yes
tolerance: bit-identical uint IDs and float weight bits; zero numeric tolerance
latency_ms: prior prototype tail replay 0.3632 -> 0.0812 ms per 48 visits; fair single tail 9.040 -> 2.600 us
speedup_vs_baseline: 4.476x chained 48-tail replay / 3.477x fair single tail
verifier: glslc -O --target-env=vulkan1.3 + spirv-val; gcc -O2 /tmp/router_promote_test.c -lvulkan -lm; flock /tmp/cherry-inkling2-gpu.lock /tmp/router_promote_test
verdict: adopted (production shader only; engine/service untouched)
---

## Evidence

- Locked differential: **142,784/142,784 cases passed**, zero ID or weight bit differences. Full cross product at n = 1,2,3,4,5,6,7,8,1024,2048: ne = 1..128, k = 1..min(ne,16), four seeds (77,120 cases). Every n = 1024..2048 at model ne=128: k=1..16, four seeds (65,664 cases). Logs: `/tmp/router_promote_diff.log`, `/tmp/router_promote_prefill_all_n.log`, `/tmp/router_promote_prefill_2048.log`.
- The old production shader assumes ne=128 and leaves `sel[128-ne..127]` uninitialized for smaller ne. The test-only rank-scan oracle `/tmp/router_promote_spv/router_ref.comp` explicitly bounds those lanes; at ne=128 it is the original algorithm. This tests the intended contract rather than undefined old behavior.
- Two bugs in the initial generalized candidate were caught by the exhaustive matrix: a lane whose first expert was already chosen could not ballot its second candidate; and treating selected -Inf values as the -Inf sentinel could duplicate IDs. Explicit `cand0/cand1` plus subgroupMin expert ID fix both.
- Push layout, dispatch grid `(n,1,1)`, pipeline creation, and all Rust call sites remain unchanged. `Gpu::pipe` already forces wave64 on cherry.

## Why it worked or failed

The old tail makes every expert compare against all ne experts through LDS. The replacement gives each of 64 lanes two experts, selects each rank with subgroupMax, resolves ties by subgroupMin expert ID, broadcasts the winner with ballot/shuffle, and marks it chosen. Work drops from O(ne²) comparisons to O(k) subgroup rounds. Explicit chosen flags preserve unique ranks even when every score is -Inf.

## When to apply

Use for exact top-k with ne<=128, k<=16, one wave64 workgroup per row. It is a drop-in for the existing router push/grid contract.

## When not to apply

Do not run this shader with wave32 or multiple subgroups per workgroup; its two-experts-per-lane mapping assumes exactly 64 lanes. Do not increase ne beyond 128 or k beyond 16 without resizing the mapping/shared arrays and rerunning the matrix.
