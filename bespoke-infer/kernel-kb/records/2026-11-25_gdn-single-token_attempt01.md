---
task: SenseNova-Loop GDN attention half, batch-1 decode, layers 0..2 — RMSNorm [4096], QKV/z/beta/alpha projections (K 4096), depthwise conv1d(4) over 8192 channels, scalar-gate delta-rule state 32×128×128 f32, gated RMSNorm + 4096×4096 output projection and residual
platform: gfx803
stage: draft
state: unknown (correctness bring-up on the fork's activation dumps; no timing or profiler counters collected)
action: added five f32 wave64 shaders (gdn_norm, gdn_conv, gdn_gates, gdn_step, gdn_add) and a layer-check harness that steps one token at a time against the fork's dumps
compiled: yes
correct: yes
tolerance: relative L2 ||ours-ref||/||ref|| <= 5e-3 for every tensor at every position; non-finite values count as failure
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: `layer-check --device 06:00.0 --model ~/sensenova/models/SenseNova-Loop-9B-8GB-v3.gguf --refs ~/sensenova/refs/gdn --layers 0,1,2 --part gdn` on AUX1 card A
verdict: adopted
---

## Evidence
Clean `cargo build --release -p aux-sensenova-vulkan` (no warnings). On AUX1 card A (RX 580, RADV POLARIS10,
06:00.0), all 24 compared tensors PASS at all 24 positions of layers 0, 1 and 2; worst relative L2 over the
whole run is 1.08e-5 (`final_output`), and `attn_residual` is 2.14e-6. The reference is the fork's per-token f32
activation dump, not an internal recomputation. State dumps are whole-tensor: `state_predelta` is the zeroed input
state and `new_state` / `conv_state_last` are the state after token 23; the report says which.

## Why it worked or failed
The fork's fused GDN uses scalar decay `exp(gate[v_head])` with a transposed state `S[i][j] = state[j*128+i]`;
32 value heads map to 16 key heads modulo 16, so no repeat is needed. Its `build_gdn_l2_norm(eps/N)` followed by
`1/sqrt(N)` is `x/sqrt(sum(x^2)+eps)` — using `eps*N` there was the first real divergence (2e-2 on low-norm
heads). The gated norm's `norm-#2` callback fires before the weight multiply, and `ssm_norm.weight` is per-head
[128], not [4096]; indexing it with the head offset read out of bounds and produced NaNs that the first version of
the comparator silently passed. The comparator now marks any non-finite value as a failure.

## When to apply
Correctness oracle for a single-token GDN attention sublayer on gfx803; the shaders are f32/wave64 and reuse the
existing Q8_0 mat-vec and GDN state pools.

## When not to apply
Prefill, batching, mHC/loop layers 4..55, FFN, or performance claims: none of those paths are built, and latency
was not measured. Do not reuse the check harness as a runtime inference path.

## Gotcha: host-coherent GTT scratch is not a safe GPU→GPU hand-off on gfx803

The first passing version put every intermediate in `Place::Host` (GTT: `HOST_VISIBLE|HOST_COHERENT` system RAM).
Repeated runs were flaky: 2/4 and 5/8 runs failed, randomly in layer/position, with `final_output` always the first
divergence and `attn_output` always correct. The failure was numeric, not NaN. The `gdn_norm` shader writes
`final_out` and the next `mmv6` dispatch reads it; a full `SHADER_WRITE → SHADER_READ` barrier was already present
after every dispatch, and `RADV_DEBUG=syncshaders` did not fix it (it made failures more frequent). Host readback
after the fence was always correct, so only the GPU→GPU hand-off was stale. Allocating the intermediates in
`Place::Device` (`DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT` VRAM, the W4 mat-vec selftest's memory type) made 20/20
fresh runs and 5/5 `syncshaders` runs pass, worst rel_l2 3.081e-6. The comparator also now counts non-finite values
on either side as failures: `NaN > tolerance` is false and had previously scored NaNs as PASS.

Do not retry GTT scratch for a chain of GPU dispatches on gfx803 just because a Vulkan memory barrier is present;
use device-local memory for intermediates and copy to a host buffer only for readback. This is not evidence of a
missing LDS barrier: with WGS 64, `wg_sum` uses the single-subgroup `subgroupAdd` path and never touches its shared
array here.
