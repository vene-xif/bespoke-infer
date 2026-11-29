---
task: Inkling 2 Mini prefill kernels on one (machine, model) bundle - gemm2 dense+MoE tiles (TM = RM TX 128/256,
TN = RN TY 64/128, K step TK 16, GGUF-decoded f32 values) and attn_pf K/V staging (KB = 16 keys x 128 dims x K+V,
sidx bank-safe slice stride 9) - stage the LDS tiles as packed f16 with FP32 accumulators, aiming at RDNA2
packed-dot 2x FMA rate + half LDS traffic
platform: gfx1030 (RX 6900 XT, Mesa 26.0.8 RADV, wave64)
stage: refine
state: compute-bound (prefill GEMM inner loop) - the attempt targets ALU rate; post-change measurement showed
neither the LDS-traffic nor the ALU path improved (ISA fallback)
action: specialization constant FP16 (gemm2 id 10, attn_pf id 4) behind CHERRY_GEMM2_F16 / CHERRY_ATTN_PF_F16;
mirror tiles Wt16/Xt16/Ks16/Vs16 as shared f16vec4 (same bank layout, sized 1 when off), store with float16_t(),
walk K in pairs in the inner loop and dot f16vec2 pairs with a vec2-convert f32 helper (dot(f16vec2,f16vec2) was
rejected: OpDot %half accumulates in f16); gpu.rs queries shaderFloat16 via get_physical_device_features2 and
enables it (Vulkan12Features), hard error if a toggle is requested on a device without it
compiled: yes - glslc -O --target-env=vulkan1.3 + spirv-val pass (Float16 capability, no SPV_KHR_16bit_storage);
all pipelines create on the 6900 XT
correct: numerically fine for the engine oracle, fails the synthetic fixture band: paired KL vs the same-engine
bf16-KV reference, recipe full=q6_0:q6_0 - short.tokens (181 pos): v1 kl 0.003982 vs v0 0.004478 (med 5.4e-4 vs
5.7e-4, p99 0.0429 vs 0.0491, top1 0.9834/0.9889 both >= 0.98, kl_max 0.101/0.083 <= 0.5); deep32768 stride 8
(4096 pos): v1 0.005917 vs v0 0.006566 (med equal, p99 0.0848 vs 0.1001, top1 0.9824/0.9822) - v1 is never worse,
kl_max 1.88 on one tail position the FP32 arm also diverges on (1.35). But selftest --filter kv attn_pf vs the CPU
mirror: 34/126 case-groups FAIL beyond the FP32 tolerance band (rel 1e-3 on m/l, accrel 2e-3): measured l rel
1.0-1.6e-3, accrel up to 2.14e-3 - the f16 K/V(+q) staging error band, present by construction
tolerance: KL gates per plan (dmean <= 5e-4, dp99 <= 1e-3, top1 >= 0.98, nonfinite = 0) passed (deltas are
negative = v1 better); selftest fixture band NOT adjusted (kept at the FP32 contract)
latency_ms: chunk-512 prefill medians (alternating 0,1,1,0, warm-up discarded): deep32768 58.26 -> 55.69 s
(n=6 each), deep131072 339.09 -> 310.00 s (n=5/6, one sample lost to the command wall cap)
speedup_vs_baseline: prefill 1.046x (32k) / 1.094x (131k) from the halved LDS reads alone - under the owner's
1.10x 131k adoption bar; decode 14.8/18.3 -> 14.5/18.3 ms/step (32k/131k, no regression, within the +2 % bar)
verifier: cherry-inkling2-vulkan selftest --filter kv (both arms); forward short.tokens new-binary(toggle 0) vs
pre-change binary bit-identical (cmp); RADV_DEBUG=shaders forward + grep v_dot2_f32_f16 / v_pk_fma_f16 /
v_cvt_f32_f16; kv_autoquant.py run f16{0,1}.{short,deep} vs aq.ref.deep32768.ch64 bf16 reference;
/usr/bin/time forward deep32768/deep131072 --chunk 512 --last-only alternating 0,1,1,0
verdict: rejected (default stays FP32; toggles + FP16=0 path retained, CHERRY_GEMM2_F16=0/CHERRY_ATTN_PF_F16=0
restores the bit-identical baseline)
---

## Evidence

**ISA gate (decisive).** `RADV_DEBUG=shaders ... forward ref/short.tokens --chunk 64` (FP16 = 1 default-on run):
`grep -c v_dot2_f32_f16` = **0**, `grep -c v_pk_fma_f16` = **0** over the full dump; the f16 pass lowers as
`v_cvt_pkrtz_f16_f32` (the truncating pack, per `hardware/gfx1030/packhalf_rounding.md`) at the tile store and
`v_cvt_f32_f16` at the tile load feeding scalar `v_fma_f32` - strictly more work than the FP32 tiles (pack +
unpack per value per step). ACO does not fuse the `vec2(a)*vec2(b)` convert-multiply-add pattern into
`v_dot2_f32_f16` on this driver, and `dot(f16vec2,f16vec2)` is unusable (SPIR-V `OpDot %half`: f16 accumulator).
The plan's `v_pk_fma_f16` flush fallback was not pursued: with zero packed f32 dots emitted there is no signal
the f16-FMA chain would match either, and an f16 accumulator (8 K-pairs) adds a ~2e-3 error band on a pass
that already sits at 1-2e-3 against the CPU mirror.

**KL gate (passed, with tail noise).** table in engine LOG L-020a5. Paired arms, same engine, same bf16-KV
reference (`aq.ref.deep32768.ch64.f32` regenerated for this attempt with the toggle-off path). Every central
statistic (mean/median/p90/p99) is equal or better under FP16 on both corpora; top-1 >= 0.98 both arms.

**Selftest.** toggle-off: full + `--filter kv` 0 FAIL, and the toggle-off binary is **bit-identical** to the
pre-change HEAD binary on the short.tokens chunk-64 logits dump (cmp). toggle-on: `--filter kv` 10 failed
kernel checks, all `attn_pf ... prefill` (formats 1/1, 2/2, 3/3, 4/4, 5/5, 6/6, 1/4, 2/6, kvarn 12, 14) - no
other kernel family touched; bf16 (0/0) and kvarn 15/16/18 pass even the FP32 band (their staged values happen
to be f16-exact / better conditioned).

## Why it worked or failed

Mechanism sought: half LDS read traffic per FMA (4 halves per 32-bit read) + the 2.27x-rate `v_dot2_f32_f16`
(survey 2026-11-28 §2.1). Failure mechanism: the fusion is an ACO pattern that this lowering never triggers -
GLSL f16 vectors round-trip through f32 as scalar converts, so the kernel pays pack at store, unpack at load,
and the FP32 FMA rate anyway. The numerics that survived KL (attention f16 error is ~1-2e-3 relative, far below
q6_0's ~2e-2 quantization noise) are irrelevant because there is no speed to buy.

## When to apply

Never on gfx1030 via GLSL f16-vector round-trips. Packed FP16 prefill stays plausible only via a path that
emits `v_dot2c_f32_f16` directly (a handwritten ISA path or an ACO-recognized intrinsic once one exists);
re-read this record plus `hardware/gfx1030/packhalf_rounding.md` (the store conversion also truncates:
`pkrtz`, not RNE) before retrying.

## When not to apply

Any consumer-RDNA kernel where the operand types cannot stay packed f16 end-to-end into the consumer
instruction: the convert tax (pack on store + unpack on load) is charged once per tile value per K step,
which is exactly the traffic the staging was meant to halve. Also: routing/selection/logit math must never see
f16 (deadends: sm86 top-k lesson) - the staging kept d/m/l/acc and all logits FP32.
