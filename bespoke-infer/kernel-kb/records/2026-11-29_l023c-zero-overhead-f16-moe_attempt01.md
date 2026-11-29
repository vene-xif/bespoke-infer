---
task: Inkling-2-Mini prefill MoE `gemm2` gate_up/down on gfx1030 (RX 6900 XT, IQ3_XXS, shipped FMT=9/RAW=1/TX=16/RM=8/RN=4/TK=16/FP16=1/MOE=1); remove the dead second barrier and fold the 1/64 and 64 scales into constants
platform: gfx1030 (RX 6900 XT, RADV/NAVI21)
stage: refine
state: unknown (no ncu/nsys profile this stage; L-023b classified the MoE prefill GEMM as compute-bound)
action: fold /64 into the IQ3 `db` for F16_MOE and drop the FMT=9 RAW store prescale, fold the *64 flush into the MoE output scale, fuse X nonfinite sanitization into the Xt16 store loop, and delete the thread-local `xcur[XS]` plus its dead barrier
compiled: yes - glslc -O --target-env=vulkan1.3 + spirv-val pass for generic and all engine specializations (generic barriers 4->3, GU RAW9 4->3, dense SPIR-V identical, mmv7 unaffected); cargo build --release clean
correct: yes - F16=0 all-position short dump bit-identical to the pre-patch binary; short vs short.ref.f32 F16=1 nonfinite 0, KL 0.003655 vs F16=0 0.003329 (delta +0.000326), top1 1.000; deep32768 stride-64 F16=1 vs F16=0 nonfinite 0, KL 0.001700, top1 0.990253; vision 6/6; full selftest 0 FAIL
tolerance: dKL_mean <= 5e-4, top1 parity >= 0.985, kl_p99 delta <= 1e-3, nonfinite == 0, toggles-off bit-identical; adoption bar >= 3 % 32k prefill speedup
latency_ms: 32k `forward --chunk 512 --last-only` engine wall with AUX_NO_REPLAY=1, 0,1,1,0 after a discarded warm-up: F16=0 54,830 / 55,050 (median 54,940), F16=1 54,360 / 54,440 (median 54,400), warm-up 54,570 excluded
speedup_vs_baseline: 1.0099x (F16=1 ~0.99 % faster than F16=0 on fresh interleaved medians) - below the 3 % gate
verifier: RADV_DEBUG=shaders CHERRY_GEMM2_F16=1 forward ref/short.tokens /dev/null --chunk 64 --last-only (ISA/LDS/barriers); kv_autoquant.score on paired short and deep32768 stride-64 dumps; selftest --filter gemm / vision and full selftest; forward deep32768.tokens /dev/null --chunk 512 --last-only with AUX_NO_REPLAY=1
verdict: rejected for speed (F16 default stays OFF, no deploy, no bundle change)

## Evidence

- **ISA:** `v_pk_fmac_f16` = 3584 (448 in each MoE gemm2 block), `v_pk_mul_f16` = 512, `ds_max_u32` = 0,
  no scratch load/store/spill (only the RADV prologue `p_init_scratch`), three NIR/ISA barriers in gemm2
  (loop top, RAW commit, store-to-math). GU shared = **20,992 B** (20.5 KiB, 3 WGs/CU = 62,976 B),
  DN = 26,112 B, dense FP32 = 16,384 B.
- **Numerics:** the scale folds are exact for the finite model range (f16->f32 is exact, multiplying by
  64 distributes over f32 additions here); clamping after the nonfinite guard is bit-equivalent to guarding
  after the clamp. Measured: F16=0 short all-181-position dump is `cmp`-identical to the pre-patch binary;
  F16=1 KL/top-1/nonfinite match the L-023b band on both short and deep corpora. Full `selftest` has 0
  FAIL lines and exits 1 only at the pre-existing extra-engine-boot VRAM exhaustion (LOG L-022).
- **Speed:** F16=1 54.40 s vs F16=0 54.94 s median at 32k (-0.98 %), far below the 3 % adoption gate;
  baseline numbers from L-023b (59.34 / 62.71 s) were treated as historical only.

## Why it worked or failed

`xcur` was written and read by the same invocation after the L-023b `Xabs` atomics were removed, so its
barrier had no producer/consumer pair; fusing the guard into the existing `Xt16` store removes four VGPRs
and one workgroup sync without changing the store order. The IQ3 scale fold is an exact reassociation for
finite inputs, and the output fold moves `RM*RN` multiplies per workgroup into one scale multiply. The
remaining bottleneck is the f16 tile round-trip and packed-FMA work, not those ALU ops or the barrier, so
the cleanup recovers most of the L-023b regression but cannot clear the 3 % bar on this card.

## When to apply

Use these folds whenever the F16_MOE tiles must stay on; they preserve the oracle and remove one barrier
plus redundant scaling. Re-measure the adoption gate on any new bundle: a <3 % win must not flip a default.

## When not to apply

Do not remove the `isnan`/`isinf` guards, the store-to-math barrier, or the `/64` on direct `dq16()`/`dq8()`
and FMT=6/7/8 stores: each is load-bearing for correctness. Do not deploy this probe or touch
`engine.rs` defaults from this attempt.
