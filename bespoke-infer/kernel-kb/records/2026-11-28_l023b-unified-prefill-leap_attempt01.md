---
task: Inkling-2-Mini prefill MoE `gemm2` gate_up/down on gfx1030 (RX 6900 XT, IQ3_XXS, TM=128/256, TN=64, TK=16, packed-f16 tiles + f16 FMA accumulator); plus DSpark `part` scratch bound at pos0=131071
platform: gfx1030 (RX 6900 XT, RADV/NAVI21)
stage: refine
state: compute-bound (MoE prefill GEMM); the f16 tile path is now numerically correct but slower than the FP32 tile path on this card
action: add one workgroup-uniform barrier between the xcur sanitization pass and the Xt16 store, shrink/guard the dead FP32 Wt/Xt tiles under F16_MOE, restore the NaN-hit f16 accumulator by a uniform 1/64 weight scale with ×64 flush and ±64 activation clamp, and size DSpark `part` to 513 chunks; WTf/constant_id 12 fast decode was implemented, verified incorrect, and deleted
compiled: yes - glslc -O --target-env=vulkan1.3 + spirv-val pass for every specialization used; mmv7 SPIR-V byte-identical to pre-change; release build clean
correct: yes for the retained F16=1 tile path against short.ref.f32 (nonfinite 0, KL 0.003655 vs FP32 arm 0.003329, delta KL +0.000326, top-1 1.000) and deep32768 stride-64 paired dumps (nonfinite 0, KL 0.0017 vs F16=0, top-1 0.990); NO for the WTf fast decode (KL 14.5, top-1 0.016) - that path was deleted
tolerance: dKL_mean <= 5e-4 vs short.ref.f32, top1 >= 0.985, kl_p99 delta <= 1e-3, nonfinite == 0; toggles-off dump bit-identical to the pre-L-023b binary
latency_ms: 32k `forward --chunk 512 --last-only` engine wall medians: F16=0 59,340 ms (59,180 / 59,490), F16=1 62,710 ms (62,710 / 62,690 / 62,940), SWIZZLE=4 62,770 ms, SWIZZLE=8 64,030 ms
speedup_vs_baseline: 0.947x (i.e. +5.7 % regression) for F16=1 at 32k; SWIZZLE 4/8 give 0 / -2.1 % vs F16=1 s=1 - no adoption bar met
verifier: RADV_DEBUG=shaders forward ref/short.tokens --chunk 64 --last-only (ISA + shared bytes); kv_autoquant.score vs /mnt/dura/models/inkling2/ref/short.ref.f32 and paired deep32768 stride-64 dumps; selftest, selftest --filter vision; forward deep32768.tokens /dev/null --chunk 512 --last-only with AUX_NO_REPLAY=1, alternating 0,1,1,0 then swizzle 1,4,8,1; arithmetic proof of ceil((131071+8)/256)=513 and part[-1]=12,804,479
verdict: rejected for speed (F16 default stays OFF); adopted as a correctness fix for the DSpark 513-chunk `part` bound; WTf rejected and deleted
---

## Evidence

- **ISA (final retained path):** `v_pk_fmac_f16` = 3584, `v_pk_mul_f16` = 512, `ds_max_u32` = 0 (the Xabs atomics were removed), 0 `scratch_load/store_rt0`, shared GU = **20,992 B** (20.5 KiB, ≤ 24 KiB; ≤ 23,344 B blueprint budget), DN = 26,112 B, dense FP32 = 16,384 B. The earlier WTF=1 build raised GU to 23,312 B but was numerically invalid.
- **Numerics:** with unscaled f16 tiles the original L-020a5b arm is NaN from position 0; clamping W/X to ±1 or ±8 is finite but KL 6–9; the correct fix is a **uniform** weightscale (`Wt16 = f16(w/64)`, flush `acc += acc16*64`) plus `clamp(x, ±64)` and nonfinite sanitization in `xcur`. Short vs `short.ref.f32`: F16=0 KL 0.003329 / top-1 0.983425; F16=1 KL 0.003655 / top-1 1.000 / nonfinite 0. Deep32768 stride 64, F16=1 vs F16=0: KL 0.0017, top-1 0.990253, nonfinite 0. `selftest` 0 FAIL (exit 1 only at the pre-existing final extra-engine-boot VRAM exhaustion, LOG L-022); vision 6/6; toggles-off short dump `cmp`-identical to the pre-L-023b binary (031f512 build).
- **Speed:** 32k prefill F16=1 is 59.3 → 62.7 s (+5.7 %, n=2/3 alternating, warm-up discarded); the added barrier plus f16 tile traffic erase the L-020a5b speed win. Dense `SWIZZLE=4` 62.77 s and `=8` 64.03 s show no ≥3 % win; defaults unchanged. No `amdgpu` timeout/reset observed.
- **WTf fast decode:** implemented `WTf`/`WSm` tables at constant_id 12, then corrected the plan's grid-index expression (`p>>1` selects the grid index, `p&1` the half). The arm still produced KL 14.5 / top-1 0.016 on short, so the whole constant path was deleted rather than shipped. The plan's `WTf[2*gi + (p&1)]` expression with `gi = (q >> 8*(p&1))` pairs bytes from two different grid words; the corrected version did not recover correctness, so the mechanism remains unresolved.
- **GPUVM:** `ceil((131071+8)/256) == 513`; `part` = 51,217,920 B, last legal float 12,804,479 equals the `c=512` workgroup's last write and `dspark_merge`'s last read. `spec-check` at pos0≈131065 could not be reached: the CLI enforces `prompt+steps+16 <= draft_ctx`, so with a 131072-position drafter the largest legal prompt is 131048. Arithmetic and the source-level bound are the evidence; no fault was observed in any 131k run.

## Why it worked or failed

The L-020a5b NaNs were not solely a missing store→math barrier: the per-token `Xabs` prescale remained fragile (raw float-bit atomics, floor/nonfinite paths) and the f16 accumulator still overflowed on decoded weights. A uniform 1/64 weight scale keeps every packed product inside f16 range while ×64 in the f32 flush restores the exact GEMM scale; `xcur` sanitization prevents nonfinite activations from entering LDS. The extra barrier is retained as a workgroup-uniform guard before `Xt16`. The speed regression is the cost of the f16 tile round-trip plus the extra barrier at 256 threads/CU; RDNA2's packed-FMA rate does not pay for it on this bundle. WTf failed because the dequant table mapping to the two-byte-pair grid words never reproduced the FP32 dequant stream even after the index fix; no time was spent on a third mapping.

## When to apply

Use the uniform-weightscale f16 MoE tile path only if a suite shows ≥3 % deep prefill win and KL/top-1 pass on the actual bundle; `CHERRY_GEMM2_F16=1` is the probe, defaults stay OFF. Keep the 513-chunk `part` sizing for any dctx = 131072 bundle: the pos0+8 tail chunk is live and must be allocated.

## When not to apply

Do not reintroduce the per-token `Xabs` prescale/atomics or the WTf table from this record: both were measured wrong (NaN / KL 14.5) on gfx1030. Do not flip F16 or SWIZZLE defaults from this attempt: the 32k regression is +5.7 % and no swizzle beat s=1 by 3 %. Do not use this f16 path on dense/vision GEMMs (F16_MOE-gated; dense stays bit-identical FP32).
