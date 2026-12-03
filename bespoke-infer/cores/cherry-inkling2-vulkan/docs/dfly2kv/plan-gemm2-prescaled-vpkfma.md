# Ready-to-execute blueprint: prescaled f16 MoE tile in `gemm2.comp`

## Target
`bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/gemm2.comp`, MoE-only `F16_MOE` path only. No dense/attn path changes. No extra barriers.

## Design
1. Add shared tile-max scratch:
   - `shared uint Xabs[F16_MOE ? TN : 1u];`
   - `TN` tokens, one atomic uint per token, holding `floatBitsToUint(max_abs(Xt token over whole K tile))`.
2. Reset before the existing iteration barrier:
   - `if (F16_MOE) for (i=t; i<TN; i+=256u) Xabs[i]=0u;`
   - immediately followed by the existing `barrier();` at the top of the K loop.
3. During the existing cooperative X store loop, update per-token maxima:
   - for each `s`, `v=xpre[s]`, `tok=idx%TN`, if `xok[s]`, `atomicMax(Xabs[tok], floatBitsToUint(abs(v.x/y/z/w)))`.
   - save `xcur[s]=v` before prefetching the next tile into `xpre[s]`.
4. After the existing final `barrier();`, store the f16 tile scaled:
   - for each `s`, `tok`, `kq`, `xs=max(uintBitsToFloat(Xabs[tok]),1e-6f)/64.0f`;
   - `Xt16[4*kq][tok>>2][tok&3]=float16_t(xcur[s].component / xs)`.
   - This guarantees `|Xt16| <= 64`.
5. In the TK flush, rescale once per token:
   - precompute `xsc[RN]` from `Xabs` for the thread's RN tokens;
   - `acc[i][j] += (float(acc16[i][j].x)+float(acc16[i][j].y)) * xsc[j];`

## Wt check
- `Wt` values are block-scaled quantized weights (`Q8_0`: `d*int8`, `Q6_K`: `d*sc*q`, `IQ3_XXS`: `db*grid`).
- Expected `|Wt| < 8` in practice; even a conservative `|Wt| < 64` keeps `64*|Wt|*16 < 65504`.
- Therefore no `w_sc` is needed. Add a debug-only max-`|Wt16|` assertion; if any model violates `<32`, switch to per-row `w_sc[TM]`.

## Overhead
- LDS: `TN*4` bytes (<=1 KiB).
- Registers: `XS` vec4 (`xcur`) plus `RN` floats (`xsc`).
- ALU: 8 atomic-max updates, 8 divisions in the second pass, 64 conversions in flush; target `<1%` vs FP32 tile.

## Exact gates
- Shader compile for `F16_MOE=1`, `TK=16/32`, `RN=4/8`, `TX=8/16`, `RAW=0/1`, `FMT=9`.
- `selftest`: `nonfinite == 0` on small/random inputs.
- `short` KL: `nonfinite == 0` and KL within tolerance vs FP32 reference.
- `deep32768` KL: `nonfinite == 0`.
- Prefill A/B at 32k and 131k: no NaNs and throughput not below L-020a5b baseline.
- ISA gate: generated code still contains `v_pk_fmac_f16`.

## 5-line summary
Per-token max-abs is atomically reduced into `Xabs` during the existing X store, then used after the existing barrier to write `Xt16` as `x / (max_abs/64)`, guaranteeing `|Xt16| <= 64`. The TK flush multiplies each token's accumulated f16 sum by that token's scale. No `w_sc` is needed because quantized `Wt` magnitudes stay far below 64. This adds one shared uint per token and one extra pass over the already-loaded X tile, with no new barriers. It makes `v_pk_fmac_f16` overflow-free while preserving the L-020a5b speedup.