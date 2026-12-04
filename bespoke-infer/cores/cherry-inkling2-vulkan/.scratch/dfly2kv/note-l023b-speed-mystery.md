# L-020a5b (48.12 s) vs L-023b (62.71 s): where the 14.6 s went

Read-only analysis of `fa6f50c4592c8f6dfc3ea165048acbfbdeb4904b` (L-020a5b) and
`7331ea79a3a17ea231409d27a5fdfb1869ccd2fc` (L-023b) plus the intermediate commits
`adb15b8`, `7d26bbe`, `5ab9832`, `cc62b186`. No GPU, no cargo, no repo writes.

## Bottom line

- `62.71 - 48.12 = 14.59 s`. Only **0.80 s** of that is common-mode drift (F16=0: 58.54 s →
  59.34 s); the other **13.79 s is F16-path-specific** (L-020a5b win −10.42 s → L-023b loss
  +3.37 s, relative to each commit's own FP32 arm).
- The gap is **not** explained by `--chunk` (both G4 runs used `--chunk 512 --last-only`), **not**
  by LDS/occupancy (the "20.5 KiB" is a MoE gate_up spec; the L-020a5b "17,920 B" is a
  *different, dense* specialization), **not** by the deleted WTf/Xabs paths (final ISA
  `ds_max_u32 = 0`), and **not** by SWIZZLE (`gemm2_swizzle(true) == 1`).
- The F16-specific cost is the **correctness scaffolding** introduced in `cc62b18` and retained
  by `7331ea79`: a second barrier per `k0` step, per-`k0` nonfinite sanitization, `clamp(±64)`,
  `Wt16 = f16(w/64)`, and `acc += f16acc*64`. All land in the inner K loop. `v_pk_fmac_f16`
  (3584) and `v_pk_mul_f16` (512) are **identical** in both ISA gates; the extra work is scalar
  f32 ALU + one barrier, not a change in packed-FMA throughput.
- **No: a zero-overhead scaling fix cannot recover the full −17.8 %.** The two power-of-two
  multiplies *can* be made free (fold 1/64 into the dequant scale constant, ×64 into the
  once-per-workgroup expert `sc`). But clamp + NaN guard + the redundant barrier are separate,
  and the authoritative safe measurements are 55.69 s (−4.4 %, L-020a5 f16 staging, n=6) and
  62.71 s (+5.7 %, L-023b, n=3). The 48.12 s point is a single pair with NaN logits and is not a
  valid adoption baseline. A plausible best case is approaching the *safe* staging-only number,
  which still fails the owner's ≥10 % bar; any stronger claim needs an A/B measurement.

## 1. Exact arithmetic of the gap

| Quantity | L-020a5b | L-023b | Delta |
| --- | ---: | ---: | ---: |
| G4 F16=0, 32k, `--chunk 512 --last-only` | 58.54 s | 59.34 s (median 59.18/59.49) | +0.80 s |
| G4 F16=1 | 48.12 s | 62.71 s (median 62.71/62.69/62.94) | **+14.59 s** |
| F16 effect vs own FP32 arm | −10.42 s (−17.8 %) | +3.37 s (+5.7 %) | — |
| F16-specific regression | — | — | **13.79 s** |

Sources: `engine/LOG.md` L-020a5b G4 table (fa6f50c) and L-023b G4 gate table (7331ea79);
kernel-kb record `2026-11-28_l023b-unified-prefill-leap_attempt01.md` (`latency_ms:` field).

The 0.80 s common-mode drift is consistent with the non-F16 changes between the commits:
default QSA + host-RAM KV + p0 recipe + Intuit DSpark (`adb15b8`), QSA short-chain bypass
(`1ae8605`), QSA pos≥2052 NaN fix (`ee62cf1`), L-022 deep prefill/attn_pf split (`7d26bbe`),
dense spec==2 fast path (`30c7bb6`), and DSpark `part` 513 chunks (`cc62b18`). L-022 explicitly
re-measured 32k forward at 54.28 → 54.11 s, bit-identical: this drift is small and shared.

## 2. What actually changed in the F16 shader (provenance matters)

| Change | Introduced | Present in final 7331ea79? |
| --- | --- | --- |
| `F16_MOE` gate, `f16vec2 acc16[RM][RN]`, packed `fma`, flush per `k0` | fa6f50c | yes |
| FP32 `Wt`/`Xt` still written alongside f16 tiles in F16 mode | fa6f50c | **no** — guarded `!F16_MOE` in cc62b18 (removes 16+4 FP32 LDS stores/thread/step; a *speed help*) |
| `xcur[XS]` nonfinite sanitization (`isnan`+`isinf` per component) | cc62b18 | yes |
| **second** `barrier()` after xcur, before `Xt16` store | cc62b18 | yes |
| `clamp(xcur, ±64)` before `float16_t()` | cc62b18 | yes |
| `Xabs[TN]` + 4 `atomicMax(floatBitsToUint(abs(x)))`/value + per-token `xs` prescale | cc62b18 | **no** — deleted in 7331ea79 (`ds_max_u32 = 0`) |
| `WTf`/`WSm` table + constant_id 12 fast decode | cc62b18 | **no** — deleted in 7331ea79 (KL 14.5, top1 0.016) |
| `Wt16 = f16(w * 1/64)`; flush `acc += f16acc * 64` | 7331ea79 | yes |
| dead FP32 tile arrays shrunk to `[1][1]` under `F16_MOE` | cc62b18 | yes |
| `SWIZZLE` (id 11) | 5ab9832 | yes, but `gemm2_swizzle(true) == 1` → no-op on MoE |

So the final F16 arm has **more** scalar work than fa6f50c but **less** LDS store traffic than
fa6f50c. The regression is therefore in added ALU/barrier, not in tile volume.

## 3. Ruled out causes

### `--chunk 512 vs 1024` — not a factor

Both G4 measurements use `forward deep32768.tokens /dev/null --chunk 512 --last-only`
with `AUX_NO_REPLAY=1`. L-022's 1024→512 change is in `serve.rs` (`DEEP_PF_FROM`,
`DEEP_PF_CHUNK`, applied to the live HTTP worker only) and its own offline 32k forward was
bit-identical at 54.28 → 54.11 s. Both arms process the same 32,800-token corpus in the same
64 chunks. 0 s of the gap.

### 20.5 KiB LDS / occupancy — miscompared numbers

Exact specialization arithmetic (TX=16, RN=TN·TX/256=4, RM=8, TK=16, FMT=9, RAW=1, TM=128,
TN=64; SBB=98 → RWW=((98+2+3)/4)|1 = 25):

```
Wt16        = 16 * (128/4) * 8  =  4096 B
Xt16        = 16 * ( 64/4) * 8  =  2048 B
WT          = (256 + 128) * 4   =  1536 B
RW          = 128 * 25 * 4      = 12800 B
RMIS        = 128 * 4           =   512 B
                        total   = 20992 B  <-- L-023b "shared GU 20,992 B"
```

L-020a5b's "shared 17,920 B" is the **dense** spec: `[fmt, 0, 16, 8, 16, …]` → TM=128,
TN=128, `Wt = 16*32*16 = 8192`, `Xt = 8192`, `WT = 1536` → 17,920 B exactly. It is not the
MoE gate_up shader. At 64 KiB LDS/CU, 20,992 B still fits 3 workgroups/CU (62,976 B), so the
reported LDS number is not evidence of an occupancy drop. Registers: 0 spills in both gates;
`xcur[XS]` adds only `XS=1` vec4 (4 VGPR) for GU and DN (XV = TN·TK/4 = 256). No measured VGPR
count exists in either record, so "occupancy/VGPR" remains an **unmeasured hypothesis**, not a
demonstrated cause.

### WTf / Xabs / SWIZZLE — not in the timed binary

`WTf`/`WSm`/constant_id 12 and `Xabs` atomics were added in `cc62b18` but deleted in
`7331ea79`. The final ISA gate reports `ds_max_u32 = 0`, so Xabs costs 0 in the timed arm.
`gemm2_swizzle(true)` returns 1 unconditionally, so SWIZZLE 4/8 (62.77/64.03 s) never touched
the MoE F16 GEMM; those numbers only confirm no dense-side win.

## 4. Where the 13.79 s plausibly comes from (per-step instruction inventory)

Geometry for the dominant gate_up item (TX=16, RN=4, RM=8, TK=16, TM=128, TN=64, XS=1):
per `k0` step each thread executes 8 `kp` iterations × (8×4 = 32 packed FMAs) = **256
`v_pk_fmac_f16`**, plus:

| Extra in 7331ea79 vs fa6f50c | Approx. scalar ops/thread/`k0` step |
| --- | ---: |
| `w[j] * (1/64)` at 3 dequant store sites (128 q-items over 256 threads × 16 weights) | +8 avg (`v_mul_f32`) |
| `xcur`: `isnan`+`isinf`+select on 4 components | +~20 |
| `clamp(v, ±64)` on 4 components | +8 (`v_max`/`v_min_f32`) |
| `flush * 64.0f` on 32 acc16 pairs | +32 (`v_mul_f32`) |
| second `barrier()` per `k0` step | 1 workgroup sync |
| `xcur[1]` register footprint | +4 VGPR |
| **removed**: FP32 `Wt`/`Xt` stores | −16 (half the threads) −4 (all threads) LDS stores |

The down item (TX=32, RN=8, RM=8) doubles the flush mults to 64 and has 512 packed FMAs per
step. So the added scalar work is roughly 25–50 % of the packed-FMA issue count (packed f16 FMA
is ~2× f32 FMA rate on gfx1030), on top of one extra full-workgroup barrier per K step. This is
the right order of magnitude for 13.79 s if the two MoE GEMMs are ~half of the 32k wall. It is
**not an exact decomposition**: neither record saved per-kernel `AUX_PROF` timings or scalar
ISA deltas, only `v_pk_fmac_f16`/`v_pk_mul_f16`/spill counts. Claiming a precise per-cause split
(how many seconds the barrier alone costs) is not supported by the repo evidence.

Corroboration from the record itself: `kernel-kb/records/2026-11-28_l023b-…md`, "Why it worked
or failed": "The speed regression is the cost of the f16 tile round-trip plus the extra barrier
at 256 threads/CU; RDNA2's packed-FMA rate does not pay for it on this card."

### Independent confound: NaN logits change the routing cache [INFERENCE]

`router.comp` computes `pv = sigmoid(logit)`, `sv = pv + bias`, and forces
`sel[e] = isnan(sv) ? -3e38 : sv`. For all-NaN logits every expert ties at −3e38, so the
deterministic `(value, index)` rank selects **experts 0..k−1 for every token**. `moe_route.comp`
then emits roughly the same number of work items (sum ⌈cnt_e/64⌉ ≈ pairs/64), so the FMA count is
unchanged — but only k experts' weight rows are touched instead of all experts'. The weight
working set shrinks by ~n_exp/k, improving L2 residency. This can inflate the 48.12 s win, and
it cannot appear in the numerically valid arm. Not instrumented; treat as a candidate confound,
not an established cause.

## 5. Can a zero-overhead scaling fix recover −17.8 % with 0 nonfinite?

### The scaling itself can be made essentially free

1. **1/64 on weights**: `dq16r()` (RAW path, FMT=9) already computes
   `float db = d * (0.5 + float(aux >> 28)) * 0.5;` and `dq16()` does the same with 0.25.
   Change that compile-time power-of-two constant to `* (0.5/64)` / `* (0.25/64)`; the
   multiply already exists, so `float16_t(w[j] * (1.0f/64.0f))` becomes `float16_t(w[j])`
   with **no new instruction** and bit-identical f16 inputs to L-023b. FMT 10/11 would need
   their `d` scaled once per block (one op per 16 weights, not fully free), but the shipped
   MoE experts are FMT=9 IQ3_XXS.
2. **×64 on the result**: `float sc = F32(p.scale).v[e];` is computed once per workgroup
   outside the K loop. Change it to `sc = F32(p.scale).v[e] * (F16_MOE ? 64.0f : 1.0f)` (one
   f32 multiply per workgroup, or fold into the scale tensor host-side). Then the flush returns
   to L-020a5b's `acc[i][j] += float(acc16.x) + float(acc16.y)` — removes 32 (GU) / 64 (DN)
   f32 multiplies per thread per `k0` step.
3. **The extra barrier is dead once Xabs is gone**: `xcur[s]` is derived from thread-local
   `xpre[s]`; no cross-thread dependency exists between the xcur pass and the `Xt16` stores,
   and no consumer reads `Xt16` before the *existing* end-of-`k0` barrier. Deleting the
   cc62b18 barrier restores L-020a5b's barrier count with no numerical change [INFERENCE from
   the dependency graph; the L-023b record kept it defensively but gives no mechanism].
4. **Cheaper sanitization (not free)**: `clamp(v, ±64)` saturates ±Inf, so `isinf` is redundant;
   `v == v ? clamp(v, -64, 64) : 0` replaces `isnan`+`isinf`+2 selects with one compare+select
   per component. Keep the NaN guard and the ±64 clamp — removing them was measured at KL
   6–9 / NaN.

After 1–3, the remaining F16-specific overhead vs fa6f50c is clamp + NaN guard + `xcur`
registers, while the dead FP32 tile stores stay removed. Numerics remain those of L-023b
(short KL 0.003655, top1 1.000, 0 nonfinite; deep32768 KL 0.0017, top1 0.990253).

### Why full recovery is not credible

- The only packed-f16 *safe* wall numbers on this bundle are L-020a5 staging-only **55.69 s**
  (−4.4 %, n=6/spread ≤2.5 s, but it fails the attn_pf CPU-mirror band) and L-023b **62.71 s**
  (+5.7 %). There is no safe measurement anywhere near 48.12 s.
- 48.12 s is **one pair**, all logits NaN (nonfinite 181/4100, top1 0.000), with a likely
  routing/weight-residency confound. It is not an oracle-valid baseline.
- L-020a5b itself notes the 131k win was −13.9 % (338.53 → 291.33 s) with the same broken
  oracle; the safe L-023b 32k speed gate fails, and SWIZZLE 4/8 fail too. The owner's bar was
  ≥3 % speed *and* KL/top1/nonfinite gates; current safe F16 fails speed.
- Therefore: foldable scaling + barrier deletion is worth one A/B (it may recover a meaningful
  fraction of 13.79 s), but **"full −17.8 % with 0 nonfinite" is not achievable by scaling alone**
  and cannot be asserted without measuring. If the goal is a ≥10 % deep-prefill leap, the
  remaining levers are outside this shader diff (different ACO-recognized packed-dot pattern,
  or an ISA path that avoids the per-`k0` X staging entirely), not a rearrangement of the 1/64.

### Minimum decisive follow-up (needs GPU; deliberately not run here)

1. Apply steps 1–3; gate: toggles-off short dump `cmp` bit-identical; F16=1 short + deep32768
   KL/top1/nonfinite unchanged (KL ≤ 0.0037, top1 ≥ 1.0 short, nonfinite 0).
2. `RADV_DEBUG=shaders` ISA diff: `v_pk_fmac_f16` must stay 3584; `v_pk_mul_f32`,
   `v_cmp*`/`v_cndmask`, and `s_barrier` counts should drop.
3. 32k `forward --chunk 512 --last-only`, `AUX_NO_REPLAY=1`, alternating 0,1,1,0 ×3,
   warm-up discarded; plus `AUX_PROF=1` per-kernel `gemm_gate_up`/`gemm_down` ms to finally
   attribute the 13.79 s. Compare against 59.34 (FP32) and 62.71 (current F16).
