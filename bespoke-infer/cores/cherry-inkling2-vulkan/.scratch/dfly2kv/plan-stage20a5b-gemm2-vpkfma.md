# L-020a5b: `v_pk_fma_f16` in `gemm2.comp` only (gfx1030, ready to execute)

Prep was strictly read-only: no GPU use, no `cargo`, no `git`, no repo edits. Only
`gemm2.comp`, the ACO probe note, the L-020a5 record/LOG, call sites, harness CLIs and
the existence of token files/binary were inspected. This plan is the only file written.

## 0. Verified starting state (current HEAD, `eb6e5ea` + later stages)

- `engine/shaders/gemm2.comp` (310 lines) already has specialization id 10 `FP16`
  (`shared f16vec4 Wt16/Xt16`, sized `1u` when off; `float16_t()` stores at lines
  203, 216, 229, 241–244; K-pair inner loop at 254–277; helper `dot_f32_f16_`
  at 35–38). `FP16=0` is the bit-identical FP32 baseline.
- L-020a5 was **rejected**: `RADV_DEBUG=shaders` showed `v_dot2_f32_f16 = 0` and
  `v_pk_fma_f16 = 0`; ACO lowered the `vec2`-convert f32 dot to
  `v_cvt_pkrtz_f16_f32` + `v_cvt_f32_f16` + scalar `v_fma_f32`. Its -4.4 % (32k) /
  -8.6 % (131k) prefill came from halved LDS traffic alone, below the +10 % bar.
- Offline probe (`note-aco-vdot2-f32-f16.md`): `fma(f16vec2, f16vec2, f16vec2)`
  **with the accumulator kept in `f16vec2`** lowers through `GLSLstd450Fma` →
  `ffma_weak` → `ffma` → `v_pk_fma_f16` on gfx1030/RADV; `w*x+acc` and f32
  conversion do **not**. `v_dot2_f32_f16` remains unreachable from GLSL: do not retry it.
- `engine.rs:58-60` `gemm2_f16()` defaults OFF; `attn_pf_f16()` (lines 64–66)
  independently OFF. `gpu.rs:197-221` already queries `shaderFloat16` and enables
  it; no `build.rs` / `gpu.rs` change needed.
- Toolchain facts: `glslc` (shaderc 2026.1) + `GL_EXT_shader_explicit_arithmetic_types_float16`
  compiles this shader; no `SPV_KHR_16bit_storage` flag needed. Use `float16_t(x)`
  (`f16(x)` does not exist). Use `0.0hf` or `f16vec2(0.0)` for zero.
- Host paths confirmed present: `BIN=/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan`,
  `/mnt/dura/models/inkling2/ref/short.tokens`,
  `/mnt/dura/models/inkling2/g2/deep32768.tokens`,
  `/mnt/dura/models/inkling2/g2/deep131072.tokens`,
  `/mnt/dura/models/inkling2/ref/short.ref.f32`.

## 1. Scope

**Only `gemm2.comp` changes for the experiment.** `attn_pf.comp` is untouched and
`CHERRY_ATTN_PF_F16=0` in every run below (so all `selftest --filter kv` and vision
checks stay on the FP32 contract). `FP16=0` must remain byte-identical and is
always the A/B baseline. No bundle/deploy change until §5.

## 2. Exact kernel edit (`engine/shaders/gemm2.comp`)

### 2.1 Delete the now-unused helper (lines 33–38)

Remove `dot_f32_f16_()`: after this patch nothing calls it (only line 276 did).
Keep the `#extension` at line 11 and the `Wt16/Xt16` declarations (29–32) and
all FP16 tile stores (203, 216, 229, 241–244) unchanged.

### 2.2 Replace the whole `if (FP16 != 0u) { ... }` block (lines 254–277)

```glsl
        if (FP16 != 0u) {
            // L-020a5b: pack the two K values of a pair into one f16vec2 and keep the
            // accumulator in f16vec2 so ACO emits v_pk_fma_f16; flush to the f32 acc once
            // per TK tile. acc16 lives only inside this k0 step.
            f16vec2 acc16[RM][RN];
            for (uint i = 0u; i < RM; ++i)
                for (uint j = 0u; j < RN; ++j) acc16[i][j] = f16vec2(0.0hf);
            for (uint kp = 0u; kp < (KO == 2u ? 1u : TK / 2u); ++kp) {
                f16vec2 w2[RM], x2[RN];
                for (uint gq = 0u; gq < RM / 4u; ++gq) {
                    f16vec4 wa = Wt16[2u * kp][gq * TX + tx];
                    f16vec4 wb = Wt16[2u * kp + 1u][gq * TX + tx];
                    w2[4u * gq + 0u] = f16vec2(wa.x, wb.x);
                    w2[4u * gq + 1u] = f16vec2(wa.y, wb.y);
                    w2[4u * gq + 2u] = f16vec2(wa.z, wb.z);
                    w2[4u * gq + 3u] = f16vec2(wa.w, wb.w);
                }
                f16vec4 xa = Xt16[2u * kp][ty], xb = Xt16[2u * kp + 1u][ty];
                x2[0] = f16vec2(xa.x, xb.x); x2[1] = f16vec2(xa.y, xb.y);
                x2[2] = f16vec2(xa.z, xb.z); x2[3] = f16vec2(xa.w, xb.w);
                if (RN == 8u) {
                    xa = Xt16[2u * kp][TY + ty]; xb = Xt16[2u * kp + 1u][TY + ty];
                    x2[4] = f16vec2(xa.x, xb.x); x2[5] = f16vec2(xa.y, xb.y);
                    x2[6] = f16vec2(xa.z, xb.z); x2[7] = f16vec2(xa.w, xb.w);
                }
                // MUST be fma(), not w2*x2 + acc16 (the latter emits mul+add, no packed FMA)
                for (uint i = 0u; i < RM; ++i)
                    for (uint j = 0u; j < RN; ++j)
                        acc16[i][j] = fma(w2[i], x2[j], acc16[i][j]);
            }
            for (uint i = 0u; i < RM; ++i)
                for (uint j = 0u; j < RN; ++j)
                    acc[i][j] += float(acc16[i][j].x) + float(acc16[i][j].y);
        } else {
```

Keep the `else` FP32 loop (279–293) and epilogue (296–309) exactly as-is. If
`f16vec2(0.0hf)` fails to compile with the installed glslc, use
`f16vec2(0.0)`; do not change anything else.

### 2.3 VGPR budget and the mandatory fallback

NIR packs each `f16vec2` into one 32-bit register, so `acc16[RM][RN]` costs the
same VGPRs as `float[RM][RN]`. While one tile is being computed **both** live:
`acc` (RM×RN) + `acc16` (RM×RN) + `w2[RM]` + `x2[RN]` + `xpre[XS]` + addresses.
- Dense (`engine.rs:1218`): `RM=8, RN=8, TK=16, KS` varies → 64 + 64 = 128
  accumulator regs; expect roughly 150–190 VGPRs total.
- MoE (`engine.rs:1340`): `RM=8` normally, `RM=16` when `AUX_GU_RM=16` with
  `tn==32 && xdiv!=1`; raw IQ2/IQ3 can use `TK=32` (16 pairs per tile). At
  `RM=16` the two full accumulator arrays alone are 256 regs = the gfx1030
  per-thread hard cap → near-certain spill. **Do not enable `AUX_GU_RM=16` for
  any gate run**; the ISA check must explicitly cover the MoE raw/TK=32 variant
  with the normal `RM=8`.

**If the ISA dump shows scratch/spills or VGPRs at/near 256**, switch to row-group
sub-tiling: put `for (uint gq = 0u; gq < RM/4u; ++gq) { f16vec2 acc16[4u][RN]; ... }`
around the `kp` loop, load only `w2[4]` for that group, flush
`acc[4*gq+i][j]` immediately after the group's `kp` loop. Peak accumulators
drop to `RM*RN + 4*RN` (96 regs at RM=RN=8; 160 at RM=16); cost is `RM/4`
re-reads of `Xt16` per tile. Re-run §3 G2 and §5 G4/G5 after taking this fallback.

## 3. Numerics / range audit (before any default flip)

Call sites (read-only audit):
- `engine.rs:1218` dense prefill GEMM: inputs are RMSNorm outputs (`b.xn`/`b.nrm`,
  `engine.rs:1771-1774`); `RM=8,RN=8`.
- `engine.rs:1340` MoE prefill: gate_up input `b.xn` (normalized); down input
  `b.act` = `situ.comp` output `a*u` with `a = beta*tanh(g/beta)*sigmoid(g)`
  and `u = lb*tanh(u/lb)` → `|act| <= beta*lb` (bounded, no raw logits).
- `engine.rs:2599-2638`: `lm_head` (`output.weight`) uses `kh.mmv_pipe(...)`,
  **not** `gemm2` — no f16 path touches logits directly.
- `vision.rs:532-536` builds both `gemm2` pipes; dispatch at 797 (patch embed,
  input `sc.p`), 808–809, 846, 855, 893, 895 (MLP, input `sc.x` after `norm`),
  927 (projector, input `sc.merged`, **unnormalized**), 935 (projector, input
  `sc.mid` after erf-GELU). These are the only un-normalized candidates.

Explicit checks:
1. Vision intermediates have a debug dump facility (`vision.rs:785-802, 922-933`):
   ```
   CHERRY_GEMM2_F16=1 CHERRY_ATTN_PF_F16=0 CHERRY_VISION_DEBUG=1 $BIN selftest --filter vision 2>&1 | tee $WORK/vision_debug.log
   python3 - <<'PY'
   import glob, numpy as np
   for f in glob.glob('/mnt/dura/tmp-aq/*stem_p*') + glob.glob('/mnt/dura/tmp-aq/*pj_merged*') + glob.glob('/mnt/dura/tmp-aq/*pj_gelu*'):
       a = np.fromfile(f, dtype=np.float32)
       print(f, 'maxabs', float(np.max(np.abs(a))), 'nonfinite', int(np.count_nonzero(~np.isfinite(a))))
   PY
   ```
   (adjust the glob to the dump directory printed by the tool; `dump1` names
   `stem_p`, `pj_merged`, `pj_gelu`). Require maxabs far below 65504 (target < 1e3)
   and 0 nonfinite. If any dump approaches 65504, stop: the f16 product can
   overflow and the patch is unsafe — record a dead-end, do not flip defaults.
2. Dense/MoE activations have no host dump. If step 4's `nonfinite` is nonzero or
   KL is anomalous, use a temporary instrumented build (revert before final
   gates): add `shared uint rngbits;` with `atomicMax(rngbits, floatBitsToUint(abs(...)))`
   at the `Wt16`/`Xt16` store sites, `barrier()` after the K loop, and write
   `intBitsToFloat(rngbits)` into `acc[0][0]` for `m0==0 && off==0 && i==0 && j==0`
   only; run `forward short.tokens --chunk 512` plus a MoE-heavy selftest and read
   the sentinel. Remove the instrumentation afterwards.
3. `float16_t()` already truncates (`v_cvt_pkrtz_f16_f32`, gfx1030
   `packhalf_rounding.md`); unchanged from L-020a5. Accumulating 8 products at
   `TK=16` (16 at `TK=32`) in f16 is the new error source; the KL gate below is
   the numeric oracle, not an assumption.

## 4. Gates (hard gates, in this order)

Set up once:
```bash
BIN=/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan
CORE=/home/vene/Projects/Bespoke-inkling/bespoke-infer/cores/cherry-inkling2-vulkan
TOOLS=$CORE/tools
WORK=/mnt/dura/tmp-l020a5b; mkdir -p "$WORK"
TOK_SHORT=/mnt/dura/models/inkling2/ref/short.tokens
TOK_DEEP=/mnt/dura/models/inkling2/g2/deep32768.tokens
TOK_131K=/mnt/dura/models/inkling2/g2/deep131072.tokens
```

**G0 — offline compile (no GPU).** From `$CORE`:
```bash
glslc -O --target-env=vulkan1.3 -Iengine/shaders -o /tmp/l020a5b_gemm2.spv engine/shaders/gemm2.comp
spirv-val --target-env vulkan1.3 /tmp/l020a5b_gemm2.spv
rm -f /tmp/l020a5b_gemm2.spv
```
Both must pass.

**G1 — release build.** `cargo build --release` in `$CORE` with both toggles
unset; this must be the new-binary baseline. (Prep did not run this.)

**G2 — ISA + VGPR (decisive).** Include dense and MoE-raw dispatches:
```bash
RADV_DEBUG=shaders CHERRY_GEMM2_F16=1 CHERRY_ATTN_PF_F16=0 \
  $BIN forward $TOK_SHORT $WORK/isa.short.f32 --chunk 64 > $WORK/isa.log 2>&1
RADV_DEBUG=shaders CHERRY_GEMM2_F16=1 CHERRY_ATTN_PF_F16=0 AUX_NO_RAW=0 \
  $BIN selftest --filter moe > $WORK/isa.moe.log 2>&1
grep -c 'v_pk_fma_f16' $WORK/isa.log $WORK/isa.moe.log
grep -c 'v_cvt_f32_f16' $WORK/isa.log
grep -iE 'scratch|spill|VGPRs' $WORK/isa.log | head -20
```
Require `v_pk_fma_f16 > 0` in the `gemm2` pipeline dump (check the dump header
surrounding each hit names `gemm2`; ignore `attn_pf`, which stays FP32), no
scratch/spills, and a reduced `v_cvt_f32_f16` count versus L-020a5. If the count
is 0 or spilling appears: **stop**, keep default OFF, take the §2.3 fallback once,
or record a dead-end in `kernel-kb` (`v_pk_fma_f16` unreachable / register-bound).

**G3 — correctness.** With `CHERRY_GEMM2_F16=1 CHERRY_ATTN_PF_F16=0`:
```
$BIN selftest                 # 0 FAIL, including vision 6/6 (4 cos floors + 2 bit-checks)
$BIN selftest --filter vision # 6/6
$BIN selftest --filter kv     # 0 FAIL (attn_pf is FP32 in both arms)
```
Repeat with `CHERRY_GEMM2_F16=0`: 0 FAIL and the new-binary short.tokens chunk-64
logits dump must be `cmp`-identical to the pre-change binary (toggle-off contract).
Any FAIL blocks adoption. Also run §3 vision-range check here.

**G4 — KL A/B vs `CHERRY_GEMM2_F16=0`.** Generate fresh bf16-KV references with
the FP32 toggle (same chunk/stride/recipe for both arms):
```bash
export CHERRY_TUNE_DIR="$HOME/.cache/cherry-inkling2" CHERRY_RESERVE_MIB=1024
CHERRY_GEMM2_F16=0 CHERRY_ATTN_PF_F16=0 CHERRY_KV='full=bf16;swa=bf16' \
  $BIN forward $TOK_SHORT  $WORK/ref.short.f32     --chunk 512 > $WORK/ref.short.log 2>&1
CHERRY_GEMM2_F16=0 CHERRY_ATTN_PF_F16=0 CHERRY_KV='full=bf16;swa=bf16' \
  $BIN forward $TOK_DEEP   $WORK/ref.deep.f32      --chunk 512 --stride 8 > $WORK/ref.deep.log 2>&1
for v in 0 1; do
  CHERRY_GEMM2_F16=$v CHERRY_ATTN_PF_F16=0 python3 $TOOLS/kv_autoquant.py run \
    --name l020a5b.short.v$v --kv 'full=q6_0:q6_0' --tokens $TOK_SHORT \
    --chunk 512 --ref $WORK/ref.short.f32 --record $WORK/kl.jsonl \
    --tmp-dir $WORK --keep 2>&1 | tee $WORK/short.v$v.log
  CHERRY_GEMM2_F16=$v CHERRY_ATTN_PF_F16=0 python3 $TOOLS/kv_autoquant.py run \
    --name l020a5b.deep.v$v  --kv 'full=q6_0:q6_0' --tokens $TOK_DEEP \
    --chunk 512 --stride 8 --ref $WORK/ref.deep.f32 --record $WORK/kl.jsonl \
    --tmp-dir $WORK --keep 2>&1 | tee $WORK/deep.v$v.log
done
```
(`kv_autoquant.py::env_for` copies `os.environ`, so `CHERRY_GEMM2_F16` is
forwarded while KV env vars are pinned by the tool.) Additionally check the
kept dumps directly:
```bash
python3 - <<'PY'
import glob, numpy as np
for f in sorted(glob.glob('/mnt/dura/tmp-l020a5b/aq.l020a5b.*.f32')):
    a = np.fromfile(f, dtype=np.float32)
    print(f, 'nonfinite', int(np.count_nonzero(~np.isfinite(a))))
PY
```
Gate: `nonfinite == 0` (scores and raw dumps), `top1 >= 0.98`, `kl_max <= 0.5`,
`Δkl(mean) <= 5e-4` and `Δkl_p99 <= 1e-3` for `v=1` vs `v=0`, and `v=0` KL
equal to the pre-change L-020a5 FP32 numbers on the same corpora.

**G5 — prefill wall time and decode.** Alternating `0,1,1,0`, at least 3 full
pairs, first sample per arm discarded:
```bash
for v in 0 1 1 0; do
  /usr/bin/time -f "32k v=$v %e" env AUX_NO_REPLAY=1 CHERRY_GEMM2_F16=$v CHERRY_ATTN_PF_F16=0 \
    $BIN forward $TOK_DEEP $WORK/t$v.32k.f32 --chunk 512 --last-only 2>> $WORK/time32.log
  /usr/bin/time -f "131k v=$v %e" env AUX_NO_REPLAY=1 CHERRY_GEMM2_F16=$v CHERRY_ATTN_PF_F16=0 \
    $BIN forward $TOK_131K $WORK/t$v.131k.f32 --chunk 512 --last-only 2>> $WORK/time131.log
done
for v in 0 1; do
  CHERRY_GEMM2_F16=$v CHERRY_ATTN_PF_F16=0 python3 $TOOLS/kv_autoquant.py bench \
    --name l020a5b.dec.v$v --kv 'full=q6_0:q6_0' --depths 32768,131072 --steps 12 \
    --record $WORK/bench.jsonl
done
```
Adopt only if 131k median improves ≥10 %, 32k does not regress, and decode stays
within +2 % of FP32. Guard each `forward` with a generous command wall timeout
(the L-020a5 131k runs lost one sample to a cap).

**G6 — default flip (only when G2–G5 all pass).** In
`engine/src/engine.rs` change `gemm2_f16()` (lines 55–60) to default ON while
keeping the explicit `0` escape hatch and the device-support gate:
```rust
/// L-020a5b: packed-f16 gemm2 inner loop (v_pk_fma_f16) adopted on gfx1030 after the ISA/KL/speed gates.
/// CHERRY_GEMM2_F16=0 restores the bit-identical FP32 path. `attn_pf` stays FP32 by default.
pub fn gemm2_f16() -> u32 {
    (f16_supported() && std::env::var("CHERRY_GEMM2_F16").map_or(true, |v| v != "0")) as u32
}
```
Do **not** touch `attn_pf_f16()`. Rebuild and rerun `selftest` (0 FAIL, vision
6/6) with no toggle set, and one `CHERRY_GEMM2_F16=0` A/B to confirm the escape
hatch still yields bit-identical logits. Note: `gpu.rs`'s explicit `=1`
unsupported-device error remains; default-on is safe on this device because
`f16_supported()` is true and `shaderFloat16` is enabled there.

## 5. Bookkeeping (ground rule 0: every kernel attempt recorded)

- New record `bespoke-infer/kernel-kb/records/2026-11-28_gemm2-vpkfma_attempt01.md`
  with the full `README.md` header (task, platform `gfx1030` RX 6900 XT, stage
  `refine`, state `compute-bound`, action, compiled, correct, tolerance,
  latency_ms, speedup_vs_baseline, exact verifier commands, verdict) plus
  **Evidence**, **Why it worked or failed**, **When to apply**, **When not to apply**.
  Include ISA counts (packed instrs, `v_cvt_f32_f16`, VGPRs/spills), the KL table
  for short/deep with `nonfinite`, top1, Δmean/Δp99, the 32k/131k medians and
  sample counts, and the range-audit results.
- Append one line to `kernel-kb/index.md`; add a dead-end line only if a gate
  fails; update `kernel-kb/manifest.md` at expedition end.
- Add `L-020a5b` to `engine/LOG.md` with the gate table and verdict. No bundle
  regeneration or deploy in this stage (ground rule 1).

## 6. Decision tree (strict)

- ISA fails (`v_pk_fma_f16 == 0`, or spills): reject, no default flip, keep
  `CHERRY_GEMM2_F16` default OFF and record the negative result.
- ISA passes but selftest/vision/KL/range fails: same rejection; f16 accumulation
  error or range is not worth a relaxed oracle.
- ISA + correctness + KL + ≥10 % 131k speedup + no 32k regression + decode gate
  all pass: flip the default exactly as in G6, rerun selftest, log/record; the
  shipped bundle changes only in the next deliberate regeneration.
