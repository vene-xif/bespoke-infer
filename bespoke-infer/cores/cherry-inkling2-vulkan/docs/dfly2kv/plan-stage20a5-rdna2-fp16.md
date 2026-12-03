# L-020a5: packed-FP16 LDS staging in `gemm2` / `attn_pf` (gfx1030, ready to execute)

Execute after `L-020a3` lands. Both toggles default to **0**: toggle-off builds must stay
bit-identical to today. This is a kernel change, so ground rule 0 applies — finish with a
`kernel-kb` record (template in §5).

## 0. Facts verified while writing this plan (zero GPU use)

- `glslc --version` → `shaderc 2026.1-1`, `spirv-tools`, `glslang 16.1.0-1`, target SPIR-V 1.0 default.
- `glslc -O --target-env=vulkan1.3 -o /tmp/test_f16.spv /tmp/test_f16.comp` on a 10-line shader with
  `shared f16vec2 tile[64];` and **only** `#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require`
  succeeded; `spirv-val --target-env vulkan1.3` passed. `spirv-dis` shows `OpCapability Float16`,
  `OpTypeFloat 16`, no `SPV_KHR_16bit_storage` extension. **No `build.rs` flag change is needed.**
- Dynamic component indexing of `f16vec4` (`wt[k][r>>2][r&3]`) and `f16vec4(float,...)` constructors compile.
  Scalar `f16(x)` does **not** exist in this GLSL dialect — use `float16_t(x)` (verified: `f16(...)` fails,
  `float16_t(...)` compiles).
- `dot(f16vec2, f16vec2)` returns **`%half` (`OpDot %half`)**, i.e. FP16 accumulation, not usable for the
  FP32 `acc[RM][RN]`. `vec2(a)` + `vec2(b)` + `af.x*bf.x + af.y*bf.y` emits `OpFConvert` + `OpFMul` +
  `OpFAdd`; RADV/LLVM is expected to fuse that pattern into `v_dot2_f32_f16`. The ISA check in §4.4 is
  mandatory: a scalar `v_cvt_f32_f16` fallback means "no speedup", not "packed FP16".
- Vulkan feature rule (primary source:
  https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceShaderFloat16Int8Features.html):
  `shaderFloat16` is required to declare the SPIR-V `Float16` capability in `Function`/`Private` and
  non-Block `Workgroup` variables. `storageBuffer16BitAccess` is a **different** feature (StorageBuffer only).
  `gpu.rs:192` already enables `storage_buffer16_bit_access(true)` in `PhysicalDeviceVulkan11Features`;
  `gpu.rs:202` enables `shader_int16`/`shader_int64` but **not** `shaderFloat16`. Add it (below).
- Kernel context: RDNA2 packed f16 `v_dot2_f32_f16` / `v_pk_fma_f16` measured at 2.27× / 2.03× FP32 rate
  (`docs/research/2026-11-28-cherry-rdna2-inkling2-survey.md §2.1`); no matrix cores. RADV
  `packHalf2x16` rounds toward zero (`bespoke-infer/kernel-kb/hardware/gfx1030/packhalf_rounding.md`).
  Never route MoE top-k, QSA selection, attention `m`/`l` or logits through f16 (sm86 deadend in
  `bespoke-infer/kernel-kb/deadends.md`, 2026-11-20).

## 1. `engine/build.rs` and `engine/src/gpu.rs`

1. `build.rs`: **leave unchanged**. Its `-O --target-env=vulkan1.3 -Ishaders` flags already compile FP16
   with the shader-side `#extension` pragma. Add no `-fspv-extension` unless an ISA experiment needs
   an AMD-specific builtin (not part of this plan).
2. `gpu.rs:193-200` (`PhysicalDeviceVulkan12Features`) — add `.shader_float16(true)`:

   ```rust
   let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
       .shader_float16(true)          // L-020a5: Float16 capability in Workgroup tiles
       .shader_int8(true)
       .buffer_device_address(true)
       .storage_buffer8_bit_access(true)
       .scalar_block_layout(true)
       .timeline_semaphore(true)
       .vulkan_memory_model(true)
       .vulkan_memory_model_device_scope(true);
   ```

   Keep `f11.storage_buffer16_bit_access(true)` as-is (already present at `gpu.rs:192`; not needed for
   Workgroup tiles but used elsewhere). No change to `core` (`shader_int16`/`shader_int64` stay).
3. Before `create_device`, query support rather than blindly enabling: chain
   `PhysicalDeviceVulkan11Features`/`Vulkan12Features` into `PhysicalDeviceFeatures2`, call
   `get_physical_device_features2(pdev, &mut f2)`, and if `f12.shader_float16 == 0` log a warning and
   force both toggles off for this device. On RADV/gfx1030 it is expected to be 1; a failed query is a
   hard `anyhow!` only if a toggle was explicitly requested as 1.
4. `Gpu::pipe` (`gpu.rs:377-405`) needs **no** change: it maps specialization ids `0..spec.len()` to
   consecutive ids. Therefore add the new specialization id as the **last** entry and extend the few
   call sites (§2.3, §3.1).

## 2. `engine/shaders/gemm2.comp` — `FP16=1`

### 2.1 Specialization and LDS

```glsl
layout(constant_id = 10) const uint FP16 = 0u;   // new; ids 0..9 already used
shared vec4   Wt[TK][TM / 4u];                   // existing FP32 path
shared vec4   Xt[TK][TN / 4u];
shared f16vec4 Wt16[FP16 != 0u ? TK : 1u][FP16 != 0u ? TM / 4u : 1u];
shared f16vec4 Xt16[FP16 != 0u ? TK : 1u][FP16 != 0u ? TN / 4u : 1u];
```

`TM = RM*TX = 128` (or 256 when `RM=16`), `TN = RN*TY = 128`, `TX=16`, `TY=256/TX=16`.
At `TK=16` the FP32 tiles cost 16 KiB (`Wt+Xt`); FP16 tiles cost 8 KiB — same bank-friendly layout:
index `[k][row>>2][row&3]` / `[k][tok>>2][tok&3]`, one 32-bit word per row/token group, so 16 lanes
read 16 consecutive words. `WT`/`RW`/`RMIS` LDS are untouched; total stays inside the 64 KiB RDNA2
workgroup budget (do not raise `TK` for this change).

### 2.2 Store paths — add FP16 writes next to every existing FP32 write

Keep every existing `Wt[...]` / `Xt[...]` store for `FP16 == 0`. Add, in the same three producer loops
(lines 178-229 of today's file):

```glsl
// RAW or dq16 producers: w[16] holds K = 16u*hh + j for row r
if (FP16 != 0u) {
    for (uint j = 0u; j < 16u; ++j)
        Wt16[16u * hh + j][r >> 2u][r & 3u] = float16_t(w[j]);
}
// dq8 producer: w[8] holds K = 8u*ul + j
if (FP16 != 0u) {
    for (uint j = 0u; j < 8u; ++j)
        Wt16[8u * ul + j][r >> 2u][r & 3u] = float16_t(w[j]);
}
// X staging: v = xpre[s].xyzw at K = 4u*kq + q
if (FP16 != 0u) {
    Xt16[4u * kq][tok >> 2u][tok & 3u] = float16_t(v.x);
    Xt16[4u * kq + 1u][tok >> 2u][tok & 3u] = float16_t(v.y);
    Xt16[4u * kq + 2u][tok >> 2u][tok & 3u] = float16_t(v.z);
    Xt16[4u * kq + 3u][tok >> 2u][tok & 3u] = float16_t(v.w);
}
```

`float16_t(...)` is the verified scalar constructor; `f16(...)` is not. Decode math (`dq8`, `dq16r`,
`RAW` prefetch), `KO` knockouts and `WSKIP` stay exactly as-is.

### 2.3 Inner loop (replace lines 233-247 behind `FP16`)

```glsl
float dot_f32_f16_(f16vec2 a, f16vec2 b) {
    vec2 af = vec2(a), bf = vec2(b);        // f16 -> f32, then f32 dot; no FP16 accumulator
    return af.x * bf.x + af.y * bf.y;
}

// inside `for (uint k = ...)`, FP16 branch walks K in pairs:
if (FP16 != 0u) {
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
        for (uint i = 0u; i < RM; ++i)
            for (uint j = 0u; j < RN; ++j)
                acc[i][j] += dot_f32_f16_(w2[i], x2[j]);
    }
} else {
    // existing k loop, unchanged
}
```
The FP32 branch is the
byte-identical baseline. Epilogue (`p.acc`, scale `sc`, row/token mapping) is unchanged.

Fallback if the ISA check shows no packed instruction: accumulate `f16vec2 prod = fma(a, b, prod)`
in `v_pk_fma_f16` for at most 8 K-pairs, then flush `acc += vec2(prod)`; this is a numerics change
and must pass the same KL gate. If neither path shows packed ISA, leave `FP16=0` and record a dead-end.

### 2.4 Rust wiring and env toggle

In `engine/src/engine.rs` next to `wskip()` (~line 39):

```rust
/// L-020a5: packed-f16 GEMM staging; off until KL + speed gates pass.
pub fn gemm2_f16() -> u32 { std::env::var("CHERRY_GEMM2_F16").is_ok_and(|v| v == "1") as u32 }
```

Append `gemm2_f16()` as the 11th spec value at:
- `engine.rs:1179`: `pipe("gemm2", &[t.fmt, 0, 16, 8, 16, ks as u32, 0, 0, 8, wskip(), gemm2_f16()])`
- `engine.rs:1301`: `... rm, wskip(), gemm2_f16()])`
- `engine/src/vision.rs:526-536`: replace const `GEMM_SPEC` use with
  `let mut gs = vec![0u32, 0, 16, 8, 16, 1, 0, 0, 8, 1, gemm2_f16()];` (same F32/Q8_0 `gs[0]` edits).

`selftest.rs` has no direct `gemm2` pipe; it goes through `Engine`. Default `CHERRY_GEMM2_F16=0`.

## 3. `engine/shaders/attn_pf.comp` — `FP16=1`

### 3.1 Specialization and call sites

`kv.glsl` owns ids 0..3 (`KQ,VQ,KVB,VVB`). Add in `attn_pf.comp`:

```glsl
layout(constant_id = 4) const uint FP16 = 0u;
```

`engine.rs:1813` still computes `let sp = c.kvf.spec(v.kind);` → `[u32;4]`. At `engine.rs:1979`
pass a 5-element array: `g.pipe("attn_pf", &[sp[0], sp[1], sp[2], sp[3], attn_pf_f16()])?`.
Do **not** change `KvCfg::spec()` itself: `engine.rs:2852` (`kvarn_seal`) and `engine.rs:3163`
(`attn_meta`) still pass 4 constants. `selftest.rs:1348` becomes
`g.pipe("attn_pf", &[f.kf, f.vf, f.kbf, f.vbf, attn_pf_f16()])`. Helper:

```rust
pub fn attn_pf_f16() -> u32 { std::env::var("CHERRY_ATTN_PF_F16").is_ok_and(|v| v == "1") as u32 }
```

Default `CHERRY_ATTN_PF_F16=0`. Keep the two toggles independent for A/B isolation.

### 3.2 Tile staging and score/PV loop

Define the same `dot_f32_f16_` helper from §2.3 at file scope in `attn_pf.comp` (duplicate the four
lines locally; do not include `gemm2.comp`), plus `dot4_f32_f16_`:

```glsl
float dot4_f32_f16_(f16vec4 a, f16vec4 b) {
    return dot_f32_f16_(a.xy, b.xy) + dot_f32_f16_(a.zw, b.zw);
}
```

Add beside `Ks`/`Vs` (`attn_pf.comp:25-27`), same `sidx()` bank-safe mapping (slice stride 9 vec4):

```glsl
shared f16vec4 Ks16[FP16 != 0u ? KB : 1u][FP16 != 0u ? 36u : 1u];
shared f16vec4 Vs16[FP16 != 0u ? KB : 1u][FP16 != 0u ? 36u : 1u];
```

At `attn_pf.comp:164-166`, after `v[8]` is dequantized, add an FP16 store using the **same**
`sidx(2u*l8)` / `sidx(2u*l8+1u)` indices and `K`/`V` side as the FP32 store:

```glsl
if (FP16 != 0u) {
    f16vec4 lo = f16vec4(v[0], v[1], v[2], v[3]);
    f16vec4 hi = f16vec4(v[4], v[5], v[6], v[7]);
    if (kv == 0u) {
        Ks16[key][sidx(2u * l8)]     = lo;
        Ks16[key][sidx(2u * l8 + 1u)] = hi;
    } else {
        Vs16[key][sidx(2u * l8)]     = lo;
        Vs16[key][sidx(2u * l8 + 1u)] = hi;
    }
} else { /* existing vec4 Ks/Vs stores, unchanged */ }
```

Keep `qv[8]` in FP32 registers (loaded at line 82), add `f16vec4 q16[8]` only when `FP16 != 0`:
`q16[e] = f16vec4(qv[e])`. Score at lines 194-195:

```glsl
// score site (dot4_f32_f16_ defined above):
if (FP16 != 0u) {
    for (uint e = 0u; e < 8u; ++e) d += dot4_f32_f16_(q16[e], Ks16[key][sl * 9u + e]);
} else {
    for (uint e = 0u; e < 8u; ++e) d += dot(qv[e], Ks[key][sl * 9u + e]);
}
```

Keep `d`, `p.scale`, `Tb[qi][key]`, `mn`, `corr`, `pp`, `m`, `l` all FP32 and the same operation order.
PV accumulation (line 203) becomes
`acc[e] = acc[e] * corr + pp * vec4(Vs16[key][sl * 9u + e]);` in the FP16 branch (FP32 accumulator,
one f16→f32 convert per component); FP16=0 branch unchanged.

**Do not touch** KVarN/block-32 compatibility paths: `ksplit = kvn_fmt(KQ)`, grid.z key split,
`AKS/BKS/CVS` tile-axis staging, `kvn_codes8`/`kvn_unpack8`, `sealed`/`tail_row`, `cache_loc`,
`kv_row8`, `bat_*` reads, relative-bias loop and chunked output (`F32(p.part ...)`, 392 floats/head).
Only the K/V LDS staging type and the two dot/product lines change. `FP16=0` must be byte-identical.

## 4. Verification gates (in this order; each is a hard gate)

1. **Compile probe (already done in prep, re-run after edits)**: `glslc -O --target-env=vulkan1.3
   -Iengine/shaders -o /tmp/l020a5_probe.spv <shader>` and
   `spirv-val --target-env vulkan1.3 /tmp/l020a5_probe.spv`; remove the probe files afterwards.
2. **Build**: `cargo build --release` in `bespoke-infer/cores/cherry-inkling2-vulkan` with both
   toggles unset → binary must be the current baseline.
3. **Selftests**: `BIN selftest` (full, 0 FAIL) and `BIN selftest --filter kv` (`attn_pf` and
   `kvarn fmt 12,14,15,16,18`: 0 mismatches). Vision part prints 4 cosine checks + 2 preprocessor
   bit-checks: require **6/6 ok** (`engine/src/selftest.rs:389-430`). Repeat with both toggles `=1`;
   any FAIL blocks adoption.
4. **ISA check (mandatory)**: `RADV_DEBUG=shaders CHERRY_GEMM2_F16=1 CHERRY_ATTN_PF_F16=1 BIN forward
   /mnt/dura/models/inkling2/ref/short.tokens /mnt/dura/tmp-aq/f16isa.f32 --chunk 64 >
   /tmp/l020a5_isa.log 2>&1`, then
   `grep -E 'v_dot2_f32_f16|v_pk_fma_f16' /tmp/l020a5_isa.log | head -20` and
   `grep -c 'v_cvt_f32_f16' /tmp/l020a5_isa.log`. Require packed instructions in the `gemm2` and
   `attn_pf` dumps; if only scalar converts appear, stop — no speedup to buy.
5. **KL A/B**: with `kv_autoquant.py`, score `FP16=0` and `FP16=1` against the same bf16-KV reference
   on `ref/short.tokens` (chunk 64) and `ref/deep32768.tokens` (`--chunk 64 --stride 8`, reference
   `aq.ref.deep32768.ch64.f32`), recording into `/mnt/dura/tmp-aq/l020a5_ab.jsonl`:
   `CHERRY_GEMM2_F16=$v CHERRY_ATTN_PF_F16=$v python3 tools/kv_autoquant.py run --name f16$v.short
   --kv full=q6_0:q6_0 --tokens ... --chunk 64 --ref ... --record ...` (and `f16$v.deep` with `--stride 8`).
   Gate: `nonfinite=0`, `top1 >= 0.98`, `kl_max <= 0.5`, `Δkl(mean) <= 5e-4` and
   `Δkl_p99 <= 1e-3` vs `v=0`; `v=0` KL must reproduce the pre-change baseline exactly.
6. **Prefill wall time**: `AUX_NO_REPLAY=1 CHERRY_GEMM2_F16=$v CHERRY_ATTN_PF_F16=$v BIN forward
   /mnt/off/bespoke/g2/deep32768.tokens /mnt/dura/tmp-aq/f$v.32k.f32 --chunk 512 --last-only` and the
   same with `deep131072.tokens`; `/usr/bin/time -f %e`, alternating `0,1,1,0` (≥3 pairs, warm-up
   discarded). Adopt only if 131k prefill median improves **≥10 %** (owner target; 32k must not
   regress) and `kv_autoquant.py bench --depths 32768,131072` shows decode ms/step within +2 %.
7. **Commit decision**: if any gate fails, keep both env toggles at 0, keep the code plus a kernel-kb
   record of the negative result; do not flip a shipped bundle. If all pass, flip defaults to 1 in
   the next deliberate bundle regeneration (ground rule 1), not by editing specialized output.

## 5. Required bookkeeping

Write `bespoke-infer/kernel-kb/records/2026-11-28_<operator>_l020a5-fp16_attempt01.md` with the full
header from `kernel-kb/README.md` (task, platform `gfx1030`, stage, state, action, compiled, correct,
tolerance, latency_ms, speedup_vs_baseline, exact verifier commands, verdict), append one line to
`kernel-kb/index.md`, add any failure to `kernel-kb/deadends.md` and touched files to `manifest.md`.
Log `L-020a5` in `engine/LOG.md` with the gate table. No deploy in this stage.

## Owner-Approved Default Update (Fold into L-020a5 before L-020b)
- In `engine/src/engine.rs` (`KvCfg::from_env`): default `cfg.seal_lag = 256` whenever `cfg.kvarn()` is true and `CHERRY_KV_SEAL_LAG` is unset (overridable to `0` via `CHERRY_KV_SEAL_LAG=0`).
