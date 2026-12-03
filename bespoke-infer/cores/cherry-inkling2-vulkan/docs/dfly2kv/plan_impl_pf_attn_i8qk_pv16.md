# Plan — CHERRY_ATTN_PF_F16=6: INT8 `v_dot4_i32_i8` QK stacked on packed-f16 PV

Baseline: `main @ 9051c61` (CHERRY_ATTN_PF_F16=5 live, 1.86s/2202 tok/s, KL 0.003475). Scope: add one new spec value `6` = int8 QK (value-quantize, per-32 amax/127) + the already-shipped packed-f16 PV accumulator. No KVarN code-domain fold. No new LDS beyond Ki8/KSi8, no push change, no buffer change.

## 1. Shader (`engine/shaders/attn_pf.comp`)

Add `#extension GL_EXT_integer_dot_product : require`.

LDS (before Ks16):
```glsl
shared int   Ki8[FP16 == 6u ? KB : 1u][FP16 == 6u ? 36u : 1u];
shared float KSi8[FP16 == 6u ? KB : 1u][FP16 == 6u ? 4u : 1u];
```
Ks16/Vs16 keep existing `FP16 != 0u` sizing (V stays f16 for all arms, including 6).

Constant: comment only; id 4 already covers 0/1/2/5/6.

Q quantization (once per segment, beside qv/q16), guarded `FP16 == 6u`:
```glsl
int q8[8]; float q8s = 0.0;
if (FP16 == 6u) {
    float mx = 0.0;
    for (e) for (j) mx = max(mx, abs(qv[e][j]));
    q8s = mx > 0.0 ? mx / 127.0 : 0.0;
    for (e) {
        int a = 0;
        for (j) if (q8s > 0.0) a |= (int(round(clamp(qv[e][j] / q8s, -127.0, 127.0))) & 255) << (8*j);
        q8[e] = a;
    }
}
```

Staging (inside the `kv==0` K path, before the existing f16 fallback):
```glsl
if (FP16 == 6u && kv == 0u) {
    float mx = 0.0;
    for (e) mx = max(mx, abs(v[e]));               // v already 0 for invalid keys
    mx = max(mx, subgroupShuffleXor(mx, 1u));       // uniform: all threads run this
    mx = max(mx, subgroupShuffleXor(mx, 2u));
    float sc = mx > 0.0 ? mx / 127.0 : 0.0;
    int q0 = 0, q1 = 0;
    for (j) if (sc > 0.0) {
        q0 |= (int(round(clamp(v[j]   / sc, -127.0, 127.0))) & 255) << (8*j);
        q1 |= (int(round(clamp(v[4+j] / sc, -127.0, 127.0))) & 255) << (8*j);
    }
    if (kpos < khi) {                              // store gated, shuffle not
        Ki8[key][sidx(2*l8)]     = q0;
        Ki8[key][sidx(2*l8 + 1)] = q1;
        if ((l8 & 3u) == 0u) KSi8[key][l8 >> 2u] = sc;
    }
} else if (FP16 != 0u) { /* existing f16 Ks16/Vs16 staging, unchanged */ }
```
V staging for `kv==1` falls through to the `else if` and writes Vs16 (unchanged). Invalid keys leave v=0 so the shuffle stays finite; stores gated by `kpos < khi`.

Score path, add branch before `else if (FP16 != 0u)`:
```glsl
if (FP16 == 6u) {
    int di = 0;
    for (e) di += dotPacked4x8EXT(q8[e], Ki8[key][sl*9u + e]);
    d = float(di) * (q8s * KSi8[key][sl]);
}
```

PV path: extend packed-PV condition from `FP16 == 5u` to `FP16 == 5u || FP16 == 6u`. QK pk-fmac condition stays `FP16 == 2u || FP16 == 5u` (6 uses int8, not pk).

## 2. Engine (`engine/src/engine.rs`)

- `parse_attn_pf_f16`: accept `"6" => 6`.
- `attn_pf_f16_eff_word(6, 2) == 1` already via `arm.min(1)`; add unit-test assertion.
- Dispatch at `engine.rs:4644` unchanged: `attn_pf_f16_eff(k.spec)` now yields 0/1/2/5/6.
- Replay bits:
  - Add `const ARM_ATTN_PF_I8QK: u32 = 1 << 29;`
  - In `arms_for` (around 5688-5694), update PV16 condition to `attn_pf_f16() == 5 || attn_pf_f16() == 6`, and add:
    ```rust
    if pf_visit(k) && k.spec != 2 && attn_pf_f16() == 6 {
        a |= ARM_ATTN_PF_I8QK;
    }
    ```
- Comment update: bits 26 (MoE-down), 27 free, 28 PV16, 29 I8QK.

## 3. GPU gate (`engine/src/gpu.rs:223`)

`matches!(x.trim(), "1" | "2" | "5" | "6")` and error message.

## 4. Selftest (`engine/src/selftest.rs`)

- Extend `pf_ref` with `quant: bool`. When set, quantize q and k per 32-dim block with `f32::round` (half-away) and i32 accumulation before softmax; compare with 2e-4 band. Document GLSL `round()` == Rust `f32::round`.
- Add `pf_i8qk_case` (non-vacuous; only `f16_supported()` guard, no env gate), modeled on `pf_pv16_case`:
  - run arms 5 and 6 (+ arm 1 optional for finiteness), compare 6 vs 5 with bands dm≤2e-2, dl≤8e-2, rel_l2≤2e-2;
  - run zero-scale edge (`kfix = 0.0` and `kfix = 4096.0`) asserting finite partials;
  - run KVarN boundary fixtures (kb = 112, 240) via existing fmt 16 path;
  - compare arm 6 against quantization-aware CPU mirror, rel_l2≤2e-4 on acc, |Δm|≤1e-2|m|.
- Call `pf_i8qk_case` in the `(1,1)` block and the `nf == 16` block (alongside `pf_pv16_case`), under `--filter kv` and `--filter attn_pf`.
- Unit tests (`attn_pf_f16_tests`): `parse_attn_pf_f16(Some("6")) == 6`; `attn_pf_f16_eff_word(6, 2) == 1`; `attn_pf_f16_eff_word(6, 0) == 6`.

## 5. Verification (exact gates)

1. `glslc -O --target-env=vulkan1.3 -I engine/shaders engine/shaders/attn_pf.comp` (with FP16 spec values 0/1/2/5/6) → clean.
2. `spirv-val --target-env vulkan1.3` on each.
3. Cold-cache shaderstats on 6900 XT:
   - SWA `(7,7,7,7,6,0)`: expect 112 VGPR / 0 spills / LDS 11,264 (same as int8 arm).
   - Full `(16,16,7,7,6,0)`: expect 128 VGPR / 0 spills / LDS 14,336.
   - Must stay ≥2 WG/CU (occupancy.md rule).
4. `cargo build --release -p bespoke-cherry-inkling2` clean.
5. `cargo test --release -p bespoke-cherry-inkling2` (attn_pf + kv filters): 0 FAIL, including new non-vacuous 6-vs-5 and zero-scale cases.
6. GPU KL vs pre-change binary at 4k and 32k, both CHERRY_ATTN_PF_F16=5 (baseline) and =6: record mean/p99/max and top-1. Accept =6 if KL ≤0.0055 and no regression in spec-check.
7. `spec-check --widths 0,1,2,3,4,7` short + 32k: 0 mismatches; spec=2 logits bit-identical.
8. Paired ABBA, fresh process per arm, AUX_NO_REPLAY=1, 3 rounds A/B/B/A at 4096 and 8192: accept if attn_pf tag improves ≥2 ms and no other tag regresses >1 ms.
9. Default stays 0 (FP32) until GPU-gated; flip to 6 only after gates 5-8 pass, as a separate commit. Record shaderstats/ABBA/KL in `kernel-kb/records/`.

Kill criteria: any gate 3/5/6/7 failure surviving `=0`; measured attn_pf gain <2 ms; KL >1.15× baseline.

## 6. Risks carried from rt1

- Zero-scale NaN: guarded at every quantization site (B1).
- OOB Ks16 write: int8 path does not touch Ks16; V staging uses existing branch (B2).
- Non-uniform shuffle: all threads execute shuffle; stores gated (B5).
- `round()` half-away agreement: GLSL `round()` vs Rust `f32::round` documented in mirror (M4).
- Invalid keys must not enter dot: staged as zeros; int8 store gated by `kpos < khi`.
- No 1-WG/CU drop: validate occupancy at 2 WG/CU (B from §2.3).