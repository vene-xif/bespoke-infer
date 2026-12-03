# Plan: `gemm_mmq` v3.1 (Static `jg` Fix) + `attn_pf` FlashAttention-2 Block-Softmax

## Context & Verified v3 Findings (RX 6900 XT, 4,096 tok, `chunk=1024`)
- `XQ=1` (`x_quant.comp`) was a massive **1.00s win** (`4.63s` vs `5.63s` at `GU=128, DN=128`), and pushed `gemm_gate_up` (`RN=4`) under 1s (`996 ms` vs `1040 ms` v2 vs `1541 ms` base).
- However, `[[dont_unroll]] for (uint jg = ...)` in `gemm_mmq.comp` caused dynamic array indexing on `g_acc[i][4u*jg + j]`, regressing `RN=8` (`q`: `160 -> 236 ms`, `o`: `120 -> 150 ms`, `gemm_down` `RN=8`: `438 -> 865 ms`, `gemm_gate_up` `RN=8`: `996 -> 1963 ms`).
- Meanwhile, `attn_pf` is now the #2 bottleneck (`478 ms`, 16% of prefill) because it rescales all 32 `acc` floats and calls `exp()` twice on **every single key** instead of once per `KB=16` block.

## Files to Modify (in `/home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan`)
1. `engine/shaders/gemm_mmq.comp`
2. `engine/src/engine.rs`
3. `engine/shaders/attn_pf.comp`

## Exact Specification

### 1. `engine/shaders/gemm_mmq.comp` (Static `jg=0` / `jg=1` — Zero Dynamic Indexing!)
- Remove `[[dont_unroll]] for (uint jg = 0u; jg < RN / 4u; ++jg)`!
- Instead, call `dots_jg(b, 0u);` and `if (RN > 4u) dots_jg(b, 1u);` with **compile-time constant** `0u` and `1u` (make sure `dots_jg` is inlined or takes a constant / macro so `g_acc[i][0..3]` and `g_acc[i][4..7]` are 100% statically indexed registers!).
- Keep `XQ=1` (`stage_x_q`) and `RAW=1` (`IQ3_XXS`) intact!

### 2. `engine/src/engine.rs`
- In `moe_dn()`: when `mmq_active()` and `AUX_DN` is unset, default to `(64, 16, 32)` (we will A/B `AUX_DN=128,16,32` and `AUX_GU=128,16,32` once static `jg` is fixed!).
- Keep `CHERRY_MMQ_NO_XQ` toggle intact.

### 3. `engine/shaders/attn_pf.comp` (FlashAttention-2 Block-Softmax)
- Look at lines 217-234 of `engine/shaders/attn_pf.comp`:
  Currently, inside `for (uint key = 0u; key < KB; ++key)`, it computes `d`, shuffles across 4 lanes, computes `sc`, `mn = max(m, sc)`, `corr = exp(m - mn)`, `pp = exp(sc - mn)`, rescales `l` and all 8 `vec4` `acc[e]`, and adds `pp * Vs[key][...]`.
- Replace with **2-phase FlashAttention-2 block-softmax** over `KB` (`16` keys):
  ```glsl
  if (qlive) {
      float sc[KB];
      float m_blk = m;
      bool any_valid = false;
      for (uint key = 0u; key < KB; ++key) {
          uint kpos = kb + key;
          float d = 0.0;
          if (FP16 != 0u) { for (uint e = 0u; e < 8u; ++e) d += dot4_f32_f16_(q16[e], Ks16[key][sl * 9u + e]); }
          else { for (uint e = 0u; e < 8u; ++e) d += dot(qv[e], Ks[key][sl * 9u + e]); }
          d += subgroupShuffleXor(d, 1u);
          d += subgroupShuffleXor(d, 2u);
          if (live && kpos >= lo && kpos <= pos) {
              float s = d * p.scale + Tb[qi][key];
              sc[key] = s;
              m_blk = max(m_blk, s);
              any_valid = true;
          } else {
              sc[key] = -1e30;
          }
      }
      if (any_valid) {
          const float LOG2E = 1.4426950408889634;
          float corr = exp2((m - m_blk) * LOG2E);
          l *= corr;
          for (uint e = 0u; e < 8u; ++e) acc[e] *= corr;
          m = m_blk;
          for (uint key = 0u; key < KB; ++key) {
              uint kpos = kb + key;
              if (live && kpos >= lo && kpos <= pos) {
                  float pp = exp2((sc[key] - m) * LOG2E);
                  l += pp;
                  if (FP16 != 0u) { for (uint e = 0u; e < 8u; ++e) acc[e] = fma(vec4(pp), vec4(Vs16[key][sl * 9u + e]), acc[e]); }
                  else { for (uint e = 0u; e < 8u; ++e) acc[e] = fma(vec4(pp), Vs[key][sl * 9u + e], acc[e]); }
              }
          }
      }
  }
  ```
- Double-check: when `any_valid == false` (all `KB` keys in this block are out of range `kpos < lo || kpos > pos`, or `!live`), `m`, `l`, and `acc` are untouched — exact match with the old `continue`!
- Double-check: `subgroupShuffleXor` is STILL called unconditionally by all 4 lanes of every `qlive` query inside Phase 1 (before the `if (live && ...)` check), preserving wave-uniform subgroup semantics!
- Note: `sc[16]` is 16 floats (16 VGPRs, or only indexed with constant unrolled `key` — check if `[[unroll]]` helps or hurts VGPRs; plain `for` is fine and avoids over-unrolling `KB=16`!). Wait: if `for (uint key = 0u; key < KB; ++key)` is NOT unrolled, `sc[key]` would be dynamically indexed! So mark BOTH `for (uint key = 0u; key < KB; ++key)` loops `[[unroll]]` OR even better, check `selftest --device llvmpipe --filter attn_pf` AND we will check `RADV_DEBUG=shaderstats` on RX 6900 XT to verify 0 spilled VGPRs! Actually, `KB = 16` unrolled is 16 × 8 `dot` = 128 instructions, very small, and guarantees `sc[0..15]` stays in 16 plain VGPRs with ZERO dynamic indexing! Add `#extension GL_EXT_control_flow_attributes : enable` at top of `attn_pf.comp` and `[[unroll]]` on the two `key` loops.

## Verification Steps (in worker before finishing)
1. `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val` on `gemm_mmq.comp` and `attn_pf.comp`.
2. `cargo build --release --bin cherry-inkling2-vulkan`.
3. Run `selftest --device llvmpipe --filter gemm_mmq` (all 7 cases pass, 0 nonfinite) AND `selftest --device llvmpipe --filter attn` (all attn_pf cases pass, 0 nonfinite).
4. Do NOT touch `inkling2-bespoke.service` or run GPU benchmarks (Architect will run RX 6900 XT selftest + shaderstats + `AUX_PROF=1` A/B).
