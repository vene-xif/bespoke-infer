# KVarN v2 K-Order Fix + Seal-Time MSE Clipping + llama.cpp Block Quant Parity

Workspace: `/home/vene/Projects/Bespoke-inkling/bespoke-infer/cores/cherry-inkling2-vulkan`

## 1. Fix K-plane Gauss-Seidel Update Order in `engine/shaders/kvarn_seal.comp` (Pass 11 Axis 1 Bug)
- In `Anbeeld/beellama.cpp` (`kvarn.cu:790-800` + `709-732`), K tiles are transposed into `[channel][token]` before running `col`-then-`row`.
- In our `[token][channel]` layout:
  - When `kv == 0u` (K plane): update **`row_s` FIRST** (using `row_std[t]`), recompute `col_std[t] = col_std_at(t)`, then update **`col_s` SECOND**, then recompute both `row_std` and `col_std` and call `update_best(t)`.
  - When `kv == 1u` (V plane): keep existing **`col_s` FIRST**, recompute `row_std`, then **`row_s` SECOND**, then recompute both and call `update_best(t)`.
- Note: `kv` is workgroup-uniform (`gl_WorkGroupID.z`), so branching on `kv == 0u` around the barriers is 100% uniform and legal.
- Also switch `hpack16(x)` in `kvarn_seal.comp` to clamp `x` to `[-65504.0, 65504.0]` (matching `f16_pack`) so pathological axis products never produce ±Inf.

## 2. Add Optional Seal-Time MSE-Optimal Affine Clipping in `engine/shaders/kvarn_seal.comp`
- Add a push constant bit or reuse `p.gauge` as flags:
  - bit 0 (`p.gauge & 1u`): existing gauge renormalization (`CHERRY_KV_GAUGE=1`)
  - bit 1 (`p.gauge & 2u`): MSE-optimal affine clipping (`CHERRY_KV_MSE_CLIP=1`, default `0` for A/B testing first!)
- When `(p.gauge & 2u) != 0u` and `mx > mn`:
  - After computing `[mn, mx]` for column `t` (K) or row `t` (V):
  - Evaluate 9 shrink factors `alpha` = `{1.0, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.85, 0.82}` around `mid = 0.5 * (mn + mx)`, `half_r = 0.5 * (mx - mn)`:
    - `mn_a = mid - alpha * half_r`, `mx_a = mid + alpha * half_r`, `step_a = max((mx_a - mn_a) / float(mask), 1e-10)`
    - Compute exact L2 error over the 128 elements: `q = clamp(roundEven((x - mn_a) / step_a), 0.0, float(mask))`, `xh = mn_a + q * step_a`, `err += (x - xh) * (x - xh)`.
  - Pick `(best_mn, best_step)` minimizing `err` and store them in `AUX[0][t]` / `AUX[1][t]` and the axis block!
- Wire `CHERRY_KV_MSE_CLIP` in `engine/src/engine.rs` (thread_local, default 0) into bit 1 of the push constant `gauge` word.

## 3. Upgrade Block Quants (`q4_0`, `q5_0`, `q6_0`) to Full Signed-Max Codebook Utilization (llama.cpp Parity)
- Currently:
  - `q4_0` (fmt 4): uses `[-7, 7]` (15/16 levels, `d = amax / 7.0`, `u = q + 7`)
  - `q5_0` (fmt 3): uses `[-15, 15]` (31/32 levels, `d = amax / 15.0`, `u = q + 15`)
  - `q6_0` (fmt 2): uses `[-31, 31]` (63/64 levels, `d = amax / 31.0`, `u = q + 32`)
- Upgrade to exact llama.cpp signed-max full-range utilization (zero byte-layout change, +1 code level free):
  - Track signed `max_val` (the element with largest `abs(v)` in the 32-elem block, preserving its sign!).
  - `q4_0`: `d = max_val / -8.0`, `id = d != 0.0 ? 1.0 / d : 0.0`, `q = clamp(int(round(x * id)), -8, 7)` (or `floor(x * id + 8.5)` clamped to `[0, 15]`), `u = uint(q + 8)`. Dequant: `float(int(u) - 8) * d`.
  - `q5_0`: `d = max_val / -16.0`, `u = uint(clamp(int(round(x * id)), -16, 15) + 16)`. Dequant: `float(int(u) - 16) * d`.
  - `q6_0`: `d = max_val / -32.0`, `u = uint(clamp(int(round(x * id)), -32, 31) + 32)`. Dequant: `float(int(u) - 32) * d` (dequant already uses `- 32`!).
- Update EVERY producer & consumer consistently:
  - `engine/shaders/kvq.comp`
  - `engine/shaders/kv.glsl` (`kv_deq8`)
  - `engine/shaders/attn3.comp` (any fast path for `q4_0`/`q5_0`/`q6_0`!)
  - `engine/shaders/attn_qsa.comp` / `attn_qsa_u.comp` (any fast path!)
  - `engine/src/selftest.rs` (`quant_cell`, `dequant_cell`)
- Note: Use sign-symmetric rounding `sign(y) * floor(abs(y) + 0.5)` consistently between `kvq.comp` and `selftest.rs::quant_cell` so `kv_check` remains **0 byte mismatches**!

## 4. Validate & Build
- Compile all modified shaders with `glslc --target-env=vulkan1.2 -O` and validate with `spirv-val --target-env vulkan1.2`.
- Run `cargo build --release` (zero errors/warnings).
- Do NOT run GPU tests or touch `inkling2-bespoke.service`.
