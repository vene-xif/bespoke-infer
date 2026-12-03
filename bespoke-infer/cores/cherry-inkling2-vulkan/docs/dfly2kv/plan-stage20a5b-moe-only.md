# Stage 20a5b (Surgical 10-Min Wrap-Up): MoE-Only `v_pk_fma_f16` in `gemm2.comp`

## Strict Time & Scope Discipline
- **DO NOT write any sentinel/debug instrumentation (`SENS`, `gpu.rs` allocators, etc.)!**
- Prior investigation ALREADY proved:
  - Dense/attn `gemm2` overflows FP16 (`nonfinite = 34M`).
  - **MoE `gemm2` (`MOE == 1`, which is ~70–80% of 131k prefill) has `nonfinite = 0`!**
- Therefore, scope `FP16=1` (`v_pk_fma_f16`) **STRICTLY to `MOE == 1` (`mm_moe`)** and keep dense/attn `gemm2` at `FP16 = 0`!

## Exact Steps
1. **Clean up**: `git checkout HEAD -- bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/gemm2.comp bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs` (removes any `SENS` debug code).
2. **Patch `gemm2.comp` (`FP16 == 1u`)**:
   - In the `FP16 == 1u` inner loop, accumulate each `TK`-step tile in `f16vec2 acc16[RM][RN]` (initialized to `f16vec2(0.0)` each outer `k0` step) using `acc16[i][j] = fma(w2[i], x2[j], acc16[i][j])` across `kp = 0 .. TK/2`, then flush `acc[i][j] += float(acc16[i][j].x) + float(acc16[i][j].y)` once per `TK` step. (Leave `FP16 == 0u` and `attn_pf.comp` untouched.)
3. **Patch `engine.rs`**:
   - Pass `0` (FP32) for dense/attn `gemm2` call sites and `gemm2_f16()` **ONLY** for `MOE == 1` `gemm2` call sites!
4. **Build `--release`** and run the **4 fast gates** (`CHERRY_RESERVE_MIB=1024`, `/mnt/dura/tmp-vpkfma`, delete dumps after scoring):
   - **G1 (ISA)**: `RADV_DEBUG=shaders` on `CHERRY_GEMM2_F16=1 forward ref/short.tokens /dev/null --last-only` → confirm `v_pk_fma_f16 > 0` and check VGPR spill count (`0`).
   - **G2 (Correctness)**: `CHERRY_GEMM2_F16=1 selftest` (0 FAIL) + vision `6/6` check.
   - **G3 (KL)**: `short.tokens` (`--chunk 64`) and `deep32768.tokens` (`--chunk 512 --stride 8`) comparing `CHERRY_GEMM2_F16=1` directly against `CHERRY_GEMM2_F16=0` (same `balanced` KV — verifies `nonfinite == 0`, `kl_mean <= 5e-4`, `top1 >= 0.99`).
   - **G4 (Prefill Speed — FAST, 1 pair each!)**:
     - `deep32768.tokens --chunk 512 --last-only` (`CHERRY_GEMM2_F16=0` vs `1`, 1 pair after warm cache).
     - `deep131072.tokens --chunk 512 --last-only` (`CHERRY_GEMM2_F16=0` vs `1`, 1 pair — ~5 min each = ~10 min total).
5. **Decision & Commit**:
   - If G1 (`v_pk_fma_f16 > 0`), G2 (0 FAIL + vision 6/6), G3 (`nonfinite == 0`, `kl_mean <= 5e-4`), and G4 (`131k speedup >= 8%`) ALL PASS → flip `gemm2_f16()` default **ON** (`!= "0"`) in `engine.rs`, rebuild `--release`, and run `selftest --filter gemm` once!
   - Otherwise keep `gemm2_f16()` default OFF (`== "1"`).
   - Clean up `/mnt/dura/tmp-vpkfma`, log `L-020a5b` in `engine/LOG.md`, commit ONLY `gemm2.comp`, `engine.rs`, `engine/LOG.md` on `inkling/aux` (leave `docs/WORKPLAN.md` and `tools/e2e_stress.py` untouched), and return the commit hash + ISA/KL/prefill-speed table!
