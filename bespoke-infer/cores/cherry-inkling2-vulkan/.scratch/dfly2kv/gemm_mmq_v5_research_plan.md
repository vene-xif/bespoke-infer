# Plan: `gemm_mmq` v5 ISA Forensics & 45+ TOPS Blueprint (`gfx1030`)

## Strict File Ownership (READ-ONLY ON CODE!)
- Create ONLY: `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gemm-mmq-v5-isa-analysis.md`
- Do NOT edit any `.rs`, `.comp`, `.glsl`, or config files, and do NOT stop/restart `inkling2-bespoke.service`.

## Context
Our `gemm_mmq` v4 (`v_dot4c_i32_i8` + hoisted `Q8_1` `x_quant` + `RAW=1` `BUF=2` + `NVFP4` LUT) + `attn_pf` FA2 already pushed 4,096-token prefill from `4.58s` (`894 tok/s`) to **`2.75s` (`1,489 tok/s`, +66.5%)** and 16k prefill from `18.35s` to **`12.02s` (+52.7%)**.
However, we are still far from the **64.2 TOPS** real `v_dot4_i32_i8` ceiling on RX 6900 XT:
- `gemm_gate_up` (`IQ3_XXS`, `16.70 TFLOP` @ 4k): `961 ms` = **`17.4 TOPS`** (27% of 64.2 TOPS!)
- `gemm_down` (`NVFP4`, `8.35 TFLOP` @ 4k): `414 ms` = **`20.2 TOPS`** (31% of 64.2 TOPS!)
- `o` (`Q8_0`/`Q6_K`, `2.78 TFLOP` @ 4k): `111 ms` = **`25.1 TOPS`** (39% of 64.2 TOPS!)

## Investigation Tasks
1. Read `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/gemm_mmq.comp` (v4) and `x_quant.comp`.
2. Inspect the exact RADV ACO ISA and `shaderstats` for `gemm_mmq` v4 (`Q8_0`, `Q6_K`, `IQ3_XXS`, `NVFP4`) by running `DISPLAY="" WAYLAND_DISPLAY="" MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaders,shaderstats /home/vene/Projects/Bespoke/target/release/cherry-inkling2-vulkan selftest --filter gemm_mmq` (safe read-only selftest, ~20 MB VRAM, does not disturb `:8088`).
3. Quantify the EXACT instruction mix per `TK=32` K-step in the compiled RDNA2 ISA for `IQ3_XXS`, `NVFP4`, and `Q8_0`:
   - `v_dot4c_i32_i8` count vs total VALU instructions vs `ds_read_*`/`ds_write_*` vs `global_load_*` vs `s_barrier` vs `s_waitcnt` stalls!
   - Check why ACO emits `ds_read_b64` instead of `ds_read_b128` (and whether `ivec4` LDS arrays unlock `ds_read_b128`).
   - Check `IQ3_XXS` `stage()` VALU/LDS cost vs `dot4` cost, and `NVFP4` `HALF_SCALE` flush cost (32 `v_cvt_f32_i32` + 32 `v_fma_f32` per 128 `v_dot4c_i32_i8` = 33% overhead!).
   - Check MoE `TN=64` tile waste (`n_exp=128` -> ~64 tok/expert -> average tile fill factor!) vs `TN=32` or `RM=16 × RN=4` (`256×64` or `128×32`)!
4. Deliver a concrete, ranked **v5 Implementation Blueprint** in `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gemm-mmq-v5-isa-analysis.md` showing the exact changes needed to push `gemm_gate_up` `< 600 ms`, `gemm_down` `< 250 ms`, and total 4k prefill `< 2.0s` (`> 2,000 tok/s`).
