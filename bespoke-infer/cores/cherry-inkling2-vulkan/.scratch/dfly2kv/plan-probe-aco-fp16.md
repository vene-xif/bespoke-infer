# Offline Compiler Probe: How to Make Mesa RADV ACO Emit `v_dot2_f32_f16` or `v_pk_fma_f16` on `gfx1030`

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cherry-inkling2-vulkan`, run `cargo`, run `git`, or edit ANY files inside `/home/vene/Projects/Bespoke-inkling/` (`omp-worker` is running `L-020b` on the GPU).
- Write ONLY one new scratch note:
  `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/note-aco-vdot2-f32-f16.md`

## Context
In `L-020a5` (`eb6e5ea4bb`), staging `Wt`/`Xt` as `f16vec4` in `gemm2.comp` with `float(w.x)*float(x.x) + float(w.y)*float(x.y)` gave **`−8.6%` on 131k prefill (`339s → 310s`)** from halving LDS bandwidth alone, but ACO emitted `v_dot2_f32_f16 = 0` and `v_pk_fma_f16 = 0` (lowering to `v_cvt_f32_f16` + scalar `v_fma_f32`).

## Investigation (Web Search + `glslc`/`spirv-dis` on `/tmp` Scratch Shaders)
1. Search Mesa RADV ACO source/docs (and 2024–2026 Vulkan/RDNA2 shader guides) for:
   - Exact SPIR-V instructions / NIR patterns that ACO lowers to **`v_dot2_f32_f16`** on `gfx1030` (does RADV ACO even match `fadd(fadd(fmul(f2f32(a.x), f2f32(b.x)), fmul(f2f32(a.y), f2f32(b.y))), acc)` or does it require `precise`/non-`NoContraction` or `v_pk_fma_f16`?).
   - Exact GLSL pattern that compiles to **`v_pk_fma_f16`** (2× rate on RDNA2!): e.g. `f16vec2 acc16 = fma(w2, x2, acc16)` over `TK=16` inner steps, then flushed to `float acc += float(acc16.x) + float(acc16.y)` once per `TK=16` outer tile (zero FP16 overflow risk over 16 terms!).
2. Test-compile 2–3 tiny `/tmp/probe_*.comp` shaders with `glslc -O --target-env=vulkan1.3` and inspect with `spirv-dis` (clean up `/tmp/probe_*` afterwards).
3. Write a concise, actionable note to `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/note-aco-vdot2-f32-f16.md` with the exact GLSL snippet most likely to unlock true 2× FP16 ALU rate on `gfx1030` in `gemm2.comp` (and whether it's worth a quick 15-min follow-up).
