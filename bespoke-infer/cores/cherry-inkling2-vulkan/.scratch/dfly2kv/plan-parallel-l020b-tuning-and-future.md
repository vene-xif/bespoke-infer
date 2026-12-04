# Parallel Prep: Update L-020b Sweep for Streaming Chunk-512 + Seal-Lag-256 & Draft Future Prefill/Wave32 Blueprints

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git commit`/`git add`, or edit ANY files in `engine/` or `src/` (`omp-worker` is actively executing `L-020a4`).
- Only edit `bespoke-infer/cores/cherry-inkling2-vulkan/tools/l020b_sweep.py` (and `test_kv_autoquant.py` if needed), and write two new scratch plans:
  1. `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-future-gemm2-swizzle.md`
  2. `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-future-wave32-ab.md`

## Task 1: Optimize `tools/l020b_sweep.py` for Post-L-020a3 Reality
1. Now that `Cmd::Forward` streams logits per batch and filters `outs` by `--stride` (~51 MiB peak RAM), update `l020b_sweep.py` so `deep32768 --stride 8` runs use **`--chunk 512`** (64 outputs/chunk <= NOUT, ~4× faster than `--chunk 64`!) and `CHERRY_RESERVE_MIB=1024` (or pass `--reserve-mib 1024` if supported by `kv_autoquant.py` — check `kv_autoquant.py` first and add `--reserve-mib` default `1024` if still hardcoded to `768`).
2. Default `--seal-lag` in `l020b_sweep.py` to `256` for KVarN specs (matching the owner's decision that `seal_lag=256` will be the new KVarN default in `L-020a5` / `L-020b`), while still allowing `--seal-lag 0` override.
3. Verify with `python3 -m py_compile` and `python3 -m unittest -v bespoke-infer/cores/cherry-inkling2-vulkan/tools/test_kv_autoquant.py` + `l020b_sweep.py --dry-run --phase finalists`.

## Task 2: Draft Two Ready-to-Run Future-Roadmap Micro-Experiment Plans (Parked — Not Auto-Started)
Read (read-only) `engine/shaders/gemm2.comp`, `engine/shaders/attn3.comp`, and `engine/src/gpu.rs`:
1. `plan-future-gemm2-swizzle.md`: Exact ~10-line `(gl_WorkGroupID.x, gl_WorkGroupID.y)` `M×N` super-tile swizzle (`SWIZZLE=1|4|8` spec constant or `CHERRY_GEMM2_SWIZZLE`) in `gemm2.comp` for Infinity Cache locality on RX 6900 XT, plus bit-exact check and 32k/131k prefill A/B gate.
2. `plan-future-wave32-ab.md`: Exact `CHERRY_WAVE32=<kernel_list>` toggle in `gpu.rs` (`required_subgroup_size(32)`) for subgroup-size-agnostic kernels (`attn3`, `gemm2` — noting `gemm2.comp:137` `t & ~63u` wave64 assumption that must be fixed to `~(gl_SubgroupSize - 1u)` first!) plus A/B benchmark & `selftest` gate.

Return a concise summary of all changes and checks.
