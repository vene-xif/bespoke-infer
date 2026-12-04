# Parallel Prep: Exact Specs for Stage 20a4 (Block-32 Hoist + QSA KVarN) & Stage 21 (Default QSA+RAM-KV Deploy)

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git`, or edit ANY files inside `/home/vene/Projects/Bespoke-inkling/` (`omp-worker` is actively finishing `L-020a3`).
- Read repo files **read-only**, and write ONLY these two new scratch plans:
  1. `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-stage20a4-block32-and-qsa-kvarn.md`
  2. `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-stage21-default-qsa-ramkv-deploy.md`

## Deliverable 1: `plan-stage20a4-block32-and-qsa-kvarn.md`
Read (read-only):
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/kv.glsl`
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/attn3.comp`
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/attn_qsa.comp`
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs` (search for `attn_qsa`, `ram_kv`, `kvarn_pool`, `qsa`)
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/selftest.rs` (search for `qsa`, `kvarn`)

Write an exact, ready-to-execute implementation plan covering:
1. **Part A — Block-32 Integer KV Decode Optimization (`kv.glsl` / `attn3.comp`)**:
   - Inspect current `kv_row8` / `kv_dot` / `kv_axpy` for `q8_0`, `q6_0`, `q5_0`, `q4_0` in `kv.glsl` & `attn3.comp`.
   - Specify exact changes to hoist `f16` scale (`d`) loads & multiplies out of the 8-dim inner loop so `d` is loaded and applied **once per 32-dim block** (4× fewer scale loads & multiplies), plus vectorized `uvec2`/`uvec4` loads for `q8_0` where aligned.
   - Verify bit-exact or `<1e-6` match vs current `kv_row8` in `selftest`.
2. **Part B — KVarN Gather Support in `attn_qsa.comp` + `--qsa --ram-kv` Compatibility**:
   - Inspect how `attn_qsa.comp` currently reads selected 64-token (or 256-token) blocks from the KV pool (VRAM or `--ram-kv` host arena) and how `attn3.comp` handles KVarN (`kvn_fmt`, `sealed`, `kv_tail` bf16 fallback, split bitplanes for `kvarn5`/`6`, algebraic `QAK`/`QBS` axis hoist).
   - Specify exact changes to `attn_qsa.comp` + `engine.rs` dispatch/push-constants so `attn_qsa` handles KVarN pools (`kvarn4`/`5`/`6`/`8`) cleanly in both VRAM and `--ram-kv` host-RAM modes (including unsealed tail blocks via `kv_tail`).
   - Specify exact `selftest` + `sparse-probe` / `bench-ram` verification gates and paired 32k/131k decode speed comparison table (`q8_0`, `q6_0`, `balanced`, `kvarn4/5/6/8`, plus `--qsa --ram-kv` KVarN).

## Deliverable 2: `plan-stage21-default-qsa-ramkv-deploy.md`
Read (read-only):
- `bespoke-infer/cores/cherry-inkling2-vulkan/src/serve.rs`
- `bespoke-infer/cores/cherry-inkling2-vulkan/src/main.rs` (CLI flags for `--qsa`, `--ram-kv`, `--draft`, `--mmproj`)
- `bespoke-infer/configs/shell-cherry-inkling2.toml`
- `bespoke-infer/cores/cherry-inkling2-vulkan/deploy/install.sh`
- `/home/vene/.local/bin/inkling2_bespoke`

Write an exact, ready-to-execute deployment plan for `L-021` covering:
1. Any `serve.rs` / `main.rs` gaps needed so `--qsa /mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin` + `--ram-kv` + Intuit DSpark + winning `L-020b` AutoQuant recipe work seamlessly together in `serve` (check whether `--qsa` + `--draft` + `--ram-kv` currently interact cleanly or have any guards/conflicts in `serve.rs`!).
2. Exact edits to `bespoke-infer/configs/shell-cherry-inkling2.toml` and `/home/vene/.local/bin/inkling2_bespoke` (setting `CHERRY_KV` default to the winning `L-020b` recipe placeholder `<WINNING_RECIPE>`).
3. Complete pre-deploy + post-deploy verification checklist (`spec-mt`, `state`, `park`, vision `6/6`, live `e2e_stress.py` 54-check suite, VRAM check, 32k/131k live speed check, `:8088` health check, never touching `/mnt/dura/inkling/lkg-L013/`).

Return a concise summary of key findings from both code audits (especially any `attn_qsa` KVarN or `--qsa` + `--draft` + `--ram-kv` gotchas discovered!).
