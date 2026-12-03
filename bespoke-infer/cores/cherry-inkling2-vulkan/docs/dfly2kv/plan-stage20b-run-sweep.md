# Stage 20b (L-020b): Full Upgraded Block-32 + KVarN AutoQuant Sweep

## Context
All prerequisites are landed and verified on `inkling/aux`:
- `L-020a4` (`fc5cadc`): block-32 scale-load hoist + `attn_qsa.comp` KVarN gather (`--qsa --ram-kv`).
- `L-020a4b` (`b3a2fc8`): KVarN + Intuit DSpark speculation unlocked (`spec-mt deep131072` 0 mismatches ×6).
- `L-020a5` (`eb6e5ea`): KVarN default `seal_lag = 256` landed in `KvCfg::from_env`.
- `tools/kv_autoquant.py`, `tools/kv_knapsack.py`, `tools/l020b_sweep.py`, `tools/test_kv_autoquant.py` are already upgraded and unit-tested (23/23 PASS).

## Execution Steps (Synchronous, Memory-Safe)
1. **Generate the `deep32768` bf16-KV reference dump once** on `/mnt/dura/tmp-aq/ref.deep32768.f32`:
   ```bash
   CHERRY_RESERVE_MIB=1024 CHERRY_TUNE_DIR="$HOME/.cache/cherry-inkling2" \
   CHERRY_KV='full=bf16;swa=bf16' \
   /mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan \
     forward /mnt/dura/models/inkling2/g2/deep32768.tokens /mnt/dura/tmp-aq/ref.deep32768.f32 \
     --chunk 512 --stride 8
   ```
   (Streaming `forward` uses ~51 MiB RAM and takes ~55s.)
2. **Run the full 4-phase sweep** via `tools/l020b_sweep.py` into a fresh record file `bespoke-infer/cores/cherry-inkling2-vulkan/tools/autoquant_l020b.jsonl` (leave `autoquant_results.json` untouched as L-008 history):
   - `--tokens-short /mnt/dura/models/inkling2/ref/short.tokens`
   - `--ref-short /mnt/dura/models/inkling2/ref/short.ref.f32`
   - `--tokens-deep /mnt/dura/models/inkling2/g2/deep32768.tokens`
   - `--ref-deep /mnt/dura/tmp-aq/ref.deep32768.f32`
   - `--reserve-mib 1024 --seal-lag 256`
   - Sweep covers:
     - Full slots (8 slots × K/V): `bf16`, `kvarn8`, `q8_0`, `kvarn6`, `q6_0`, `kvarn5`, `q5_0`, `kvarn4`, `q4_0`
     - SWA rings: **`swa=bf16` vs `swa=q8_0`**
     - Tail-aware objective (`kl_mean + 0.15 * kl_p99`), real usable KV pages (accounting for SWA ring & KVarN `kv_tail` VRAM), and 3D Pareto frontier `(tail_score, usable_pages, 131k_ms)`.
3. **Greedy coordinate polish**:
   - Run 1 round of `kv_knapsack.py --neighbors` on the top `balanced` and `near-lossless` DP finalists on `short.tokens` (and verify the winner on `deep32768 --chunk 512 --stride 8` + `bench` 32k/131k + `bench-ram --qsa --ram-kv` 131k!).
   - Also compare the top finalists directly against the **current L-008 `balanced` recipe** on the exact same `deep32768` ref + `bench` + `bench-ram --qsa --ram-kv`!
4. **Clean up `/mnt/dura/tmp-aq/ref.deep32768.f32`** once all finalist scoring finishes.
5. **Gate the winning recipes (`near-lossless`, `balanced`, `compact`)**:
   - If a new recipe strictly improves on the L-008 named recipe (`balanced`, `near-lossless`, `compact`) on the 3D Pareto frontier (better or equal `deep32768` tail-aware KL + more usable pages or faster 131k VRAM / `--qsa --ram-kv` speed), update the named recipe string in `engine/src/engine.rs` (and `selftest.rs` if any recipe assertion changes) and rebuild `--release`.
   - Gate the winning `balanced` (and any updated recipe) with:
     - `spec-check ref/long` (`0.00e0`)
     - `spec-mt g2/deep131072 --steps 64 --width 3 --draft /mnt/dura/models/inkling2/dspark-Inkling-2-Mini-intuit-Q8_0.gguf` (**0 mismatches ×6**; use `CHERRY_RESERVE_MIB=256` if VRAM-only KVarN+draft needs headroom, or test `--qsa --ram-kv` at `1024`)
     - `state-check ref/long` (8/8)
     - `park-check ref/long --ctx 2048,16384` (12/12)
     - `selftest` (0 FAIL)
6. **Log & Commit cleanly on `inkling/aux`**:
   - Log `L-020b` in `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md` with:
     - Uniform baseline table (`swa=bf16` vs `swa=q8_0`, `kvarn4/5/6/8` vs `q4/5/6/8`)
     - Top 3D Pareto finalists (`short` & `deep32768` tail-aware KL, `p99`, `max`, `top-1`, usable KV pages, 131k VRAM ms/step, 131k `--qsa --ram-kv` ms/step)
     - Final named recipes (`near-lossless`, `balanced`, `compact`) and gate results.
   - Commit `tools/kv_autoquant.py`, `tools/kv_knapsack.py`, `tools/l020b_sweep.py`, `tools/test_kv_autoquant.py`, `tools/autoquant_l020b.jsonl`, `engine/src/engine.rs` (if updated), `engine/src/selftest.rs` (if updated), and `engine/LOG.md`. Leave `docs/WORKPLAN.md` and `tools/e2e_stress.py` untouched.
   - Return the commit hash + the complete finalist comparison table!
