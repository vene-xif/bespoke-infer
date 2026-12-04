# Stage 20a3 Finish-Up: CHERRY_KV_SEAL_LAG A/B + LOG.md + Clean Commit

## Context
All `L-020a3` code changes (`kv.glsl`, `engine.rs`, `selftest.rs`, `main.rs`, `kernel-kb/records/2026-11-28_spec-kvarn-verify-drift_attempt01.md`) are ALREADY implemented, built in release mode, and verified green (`ALL_GATES2_DONE` in `/tmp/l020a3_gates2.log`). The desktop session restarted right at the start of the `deep32768` `bf16` ref dump.

## Steps (Keep Synchronous & Memory-Safe!)
1. **Run the `CHERRY_KV_SEAL_LAG=0|256|512` A/B test** using the newly rebuilt release binary `/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan` (which now streams `forward` logits to disk per batch and filters `outs` by `--stride`, dropping peak RAM from 26.2 GiB to 51 MiB and enabling `--chunk 512 --stride 8`!).
   - Use **`CHERRY_RESERVE_MIB=1024`** and `CHERRY_TUNE_DIR="$HOME/.cache/cherry-inkling2"`.
   - Use `/mnt/dura/tmp_lag_ab/` (clean any 0-byte `ref.f32` first).
   - **Stride-8 `deep32768` KL** (`--chunk 512 --stride 8` — 64 outputs per chunk <= NOUT, ~51 MiB RAM!):
     - Ref: `CHERRY_KV='full=bf16;swa=q8_0'` → `/mnt/dura/tmp_lag_ab/ref.f32`.
     - Candidates: `CHERRY_KV='full=kvarn4;swa=q8_0'` with `CHERRY_KV_SEAL_LAG=0`, `256`, `512` → compare each immediately against `ref.f32` with `python3 bespoke-infer/cores/cherry-inkling2-vulkan/engine/tools/cmp_logits.py` (or `kv_autoquant.py`'s `score()`), then `rm -f` the candidate dump immediately!
     - Delete `/mnt/dura/tmp_lag_ab/ref.f32` once all 3 lags are scored.
   - **131k Decode Speed (`bench-depth`)**:
     - Run `CHERRY_KV='full=kvarn4;swa=q8_0' CHERRY_KV_SEAL_LAG=0` and `512` (2 interleaved reps, `--depths 131072 --seqs 1 --steps 12`, `CHERRY_RESERVE_MIB=1024`).
   - Also run `selftest` once quickly on `kvarn4` + `CHERRY_KV_SEAL_LAG=512` if not already run.
2. **Log `L-020a3` in `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md`**:
   - Record both findings clearly:
     - Part 1: `bkv = bf16` fixed the `spec=2` batch-cell drift (`spec-check 0.00e0`, `spec-mt long PASS`), while KVarN speculation stays conservatively refused until the deep131072 post-restore seal-tile boundary divergence (`A3`) is solved (`kernel-kb/records/2026-11-28_spec-kvarn-verify-drift_attempt01.md`).
     - Part 2: `CHERRY_KV_SEAL_LAG=0|256|512` `deep32768` stride-8 KL & 131k decode speed table + recommendation on default (`0` vs `256`/`512`).
3. **Commit ONLY the `L-020a3` files cleanly on `inkling/aux`**:
   - Stage ONLY:
     - `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/kv.glsl`
     - `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs`
     - `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/selftest.rs`
     - `bespoke-infer/cores/cherry-inkling2-vulkan/src/main.rs`
     - `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md`
     - `bespoke-infer/kernel-kb/records/2026-11-28_spec-kvarn-verify-drift_attempt01.md`
   - **DO NOT stage or touch** `docs/WORKPLAN.md`, `tools/*`, `docs/research/*`, or untracked files.
   - Commit with a concise `L-020a3: ...` message and return the commit hash + `CHERRY_KV_SEAL_LAG` KL & speed table!
