# Stage 18 (`L-018`): KVarN-6 Root-Cause KL Audit (`0.104` vs. `< Q8` Expected)

## Objective
Diagnose and fix why 6-bit KVarN (`kvarn6`) in `cherry-inkling2-vulkan` measured **`0.104` KL** in `L-007` (even with `rot=7` + gauge renorm), which is ~20× worse than `q8_0` and ~75× worse than JunkInfer's `0.00136` KL reference. Treat `0.104` KL as an **implementation bug** in `kvarn_seal.comp` / `kv.glsl` / `attn*.comp` / host wiring, NOT an algorithmic limitation.

## Ground Rules
- LKG snapshot `/mnt/dura/inkling/lkg-L013/` and git tag `lkg-L013` untouched.
- Stop `inkling2_bespoke` cleanly before standalone GPU tests/benchmarks, and restart it cleanly after any `deploy/install.sh` once all gates pass.
- Always build and test with `--release`, pinning `CHERRY_KV_TUNE_DIR=/home/vene/.cache/cherry-inkling2 CHERRY_RESERVE_MIB=768`.
- Keep the deployed default `balanced` recipe (`1,088` KV pages with drafter) 100% bit-identical unless/until KVarN is proven strictly better.
- **Fast iteration rule**: Build a tiny single-tile / single-layer numerical unit test (comparing CPU exact dequant/round-trip MSE & max-abs error of a 128-token KVarN-6 tile against GPU `kvarn_seal.comp` + `kv.glsl` dequant!) BEFORE running slow full-model sweeps.
- **Roofline & reference gate**: 6-bit KVarN must achieve **KL <= q8_0** (or well below `q6_0`, targeting `~0.001–0.004` KL on `long.tokens` / `deep32768.tokens`) AND verify its decode speed vs hardware roofline.
- NEVER put benchmarks in background `bg_*` jobs and NEVER yield early — run synchronously. Avoid raw Qwen special tokens in prose.

## Phase 1: Isolate the Bug (Fast Unit-Level Audit)
1. Locate all KVarN code in `cherry-inkling2-vulkan`:
   - `engine/shaders/kvarn_seal.comp`
   - `engine/shaders/kv.glsl` (`kvn_tile`, `kvn_read`, scale/min/bitpack layout)
   - `engine/shaders/attn*.comp` (where KVarN tiles are read, rotated, or gauge-renormalized)
   - `engine/src/engine.rs` / `kv.rs` (when `kvarn_seal` is dispatched, tile boundary conditions, staging buffer / ring-to-pool copy, rotation flags)
   - Check `bespoke-infer/kernel-kb/records/*kvarn*` and `engine/LOG.md` `L-007` for the exact prior diagnosis and JunkInfer reference notes.
2. Write a standalone **round-trip unit check** (in `selftest` or a small test):
   - Feed known synthetic `K` and `V` vectors (both uniform and realistic heavy-tailed/channel-outlier distributions!) into `kvarn_seal.comp` → read them back through the exact `kv.glsl` / `attn3.comp` dequant path!
   - Measure per-element max-abs error, relative L2 error, and SNR for `kvarn6` vs `q8_0` vs `q6_0`!
   - Check for classic shader bugs:
     - Bit-packing / unpacking shifts or masks (e.g., 6-bit values crossing 32-bit word boundaries, signed vs unsigned sign-extension, `>>` vs `*` precedence!).
     - Transposed layout (channel-major vs token-major when sealing 128 tokens × 128 dims!).
     - Scale / zero-point / min / max reduction bugs (e.g., wrong subgroup/shared-memory reduction, missing `barrier()`, uninitialized LDS, wrong head offset, or K vs V plane swap!).
     - Rotation (`rot=7`) mismatch between seal-time and query-time (e.g., applying WHT on the wrong axis or forgetting inverse WHT on V!).
     - Partial-tile / boundary bug (e.g., tokens `0..127` sealed properly, tokens `128..N` unsealed or overwritten, or sealing on the wrong page/slot offset!).

## Phase 2: Fix & Verify Quality + Speed
1. Fix every bug uncovered in Phase 1.
2. Re-run the unit round-trip check: confirm `kvarn6` SNR/MSE is strictly better than `q6_0` (and near/better than `q8_0` on channel-outlier K tensors!).
3. Run full-model KL comparison on `long.tokens` and `deep32768.tokens` (`kvarn6`, `kvarn5`, `kvarn4` vs `bf16` reference, alongside `q8_0`, `q6_0`, and `balanced`):
   - Report exact `KL mean / med / p90`, `top-1`, `B/tok`, VRAM capacity (pages / max ctx), and `ms/step` at `32k` and `131k`.
4. If `kvarn6` / `kvarn4` now passes the quality gate cleanly, evaluate whether it's worth a named recipe or future pairing with QSA + RAM-KV (cutting PCIe fetch bytes further!), and document honestly in `LOG.md` + `kernel-kb`.

## Phase 3: Regression Gates, Logging & Clean Deploy
- Verify default `balanced` path (`CHERRY_KV=balanced`, `--qsa` off) is **100% bit-identical**: G1 `selftest` + vision 6/6, G3 `decode-check` ×2 + `multi-check`, G4 `state-check` + `park-check`, `spec-check` + `spec-mt`, exact `1088` KV pages with drafter.
- Log `L-018` in `engine/LOG.md` + update `bespoke-infer/kernel-kb/` (superseding or annotating `L-007`'s `deadend01` record with the real root cause!).
- Commit cleanly on `inkling/aux`, run `deploy/install.sh` if code changed, restart `inkling2_bespoke` so `:8088` is live and healthy, and return a concise final report with exact before/after KL and speed tables.
