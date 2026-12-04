# Stage 18b (`L-018b`): Regression Gates, LOG/KB Update, Commit & Redeploy

**Target duration**: ~15 minutes. Run ALL commands synchronously in foreground (NEVER use `bg_*` background jobs). Avoid emitting raw Qwen special tokens in prose. Never put full `/mnt/dura/inkling/bin/` paths in CLI args.

## Verified `L-018a` Results (Already Measured — Use These Exact Numbers)

### KL vs same-engine `bf16` reference
- `short` (181 pos): `kvarn4` `0.003989` (top1 98.90%), `kvarn6` `0.004791` (98.90%), `q8_0` `0.005051` (98.34%), `kvarn5` `0.005814` (99.45%), `q6_0` `0.006712` (99.45%), `balanced` `0.007450` (98.90%).
- `long` (3,462 pos): `q8_0` `0.004024` (97.23%), `q6_0` `0.004108` (97.05%), `kvarn6` `0.004743` (96.59%), `kvarn5` `0.004889` (96.50%), `balanced` `0.004976` (96.88%), `kvarn4` `0.006193` (95.84%).
- `deep32768` stride-8 (4,100 pos): `q8_0` `0.001676` (p50 `0.000074`, top1 98.95%), `q6_0` `0.001886` (p50 `0.000091`, top1 99.07%), `kvarn6` `0.002005` (p50 `0.000099`, top1 98.76%), `balanced` `0.002201` (p50 `0.000093`, top1 98.83%), `kvarn5` `0.002253` (p50 `0.000133`, top1 98.61%), `kvarn4` `0.002763` (p50 `0.000135`, top1 98.66%).

### Dense Decode Speed Parity (RX 6900 XT, `CHERRY_RESERVE_MIB=768`, no drafter, 12 steps)
- `balanced` (1,310 KV pages): **32k `14.38 ms`** (69.5 tok/s) | **131k `18.25 ms`** (54.8 tok/s)
- `q8_0` (892 KV pages): **32k `14.83 ms`** (67.4 tok/s) | **131k `20.39 ms`** (49.0 tok/s)
- `q6_0` (1,147 KV pages): **32k `14.82 ms`** (67.5 tok/s) | **131k `18.80 ms`** (53.2 tok/s)
- `kvarn6` (1,210 KV pages): **32k `15.23 ms`** (65.7 tok/s, 97.3% vs q6_0) | **131k `19.71 ms`** (50.7 tok/s, 95.4% vs q6_0, **88.8% of q6_0 marginal KV BW**, faster than q8_0)
- `kvarn5` (1,430 KV pages, +9.2% vs balanced): **32k `14.80 ms`** (67.6 tok/s, beats q6_0 & q8_0) | **131k `19.37 ms`** (51.6 tok/s, 97.1% vs q6_0, faster than q8_0)
- `kvarn4` (1,748 KV pages, +33.4% vs balanced): **32k `14.61 ms`** (68.4 tok/s, beats q6_0 & q8_0) | **131k `19.07 ms`** (52.4 tok/s, 98.6% vs q6_0, faster than q8_0)
- Note: 131k KVarN prefill required `--chunk 256` (at `--chunk 512`, `attn_pf` without LDS axis staging exceeded Linux `amdgpu` 10s TDR near 131k).

## Step-by-Step Instructions

1. **Run Default `balanced`-Path Regression Gates**:
   - Run `/mnt/dura/tmp_kvnaudit/gates.sh` (or run directly):
     - Full `selftest` (not just `--filter kv`) + vision `mtmd_golden` 6/6
     - `decode-check` ×2 + `multi-check`
     - `state-check` + `park-check`
     - `spec-check` + `spec-mt` with Intuit drafter (`/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-intuit-Q8_0.gguf`), confirming exact **`1,088` KV pages** with drafter under `CHERRY_KV=balanced CHERRY_RESERVE_MIB=768`.
2. **Clean Up Temporary Files**:
   - Remove `/mnt/dura/tmp_kvnaudit/` once gates pass.
   - Verify `git status` has no stray untracked debug files (leave `bespoke-infer/configs/kv-recipes/` and `docs/plans/` untouched).
3. **Update Documentation**:
   - Append `L-018` entry to `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md` with root causes, shader fixes, KL table, and 32k/131k decode speed parity table.
   - Finalize `bespoke-infer/kernel-kb/records/2026-11-27_kvarn-seal-tile-overwrite-fix_attempt01.md` (fill in all `tbd` fields with exact measured KL, 32k/131k latency, roofline %, and the `attn_pf` 131k `--chunk 512` TDR note).
4. **Commit & Redeploy**:
   - Commit cleanly on `inkling/aux` (only Stage 18 files: shaders, `engine.rs`, `gpu.rs`, `selftest.rs`, `src/main.rs`, `engine/LOG.md`, and the `kernel-kb` record).
   - Run `bespoke-infer/deploy/install.sh` (or the standard install step for `cherry-inkling2-vulkan`), restart `inkling2_bespoke`, and verify `curl -sS http://127.0.0.1:8088/health` + `/v1/models` return healthy with exact `1,088` KV pages in the service log.
5. Return a concise completion summary (commit SHA, gate pass summary, `:8088` health).
