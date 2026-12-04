# Stage 20a3 (`L-020a3`): Fix `spec=2` KVarN Verify Drift (0.00e0) + Zero-VRAM BF16 Tail (`CHERRY_KV_SEAL_LAG`) A/B

**Target duration**: ~25–30 minutes. Run ALL commands synchronously in foreground (NEVER use `bg_*` background jobs). Always build with `--release`. Avoid emitting raw Qwen special tokens in prose.

## Task 1: Fix `spec=2` KVarN Verify Drift (Unlock Lossless DSpark on KVarN!)

### Architect Smoking-Gun Hypothesis (Check This First!)
Read `kernel-kb/records/2026-11-28_spec-kvarn-verify-drift_attempt01.md` — every committed byte in `kv_tail`, pool pages, and `sealed` was **bit-identical**, yet `spec=2` verify drifted by `~1e-4` to `0.28`!
**Why:**
- For a KVarN slot, committed unsealed tokens live in `kv_tail` as **`bf16`** (format `0`).
- During `spec=2` verify (`W+1` tokens of the same sequence in one batch), in-flight verify-batch tokens live in `bkv` in format **`kv_fmt_bb(kv)`**, which for KVarN slots is **`q8_0`** (format `1`) — see `kv.glsl` line 12: *"batch / ring cells of a KVarN slot are `q8_0`"*!
- Therefore, in `spec=2` verify, token `t+1` attends to token `t` in **`q8_0`** (from `bkv`), whereas in plain `spec=0` decode token `t+1` attends to token `t` in **`bf16`** (from `kv_tail`)! That `q8_0` vs `bf16` mismatch on the `W` recent tokens in every verify round is literally a `~1e-4 → 0.28` logit drift!

### Exact Fix & Verification
1. Inspect `kv_fmt_bb` in `engine/shaders/kv.glsl` (and wherever `bkv` format/stride/allocation is computed in `engine/src/engine.rs`, `engine/src/kv.rs`, `kvq.comp`, `kv_commit.comp`, `attn2.comp`, `attn3.comp`, `attn_pf.comp`).
2. Change `kv_fmt_bb` for KVarN slots (`kvn_fmt(f)`) from `1u` (`q8_0`) to **`0u` (`bf16`)** (ensuring `bkv` allocation size in Rust covers `bf16` = 256 B/head/plane for KVarN slots; `bkv` is tiny, only `NMAX` rows!).
   - *Note*: Keep SWA rings untouched (KVarN is only valid on the 8 full-attention slots anyway).
3. Lift the `L-020a` `spec_attach` / `serve.rs` KVarN refusal so DSpark speculation runs on KVarN pools!
4. Add a verify-shaped `attn3` KVarN unit test in `selftest.rs` (n rows, same seq, base mid-ring vs per-row n=1) if helpful, and verify:
   - `selftest` (full): **0 FAIL**
   - `CHERRY_KV='full=kvarn6;swa=q8_0'` AND a mixed recipe (`CHERRY_KV='full=q6_0:q6_0,kvarn5:kvarn5,kvarn5:kvarn5,kvarn4:kvarn4,kvarn4:kvarn4,kvarn4:kvarn4,kvarn4:kvarn4,kvarn4:kvarn4;swa=q8_0:q8_0'`):
     - `spec-check ref/long.tokens --steps 64 --widths 0,1,3,5,7 --draft .../dspark-Inkling-2-Mini-intuit-Q8_0.gguf` → **0 mismatches, `max |dlogit| 0.00e0`**!!
     - `spec-mt ref/long.tokens --draft .../dspark-Inkling-2-Mini-intuit-Q8_0.gguf` → **PASS (0 mismatches × 6 turns)**!!
     - `spec-mt g2/deep131072.tokens --steps 64 --draft .../dspark-Inkling-2-Mini-intuit-Q8_0.gguf` → **PASS (0 mismatches × 6 turns)**!!
     - `state-check` & `park-check` → **PASS**!
   - Default `balanced`: `spec-check` + `spec-mt deep131072` → **0 mismatches, `0.00e0`, exact `1,088` KV pages**!

## Task 2: Zero-Extra-VRAM Proper BF16 Tail (`CHERRY_KV_SEAL_LAG`) A/B Test
For KVarN slots, `tail_cap` is already allocated (`1,040` rounded to `1,280` positions) so `--chunk 512` prefill never wraps over an unsealed 128-token tile. During decode, ~1,150 of those `bf16` ring slots sit idle.
1. Add `CHERRY_KV_SEAL_LAG` env toggle (default `0`, parsed in `engine.rs`, safely clamped to `<= tail_cap.saturating_sub(128 + max_pass_rows)` so prefill never wraps!).
2. In `seal_after` / `seal_upto`: compute `hi = pos.saturating_sub(seal_lag) / 128 * 128` (so the most recent `seal_lag .. seal_lag + 127` tokens remain in exact `bf16` in `kv_tail` and only seal once they age past `pos - seal_lag`).
   - Verify `state-check`, `park-check`, `spec-check`, and `spec-mt` all remain **0 mismatches / `0.00e0`** with `CHERRY_KV_SEAL_LAG=512`!
3. Run a clean paired **`deep32768` stride-8 KL A/B** (streaming compare-and-delete on `/mnt/dura/tmp_lag_ab/`, delete directory after!) for `CHERRY_KV='full=kvarn4;swa=q8_0'` at:
   - `CHERRY_KV_SEAL_LAG=0`
   - `CHERRY_KV_SEAL_LAG=256`
   - `CHERRY_KV_SEAL_LAG=512`
   (Compare against same-engine `bf16` ref, reporting `KL mean`, `p50`, `p99`, `max`, `top1` AND 131k decode `ms/step` for `lag=0` vs `lag=512`!)
4. If `CHERRY_KV_SEAL_LAG=512` improves `deep32k` KL cleanly with negligible speed cost (`<= 0.15 ms`) and passes all spec/state/park gates, make `512` the default for KVarN (still overridable via `CHERRY_KV_SEAL_LAG=0`); otherwise keep default `0` and keep the toggle available.

## Finalize
- Update `engine/LOG.md` with `L-020a3` and update `kernel-kb/records/2026-11-28_spec-kvarn-verify-drift_attempt01.md` (marking it RESOLVED with the `bkv q8_0 -> bf16` root cause!).
- Commit cleanly on `inkling/aux` (do NOT deploy yet — `L-020b` AutoQuant sweep comes right after!).
- Return a concise report with: (1) `spec=2` KVarN `spec-check`/`spec-mt` verification results (`max |dlogit|`), and (2) the `CHERRY_KV_SEAL_LAG=0 / 256 / 512` `deep32k` KL & 131k speed A/B table.
