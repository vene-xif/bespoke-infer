# Stage 19b (`L-019b`): `mmv7_moe` Grid Tuning, `inkling2_bespoke` Hardening & Default `balanced` KV

**Target duration**: ~20–25 minutes. Run ALL commands synchronously in foreground (NEVER use `bg_*` background jobs). Always build with `--release`. Avoid emitting raw Qwen special tokens in prose.

## Scope & Tasks

### 1. `mmv7_moe` Grid Tuning (`n = 2, 4, 8` / `waves` sweep)
- Inspect `engine/src/engine.rs` (`mmv7_moe`, ~line 1208) and the `mmv7` tuning table (`engine/src/tune.rs` / `CANDIDATES_VERSION`).
- Currently `mmv7_moe` hardcodes `waves=4` (or fixed grid). Benchmark candidate `waves` / tile grids for the grouped-MoE shapes (`gate_up` and `down`, `n = 2, 4, 8` and active `top_k`) on RX 6900 XT (`gfx1030`).
- Also verify `selftest` + `decode-check` + `spec-check` (`0` mismatches, `max |dlogit| 0.00e0`).
- Measure paired decode latency (`ms/step` & `tok/s`, plain + Intuit `W=3` spec) before vs after:
  - If tuned grids beat hardcoded `waves=4`, wire them into `mmv7_moe` / `tune.rs` (bumping `CANDIDATES_VERSION` cleanly if persisted in cache).
  - If hardcoded `waves=4` is already at/within noise of peak (≥ 80% hardware roofline), document the exact profiled table and keep it clean without adding complexity.

### 2. Harden `/home/vene/.local/bin/inkling2_bespoke` `stop_all()`
- Currently `stop_all()` runs `pkill -f "${SHELL_BIN}"` and `pkill -f "${CORE_BIN}"`, which accidentally kills any unrelated shell/agent process whose CLI arguments mention those paths.
- Fix `stop_all()` to match **only** actual processes whose `/proc/<pid>/exe` resolves to `${SHELL_BIN}` or `${CORE_BIN}` (plus optional PID file `${LOG_DIR}/bespoke-shell.pid` for `start`), never using `pkill -f` substring matching!
- Also update the header comment from `k6v6` to `balanced`.
- Test that `inkling2_bespoke stop` cleanly stops both binaries without killing a dummy `sleep 30 # /mnt/dura/inkling/bin/cherry-inkling2-vulkan` background subshell!

### 3. Default CLI KV Recipe to `balanced`
- Locate where `CHERRY_KV` default is resolved in `engine/src/kv.rs` (or `src/main.rs` / `engine/src/engine.rs`).
- Change the unset-env default from the old default to `balanced` (matching `bespoke-infer/configs/shell-cherry-inkling2.toml`) so running CLI tools (`selftest`, `spec-check`, `spec-mt`, `serve`) without `CHERRY_KV=...` automatically uses the production `balanced` recipe (`1,088` KV pages with Intuit drafter, `1,310` without).
- Confirm all explicit `CHERRY_KV=...` overrides (`full=q8_0`, `full=kvarn6`, `full=bf16;swa=bf16`, etc.) still behave identically.

### 4. Verify, Commit & Deploy (`L-019a` + `L-019b` Live)
- Run regression gates (with `CHERRY_KV` **unset** to prove the new default = `balanced` with `1,088` KV pages w/ Intuit drafter!):
  - `selftest` (full) + vision `6/6`
  - `decode-check` ×2 + `state-check` + `park-check`
  - `spec-check ref/long.tokens` (`0` mismatches, `max |dlogit| 0.00e0`) + `spec-mt g2/deep131072.tokens --steps 64 --draft .../dspark-Inkling-2-Mini-intuit-Q8_0.gguf` (confirming `L-019a` PASS!)
- Log `L-019b` in `engine/LOG.md`.
- Commit cleanly on `inkling/aux` (include `docs/WORKPLAN.md` if appropriate, or leave it unstaged — only commit `L-019b` files cleanly; do NOT commit untracked `configs/kv-recipes/` or `docs/plans/`).
- Run `bespoke-infer/deploy/install.sh` and `inkling2_bespoke start`, verifying `:8088/health` → `{"status":"ok"}`, `/v1/models`, `1,088` KV pages in log, and a live 200 chat completion!
- Return a concise summary with the `mmv7_moe` tuning numbers, commit SHA, and live `:8088` verification.
